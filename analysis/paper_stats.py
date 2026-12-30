"""Recompute every number reported in the paper from the released per-image predictions.

Usage (from the repository root):
    python analysis/paper_stats.py                    # 10,000 bootstrap resamples (as in the paper)
    python analysis/paper_stats.py --n_boot 2000      # faster check

Inputs : results/runs/<run>/seed0/preds_<set>.npz  (labels, probs, paths; no pickles)
         results/runs/<run>/seed0/metrics_*.json   (ECE, AURC, explanation scores, cost)
         splits/*.csv                              (only for the leakage analysis)
Output : results/paper_numbers.md and results/tables/*.csv

Statistics
  * macro-F1 over all 27 shared classes (a class with no true and no predicted image scores 0)
  * paired bootstrap of the macro-F1 difference: resample test images with replacement, 95% percentile CI
  * McNemar's test with continuity correction on per-image correctness (accuracy)
  * Holm correction within each family of comparisons
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import chi2

K = 27
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")

LABEL = {  # run folder -> name used in the paper
    "mobilevit_s_std": "MobileViT-S", "resnet50_std": "ResNet-50", "convnext_tiny_std": "ConvNeXt-Tiny",
    "vit_b16_std": "ViT-B/16", "deit_tiny_std": "DeiT-Tiny", "effnet_lite0_std": "EfficientNet-Lite0",
    "mnv3_large_std": "MobileNetV3-Large", "efficientformer_l1_std": "EfficientFormer-L1",
    "mobilevit_s_augmix": "MobileViT-S + AugMix", "mobilevit_s_ramixup": "MobileViT-S + RandAugment/mixup",
    "teacher": "Teacher (ConvNeXt-Tiny + SPBR + BAP)", "fieldlitevit": "FieldLiteViT",
    "abl_cs": "Row 2: CS", "abl_br": "Row 3: BR", "abl_cs_br": "Row 4: SPBR", "abl_bap": "Row 5: BAP",
    "abl_cs_br_bap": "Row 6: SPBR + BAP", "abl_bg_black": "Row 8: SPBR(black) + BAP",
    "abl_bg_solid": "Row 9: SPBR(solid) + BAP", "pv27random_mobilevit_s_std": "MobileViT-S, random split",
}
BASELINES = ["mobilevit_s_std", "mobilevit_s_augmix", "mobilevit_s_ramixup", "mnv3_large_std", "effnet_lite0_std",
             "deit_tiny_std", "efficientformer_l1_std", "resnet50_std", "convnext_tiny_std", "vit_b16_std"]


def load(run, split):
    z = np.load(os.path.join(RUNS, run, "seed0", f"preds_{split}.npz"))  # plain arrays, no pickle
    return z["labels"].astype(int), z["probs"], z["paths"]


def jload(run, name):
    f = os.path.join(RUNS, run, "seed0", f"{name}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def macro_f1_batch(y, p):
    """y, p: (B, N) integer arrays -> (B,) macro-F1 in %, all K classes, zero when undefined."""
    B = y.shape[0]
    cm = np.bincount((np.arange(B)[:, None] * K * K + y * K + p).ravel(), minlength=B * K * K).reshape(B, K, K)
    tp = np.diagonal(cm, axis1=1, axis2=2).astype(float)
    fp = cm.sum(1) - tp
    fn = cm.sum(2) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return 100 * f1.mean(1)


def macro_f1(y, p):
    return float(macro_f1_batch(y[None], p[None])[0])


def compare(a, b, split, n_boot, seed=0, chunk=500):
    """FieldLiteViT-style paired comparison of run a against run b on one test set."""
    ya, pa, qa = load(a, split)
    yb, pb, qb = load(b, split)
    assert (qa == qb).all() and (ya == yb).all(), "prediction files are not aligned"
    A, Bp = pa.argmax(1), pb.argmax(1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ya), (n_boot, len(ya)))
    ds = np.concatenate([macro_f1_batch(ya[i], A[i]) - macro_f1_batch(ya[i], Bp[i])
                         for i in np.array_split(idx, max(1, n_boot // chunk))])
    ca, cb = A == ya, Bp == ya
    nb, nc = int((ca & ~cb).sum()), int((~ca & cb).sum())
    x2 = (abs(nb - nc) - 1) ** 2 / (nb + nc) if nb + nc else 0.0
    return dict(a=LABEL.get(a, a), b=LABEL.get(b, b), set=split, diff=macro_f1(ya, A) - macro_f1(ya, Bp),
                ci_lo=np.percentile(ds, 2.5), ci_hi=np.percentile(ds, 97.5),
                a_right_b_wrong=nb, b_right_a_wrong=nc, mcnemar_p=float(chi2.sf(x2, 1)))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty_like(p); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


def md(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        rows.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "results", "tables"); os.makedirs(out_dir, exist_ok=True)
    report = ["# Numbers reported in the paper, recomputed from the released predictions",
              f"Bootstrap resamples: {a.n_boot}. All values are macro-F1 (%) unless stated.\n"]

    # 1. Scores of every run (Tables 6, 7, 14)
    rows = []
    for run in LABEL:
        if not os.path.exists(os.path.join(RUNS, run)): continue
        r = {"run": LABEL[run]}
        for s in ["pv_test", "pvrandom_test", "pd_pool", "pd_test"]:
            if os.path.exists(os.path.join(RUNS, run, "seed0", f"preds_{s}.npz")):
                y, p, _ = load(run, s); r[s] = macro_f1(y, p.argmax(1))
        r["bg_reliance_pv"] = jload(run, "metrics_pv_test").get("bg_reliance", np.nan)
        x = jload(run, "metrics_xai_pd"); r["eib"] = x.get("eib", np.nan); r["pointing_game"] = x.get("pointing_game", np.nan)
        r["deletion_auc"] = x.get("deletion_auc", np.nan)
        m = jload(run, "metrics_pd_pool"); r["pd_ece"] = m.get("ece", np.nan); r["pd_aurc"] = m.get("aurc", np.nan)
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(os.path.join(out_dir, "scores_all_runs.csv"), index=False)
    report += ["## Scores of every run", md(T.fillna(-1)), ""]

    # 2. FieldLiteViT against the ten baselines, both PlantDoc test sets, Holm within each set (Table 8)
    for s in ["pd_pool", "pd_test"]:
        R = pd.DataFrame([compare("fieldlitevit", b, s, a.n_boot) for b in BASELINES])
        R["holm_p"] = holm(R.mcnemar_p)
        R.to_csv(os.path.join(out_dir, f"fieldlitevit_vs_baselines_{s}.csv"), index=False)
        report += [f"## FieldLiteViT against the baselines ({s})", md(R), ""]

    # 3. Ablation and other paired comparisons (Section 6.2, Table 14)
    pairs = [("abl_cs", "mobilevit_s_std"), ("abl_br", "mobilevit_s_std"), ("abl_cs_br", "mobilevit_s_std"),
             ("abl_bap", "mobilevit_s_std"), ("abl_cs_br_bap", "mobilevit_s_std"), ("fieldlitevit", "mobilevit_s_std"),
             ("abl_cs_br", "abl_cs"), ("abl_cs_br", "abl_br"), ("abl_cs_br_bap", "abl_cs_br"),
             ("fieldlitevit", "abl_cs_br_bap"), ("fieldlitevit", "teacher"), ("abl_cs_br_bap", "teacher"),
             ("teacher", "convnext_tiny_std"), ("convnext_tiny_std", "mobilevit_s_std"),
             ("resnet50_std", "mobilevit_s_std"), ("mobilevit_s_augmix", "mobilevit_s_std"),
             ("mobilevit_s_ramixup", "mobilevit_s_std"),
             ("abl_bg_black", "mobilevit_s_std"), ("abl_bg_solid", "mobilevit_s_std"),
             ("abl_cs_br_bap", "abl_bg_solid"), ("abl_cs_br_bap", "abl_bg_black"), ("abl_bg_solid", "abl_bg_black")]
    R = pd.DataFrame([compare(x, y, "pd_pool", a.n_boot) for x, y in pairs])
    R.to_csv(os.path.join(out_dir, "paired_comparisons_pd_pool.csv"), index=False)
    report += ["## Paired comparisons on the PlantDoc pool", md(R), ""]

    # 4. Abstention at equal coverage (Section 6.5): accuracy on each model's most confident images
    rows = []
    for run in ["resnet50_std", "convnext_tiny_std", "mobilevit_s_std", "fieldlitevit"]:
        y, p, _ = load(run, "pd_pool"); order = np.argsort(-p.max(1))
        for cov in (0.067, 0.10, 0.245):
            k = int(round(cov * len(y))); i = order[:k]
            rows.append({"run": LABEL[run], "coverage": cov, "n": k, "accuracy": 100 * (p[i].argmax(1) == y[i]).mean()})
    C = pd.DataFrame(rows); C.to_csv(os.path.join(out_dir, "matched_coverage.csv"), index=False)
    report += ["## Accuracy at equal coverage (PlantDoc pool)", md(C), ""]

    # 5. Leakage effect of a random split (Section 6.1)
    S = os.path.join(ROOT, "splits")
    if os.path.exists(os.path.join(S, "pv27random_train.csv")):
        tr = pd.read_csv(os.path.join(S, "pv27random_train.csv")); te = pd.read_csv(os.path.join(S, "pv27random_test.csv"))
        te["leaked"] = te.group.isin(set(tr.group))
        y, p, q = load("pv27random_mobilevit_s_std", "pvrandom_test")
        d = pd.DataFrame({"path": q, "ok": p.argmax(1) == y}).merge(te[["path", "leaked"]], on="path")
        y0, p0, _ = load("mobilevit_s_std", "pv_test")
        report += ["## Leakage effect of a random split",
                   f"- random-split test images with a near-duplicate in random-split training: {int(d.leaked.sum())} of {len(d)}",
                   f"- accuracy on those images: {100 * d[d.leaked].ok.mean():.2f}%; on the rest: {100 * d[~d.leaked].ok.mean():.2f}%",
                   f"- macro-F1, random split (own test): {macro_f1(y, p.argmax(1)):.2f}; group-wise split: {macro_f1(y0, p0.argmax(1)):.2f}", ""]

    # 6. Per-crop macro-F1 on the PlantDoc pool (Table 9)
    import sys; sys.path.insert(0, ROOT)
    from config import SHARED_CLASSES
    crops = {}
    for i, crop, *_ in SHARED_CLASSES: crops.setdefault(crop, []).append(i)
    multi = {c: v for c, v in crops.items() if len(v) > 1}; single = [i for c, v in crops.items() if len(v) == 1 for i in v]
    groups = {**multi, "Single-class crops": single}
    rows = []
    for g, ids in groups.items():
        r = {"crop": g, "classes": len(ids)}
        for run in ["mobilevit_s_std", "fieldlitevit"]:
            y, p, _ = load(run, "pd_pool"); pr = p.argmax(1)
            keep = np.isin(y, ids)          # this crop's images only; predictions still over all 27 classes
            y, pr = y[keep], pr[keep]
            f = []
            for c in ids:
                tp = ((pr == c) & (y == c)).sum(); den = (pr == c).sum() + (y == c).sum()
                f.append(200 * tp / den if den else 0.0)
            r[LABEL[run]] = float(np.mean(f))
        r["PlantDoc images"] = int(len(y)); rows.append(r)
    P = pd.DataFrame(rows); P.to_csv(os.path.join(out_dir, "per_crop_pd_pool.csv"), index=False)
    report += ["## Per-crop macro-F1 (PlantDoc pool)", md(P), ""]

    open(os.path.join(ROOT, "results", "paper_numbers.md"), "w").write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
