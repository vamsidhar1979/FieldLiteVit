"""Index datasets, run the seven-step leakage protocol (L1-L7) and write split CSVs.

Outputs (in --out):
  pv27_{train,val,test}.csv, pv38_{train,val,test}.csv      group-wise splits (L2-L4)
  pv27random_{train,val,test}.csv                           image-level random split (leakage check, Section 6.1)
  kaggle_random_{train,val,test}.csv                        optional: if --kaggle_root given (not used in the paper)
  pd_pool.csv, pd_train.csv, pd_test.csv, pd_pool_noL5.csv  PlantDoc (L5)
  pw.csv, pw_mapping_review.csv                             PlantWild (L5)
  cassava_{train,val,test}.csv                              iCassava 2019 (L5)
  dtd.csv                                                   background pool (L5)
  leakage_audit.json, tau_contact_sheets/                    Table 4, Fig. S1
All CSVs share the columns: path, mask_path, mask_ok, label, group.
"""
import argparse, json, os, re, random
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from config import (SHARED_CLASSES, PV_TO_SHARED, PD_TO_SHARED, PW_KEYWORDS, HEALTHY_IDS,
                    DISEASE_WORDS, CASSAVA_CLASSES, IMG_EXT)
from phash import d4_hashes, near_duplicates, UnionFind

# Suffixes that mark rotated / flipped copies in the original PlantVillage file names (L2).
SUFFIX_RE = re.compile(r"(_(new)?\d+deg(flip(lr|tb|ud))?|_flip(lr|tb|ud)|_new\d+degflip(lr|tb))$", re.I)


def list_images(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
    return sorted(out)


def parent_id(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = stem.split("___", 1)[1] if "___" in stem else stem
    stem = stem.replace("_final_masked", "")
    suffix = ""
    while True:
        m = SUFFIX_RE.search(stem)
        if not m:
            break
        suffix = m.group(0) + suffix
        stem = stem[: m.start()]
    return stem.strip().lower(), suffix.lower()


def _hash_one(p):
    try:
        return d4_hashes(p)
    except Exception:
        return None


def hash_all(paths, workers):
    with Pool(workers) as pool:
        hs = pool.map(_hash_one, paths, chunksize=64)
    bad = [i for i, h in enumerate(hs) if h is None]
    hs = np.stack([h if h is not None else np.zeros(8, np.uint64) for h in hs])
    return hs, bad


def mask_quality(mask_path):
    """Binary leaf mask from the segmented PlantVillage image + quality check (Section 3.1)."""
    from scipy import ndimage
    if not mask_path or not os.path.exists(mask_path):
        return False
    a = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    m = ndimage.binary_opening(a > 10, structure=np.ones((3, 3)))
    frac = m.mean()
    if not (0.05 <= frac <= 0.95):
        return False
    lab, n = ndimage.label(m)
    if n == 0:
        return False
    sizes = np.bincount(lab.ravel())[1:]
    return sizes.max() / sizes.sum() >= 0.90


def group_split(df, seed, label_col="label"):
    """70/15/15 stratified split by group (L4) using 20 StratifiedGroupKFold folds."""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    split = np.empty(len(df), dtype=object)
    for k, (_, idx) in enumerate(sgkf.split(df, df[label_col], df["group"])):
        split[idx] = "train" if k < 14 else ("val" if k < 17 else "test")
    return split


def contact_sheets(pairs, paths, out_dir, per_dist=200, dists=range(0, 11, 2), seed=0):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    for d in dists:
        sel = pairs[pairs[:, 2] == d]
        if len(sel) == 0:
            continue
        sel = sel[rng.sample(range(len(sel)), min(per_dist, len(sel)))]
        cols, th = 10, 96
        rows = int(np.ceil(len(sel) / (cols // 2)))
        sheet = Image.new("RGB", (cols * th, rows * th), "white")
        for k, (i, j, _) in enumerate(sel):
            r, c = divmod(k, cols // 2)
            for t, idx in enumerate((i, j)):
                im = Image.open(paths[idx]).convert("RGB").resize((th - 4, th - 4))
                sheet.paste(im, ((2 * c + t) * th + 2, r * th + 2))
        sheet.save(os.path.join(out_dir, f"hamming_{d:02d}.jpg"), quality=85)


def write(df, out, name):
    df[["path", "mask_path", "mask_ok", "label", "group"]].to_csv(os.path.join(out, name), index=False)


def remove_dups_against(q_hash, ref_hash, tau):
    pairs = near_duplicates(q_hash, ref_hash[:, 0], tau)
    return np.unique(pairs[:, 0]) if len(pairs) else np.array([], dtype=int)


def map_pw(folder):
    n = re.sub(r"[^a-z ]", " ", folder.lower())
    words = set(n.split())
    has_disease = any(w in n for w in DISEASE_WORDS)
    hits = []
    for cid, alts in PW_KEYWORDS.items():
        if cid in HEALTHY_IDS and has_disease:
            continue
        if any(all(k in words or k in n for k in alt) for alt in alts):
            hits.append(cid)
    # prefer disease classes over healthy when both match
    dis = [h for h in hits if h not in HEALTHY_IDS]
    hits = dis if dis else hits
    return hits[0] if len(hits) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv_root", required=True, help="PlantVillage raw/color")
    ap.add_argument("--pv_seg_root", required=True, help="PlantVillage raw/segmented")
    ap.add_argument("--pd_root", required=True, help="PlantDoc classification repo (train/, test/)")
    ap.add_argument("--pw_root", default=None, help="PlantWild v1 image root (class folders)")
    ap.add_argument("--cassava_root", default=None, help="iCassava 2019: {train,validation,test}/<class>/")
    ap.add_argument("--dtd_root", required=True, help="DTD images/ folder")
    ap.add_argument("--kaggle_root", default=None, help="OPTIONAL augmented Kaggle mirror, Table 22 only")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--tau", type=int, default=2)
    ap.add_argument("--min_pd_images", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    audit = {"tau": a.tau, "L1": "original PlantVillage release used; augmented mirror excluded from main experiments"}

    # ---------------- PlantVillage ----------------
    rows = []
    seg = {}
    for p in list_images(a.pv_seg_root):
        cls = os.path.basename(os.path.dirname(p))
        seg[(cls, os.path.splitext(os.path.basename(p))[0].replace("_final_masked", "").lower())] = p
    for p in list_images(a.pv_root):
        cls = os.path.basename(os.path.dirname(p))
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        pid, suf = parent_id(p)
        rows.append(dict(path=p, cls=cls, species=cls.split("___")[0], pid=f"{cls}|{pid}",
                         suffix=suf, mask_path=seg.get((cls, stem), "")))
    pv = pd.DataFrame(rows)
    classes38 = sorted(pv.cls.unique())
    pv["label38"] = pv.cls.map({c: i for i, c in enumerate(classes38)})
    pv["label27"] = pv.cls.map(PV_TO_SHARED).fillna(-1).astype(int)
    audit["pv_images"] = len(pv)
    audit["pv_classes"] = len(classes38)
    audit["L2_suffix_tokens_found"] = dict(Counter(pv.suffix[pv.suffix != ""]))
    audit["L2_files_with_suffix"] = int((pv.suffix != "").sum())

    print("hashing PlantVillage ...")
    pv_h, bad = hash_all(pv.path.tolist(), a.workers)
    audit["pv_unreadable"] = len(bad)

    uf = UnionFind(len(pv))
    for _, idx in pv.groupby("pid").indices.items():          # L2
        for k in idx[1:]:
            uf.union(idx[0], k)
    multi_pid = pv.groupby("pid").size()
    audit["L2_groups_with_multiple_files"] = int((multi_pid > 1).sum())
    audit["L2_files_in_multi_groups"] = int(multi_pid[multi_pid > 1].sum())

    all_pairs = []                                               # L3, within species
    for sp, idx in pv.groupby("species").indices.items():
        pr = near_duplicates(pv_h[idx], pv_h[idx, 0], a.tau, same_set=True, keep_dist_upto=10)
        if len(pr):
            pr[:, 0] = idx[pr[:, 0]]; pr[:, 1] = idx[pr[:, 1]]
            all_pairs.append(pr)
    all_pairs = np.concatenate(all_pairs) if all_pairs else np.zeros((0, 3), int)
    dup = all_pairs[all_pairs[:, 2] <= a.tau]
    for i, j, _ in dup:
        uf.union(i, j)
    pv["group"] = uf.groups()
    gs = pv.groupby("group").size()
    audit["L3_near_duplicate_pairs"] = int(len(dup))
    audit["L3_pair_count_by_distance"] = {int(d): int((all_pairs[:, 2] == d).sum()) for d in range(0, 11)}
    audit["L3_multi_image_groups"] = int((gs > 1).sum())
    audit["L3_largest_group_size"] = int(gs.max())
    assert gs.max() < 200, f"tau={a.tau} chains {gs.max()} images into one group: lower --tau and inspect contact sheets"
    lab_conf = pv.groupby("group").label38.nunique()
    audit["L3_groups_with_conflicting_labels"] = int((lab_conf > 1).sum())
    all_paths = pv.path.tolist()                                 # positional == original index
    pv = pv[~pv.group.isin(lab_conf[lab_conf > 1].index)].copy()   # drop label-conflicting groups
    try:
        contact_sheets(all_pairs, all_paths, os.path.join(a.out, "tau_contact_sheets"))
    except Exception as e:                                       # contact sheets are diagnostic only
        print("contact sheets skipped:", e)

    print("checking masks ...")
    with Pool(a.workers) as pool:
        pv["mask_ok"] = pool.map(mask_quality, pv.mask_path.tolist(), chunksize=64)
    audit["L3_masks_missing"] = int((pv.mask_path == "").sum())
    audit["L3_masks_rejected"] = int((~pv.mask_ok).sum())

    pv["label"] = pv.label38
    pv["split38"] = group_split(pv, a.seed)
    p27 = pv[pv.label27 >= 0].copy()
    p27["label"] = p27.label27
    p27["split"] = group_split(p27, a.seed)

    # L4 assertion: no near-duplicate pair across splits (27-class main experiment, all species)
    tr = p27[p27.split == "train"].index.values
    for other in ("val", "test"):
        ot = p27[p27.split == other].index.values
        c1 = near_duplicates(pv_h[ot], pv_h[tr, 0], a.tau)       # both directions (D4-min is asymmetric)
        c2 = near_duplicates(pv_h[tr], pv_h[ot, 0], a.tau)
        bad = np.unique(np.r_[ot[c1[:, 0]] if len(c1) else [], ot[c2[:, 1]] if len(c2) else []]).astype(int)
        # cross-species pairs are not grouped by L3 (search is within species): drop them from val/test
        audit[f"L4_cross_split_pairs_resolved_{other}"] = int(len(bad))
        p27 = p27.drop(index=bad)
        ot = p27[p27.split == other].index.values
        c1 = near_duplicates(pv_h[ot], pv_h[tr, 0], a.tau)
        audit[f"L4_cross_split_pairs_train_{other}"] = int(len(c1))
        assert len(c1) == 0, f"leakage: {len(c1)} near-duplicate pairs train/{other}"
    for s in ("train", "val", "test"):
        write(p27[p27.split == s], a.out, f"pv27_{s}.csv")
        d38 = pv[pv.split38 == s]
        write(d38, a.out, f"pv38_{s}.csv")
    rnd = p27.sample(frac=1.0, random_state=a.seed)
    n = len(rnd)
    for s, sl in (("train", slice(0, int(.7 * n))), ("val", slice(int(.7 * n), int(.85 * n))),
                  ("test", slice(int(.85 * n), n))):
        write(rnd.iloc[sl], a.out, f"pv27random_{s}.csv")
    audit["pv27_split_sizes"] = p27.split.value_counts().to_dict()
    audit["pv27_per_class"] = p27.groupby("label27").size().to_dict()

    # ---------------- PlantDoc ----------------
    rows = []
    for split in ("train", "test"):
        for p in list_images(os.path.join(a.pd_root, split)):
            folder = os.path.basename(os.path.dirname(p)).strip().lower()
            if folder in PD_TO_SHARED:
                rows.append(dict(path=p, label=PD_TO_SHARED[folder], official=split))
    pdd = pd.DataFrame(rows)
    audit["pd_images_mapped_before_dedup"] = len(pdd)
    pd_h, _ = hash_all(pdd.path.tolist(), a.workers)
    rm = remove_dups_against(pd_h, pv_h, a.tau)                 # L5: PD vs PV
    audit["L5_pd_vs_pv_removed"] = int(len(rm))
    pdd["dup_pv"] = False
    pdd.loc[pdd.index[rm], "dup_pv"] = True
    tr_i = np.where(pdd.official.values == "train")[0]
    te_i = np.where(pdd.official.values == "test")[0]
    pr = near_duplicates(pd_h[te_i], pd_h[tr_i, 0], a.tau)      # L5: PD test vs PD train
    pdd["dup_pdtrain"] = False
    if len(pr):
        pdd.loc[pdd.index[te_i[np.unique(pr[:, 0])]], "dup_pdtrain"] = True
    audit["L5_pd_test_vs_pd_train_removed"] = int(pdd.dup_pdtrain.sum())
    pr = near_duplicates(pd_h, pd_h[:, 0], a.tau, same_set=True)  # within pool duplicates
    drop_within = set(pr[:, 1].tolist()) if len(pr) else set()
    audit["L5_pd_within_pool_duplicates_removed"] = len(drop_within)
    pdd["dup_within"] = [i in drop_within for i in range(len(pdd))]
    pdd["mask_path"], pdd["mask_ok"], pdd["group"] = "", False, np.arange(len(pdd))
    clean = pdd[~pdd.dup_pv & ~pdd.dup_within]
    counts = clean.label.value_counts()
    keep = counts[counts >= a.min_pd_images].index
    audit["pd_classes_excluded_lt_min"] = [SHARED_CLASSES[c][4] for c in range(len(SHARED_CLASSES)) if c not in keep]
    audit["pd_classes_kept"] = int(len(keep))
    pool_df = clean[clean.label.isin(keep)]
    write(pool_df, a.out, "pd_pool.csv")
    write(pdd[~pdd.dup_within & pdd.label.isin(keep)], a.out, "pd_pool_noL5.csv")
    write(pool_df[pool_df.official == "train"], a.out, "pd_train.csv")
    write(pdd[(pdd.official == "test") & ~pdd.dup_pv & ~pdd.dup_pdtrain & pdd.label.isin(keep)],
          a.out, "pd_test.csv")
    audit["pd_pool_final"] = len(pool_df)
    audit["pd_per_class"] = pool_df.label.value_counts().sort_index().to_dict()
    target_hashes = [pd_h]

    # ---------------- PlantWild ----------------
    if a.pw_root:
        rows, review = [], []
        for cls in sorted(os.listdir(a.pw_root)):
            d = os.path.join(a.pw_root, cls)
            if not os.path.isdir(d):
                continue
            cid = map_pw(cls)
            review.append(dict(folder=cls, mapped_to=(SHARED_CLASSES[cid][1] + " " + SHARED_CLASSES[cid][2]) if cid is not None else ""))
            if cid is not None:
                rows += [dict(path=p, label=cid) for p in list_images(d)]
        pd.DataFrame(review).to_csv(os.path.join(a.out, "pw_mapping_review.csv"), index=False)
        pw = pd.DataFrame(rows)
        pw_h, _ = hash_all(pw.path.tolist(), a.workers)
        rm = set(remove_dups_against(pw_h, pv_h, a.tau).tolist())
        audit["L5_pw_vs_pv_removed"] = len(rm)
        rm2 = set(remove_dups_against(pw_h, pd_h, a.tau).tolist())
        audit["L5_pw_vs_pd_removed"] = len(rm2 - rm)
        pr = near_duplicates(pw_h, pw_h[:, 0], a.tau, same_set=True)
        rm3 = set(pr[:, 1].tolist()) if len(pr) else set()
        audit["L5_pw_within_duplicates_removed"] = len(rm3 - rm - rm2)
        keep_i = [i for i in range(len(pw)) if i not in rm | rm2 | rm3]
        pw = pw.iloc[keep_i].copy()
        pw["mask_path"], pw["mask_ok"], pw["group"] = "", False, np.arange(len(pw))
        write(pw, a.out, "pw.csv")
        audit["pw_final"] = len(pw)
        audit["pw_classes_mapped"] = int(pw.label.nunique())
        target_hashes.append(pw_h[keep_i])

    # ---------------- iCassava 2019 ----------------
    if a.cassava_root:
        rows = []
        for split in ("train", "validation", "test"):
            for ci, c in enumerate(CASSAVA_CLASSES):
                d = os.path.join(a.cassava_root, split, c)
                rows += [dict(path=p, label=ci, split=split) for p in list_images(d)]
        cs = pd.DataFrame(rows)
        cs_h, _ = hash_all(cs.path.tolist(), a.workers)
        te = np.where(cs.split.values == "test")[0]
        trv = np.where(cs.split.values != "test")[0]
        pr = near_duplicates(cs_h[te], cs_h[trv, 0], a.tau)
        bad = set(te[np.unique(pr[:, 0])].tolist()) if len(pr) else set()
        va = np.where(cs.split.values == "validation")[0]
        tr = np.where(cs.split.values == "train")[0]
        pr = near_duplicates(cs_h[va], cs_h[tr, 0], a.tau)
        bad |= set(va[np.unique(pr[:, 0])].tolist()) if len(pr) else set()
        audit["L5_cassava_eval_vs_train_removed"] = len(bad)
        cs = cs.iloc[[i for i in range(len(cs)) if i not in bad]].copy()
        cs["mask_path"], cs["mask_ok"], cs["group"] = "", False, np.arange(len(cs))
        for s, name in (("train", "train"), ("validation", "val"), ("test", "test")):
            write(cs[cs.split == s], a.out, f"cassava_{name}.csv")
        audit["cassava_sizes"] = cs.split.value_counts().to_dict()
        target_hashes.append(cs_h)

    # ---------------- DTD background pool ----------------
    dt = pd.DataFrame(dict(path=list_images(a.dtd_root)))
    dt_h, _ = hash_all(dt.path.tolist(), a.workers)
    tgt = np.concatenate(target_hashes)
    rm = remove_dups_against(dt_h, tgt, a.tau)
    audit["L5_dtd_vs_targets_removed"] = int(len(rm))
    dt = dt.drop(dt.index[rm])
    dt["mask_path"], dt["mask_ok"], dt["label"], dt["group"] = "", False, -1, np.arange(len(dt))
    write(dt, a.out, "dtd.csv")

    # ---------------- Optional leaky Kaggle mirror (Table 22, row 1) ----------------
    if a.kaggle_root:
        rows = []
        for p in list_images(a.kaggle_root):
            cls = os.path.basename(os.path.dirname(p))
            if cls in PV_TO_SHARED:
                rows.append(dict(path=p, label=PV_TO_SHARED[cls]))
        kg = pd.DataFrame(rows).sample(frac=1.0, random_state=a.seed)
        kg["mask_path"], kg["mask_ok"], kg["group"] = "", False, np.arange(len(kg))
        n = len(kg)
        write(kg.iloc[:int(.7 * n)], a.out, "kaggle_random_train.csv")
        write(kg.iloc[int(.7 * n):int(.85 * n)], a.out, "kaggle_random_val.csv")
        write(kg.iloc[int(.85 * n):], a.out, "kaggle_random_test.csv")

    audit["L6"] = "target data never used for selection/calibration (enforced by train.py/export_bench.py)"
    audit["L7"] = "ImageNet mean/std normalisation; ImageNet-1k pretrained weights only"
    with open(os.path.join(a.out, "leakage_audit.json"), "w") as f:
        json.dump(audit, f, indent=2, default=int)
    print(json.dumps(audit, indent=2, default=int))


if __name__ == "__main__":
    main()
