"""Leakage-protocol and statistics self-test on synthetic data (no GPU, no torch needed).

  python -m pytest -q tests/        or        python tests/test_pipeline.py
Checks: rotated copies and near-duplicates end up in one group; no near-duplicate crosses the
train/val/test split; target images copied from PlantVillage are removed; Holm/McNemar/bootstrap sane.
"""
import json, os, subprocess, sys, tempfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from phash import d4_hashes, near_duplicates  # noqa: E402
from metrics import holm, mcnemar, paired_bootstrap, friedman_nemenyi  # noqa: E402

PV_CLASSES = ["Apple___Apple_scab", "Grape___Black_rot", "Tomato___healthy"]
PD_CLASSES = ["Apple Scab Leaf", "grape leaf black rot", "Tomato leaf"]


def leaf(rng, size=128):
    """Random textured 'leaf' on a uniform background + its segmented version."""
    tex = ndimage.gaussian_filter(rng.random((size, size, 3)), (6, 6, 0))
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-9) * 255
    bg = np.full((size, size, 3), 200.0)
    m = Image.new("L", (size, size), 0)
    cx, cy = rng.integers(40, 88, 2); rx, ry = rng.integers(25, 38, 2)
    ImageDraw.Draw(m).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    mk = (np.asarray(m) > 0)[..., None]
    col = np.where(mk, tex, bg).astype(np.uint8)
    seg = np.where(mk, tex, 0).astype(np.uint8)
    return Image.fromarray(col), Image.fromarray(seg)


def build(tmp, rng):
    pv_c, pv_s = os.path.join(tmp, "pv/color"), os.path.join(tmp, "pv/segmented")
    first = {}
    for c in PV_CLASSES:
        os.makedirs(os.path.join(pv_c, c)); os.makedirs(os.path.join(pv_s, c))
        for k in range(30):
            col, seg = leaf(rng)
            name = f"{k:04d}abcd___RS_{c[:3]} {k}"
            col.save(os.path.join(pv_c, c, name + ".JPG")); seg.save(os.path.join(pv_s, c, name + "_final_masked.jpg"))
            first.setdefault(c, []).append(col)
            if k % 5 == 0:   # rotated copy with an L2 suffix
                col.rotate(180).save(os.path.join(pv_c, c, name + "_180deg.JPG"))
                seg.rotate(180).save(os.path.join(pv_s, c, name + "_180deg_final_masked.jpg"))
            if k % 7 == 0:   # unnamed near-duplicate (L3): mirrored + re-saved
                col.transpose(Image.FLIP_LEFT_RIGHT).save(os.path.join(pv_c, c, f"zz{k:04d}___dup.JPG"), quality=70)
                seg.transpose(Image.FLIP_LEFT_RIGHT).save(os.path.join(pv_s, c, f"zz{k:04d}___dup_final_masked.jpg"))
    pdr = os.path.join(tmp, "pd")
    for pc, c in zip(PD_CLASSES, PV_CLASSES):
        for split in ("train", "test"):
            os.makedirs(os.path.join(pdr, split, pc))
            for k in range(8):
                leaf(rng)[0].resize((160, 120)).save(os.path.join(pdr, split, pc, f"{k}.jpg"))
        first[c][3].resize((200, 200)).save(os.path.join(pdr, "test", pc, "copied_from_pv.jpg"))  # L5 target
    dtd = os.path.join(tmp, "dtd/banded"); os.makedirs(dtd)
    for k in range(5):
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(os.path.join(dtd, f"{k}.jpg"))
    return pv_c, pv_s, pdr, os.path.dirname(dtd)


def test_prepare_data():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        pv_c, pv_s, pdr, dtd = build(tmp, rng)
        out = os.path.join(tmp, "splits")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "prepare_data.py"), "--pv_root", pv_c,
                            "--pv_seg_root", pv_s, "--pd_root", pdr, "--dtd_root", dtd, "--out", out,
                            "--workers", "2", "--min_pd_images", "5"], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-3000:]
        au = json.load(open(os.path.join(out, "leakage_audit.json")))
        assert au["L2_files_with_suffix"] == 3 * 6, au["L2_files_with_suffix"]
        assert au["L4_cross_split_pairs_train_test"] == 0 and au["L4_cross_split_pairs_train_val"] == 0
        assert au["L5_pd_vs_pv_removed"] >= 3, au["L5_pd_vs_pv_removed"]
        sp = pd.concat([pd.read_csv(os.path.join(out, f"pv27_{s}.csv")).assign(split=s) for s in ("train", "val", "test")])
        assert sp.groupby("group").split.nunique().max() == 1, "a group crosses splits"
        # every rotated copy shares the group of its parent
        sp["stem"] = sp.path.str.extract(r"___(RS_\w+ \d+)")[0]
        assert sp.dropna(subset=["stem"]).groupby("stem").group.nunique().max() == 1
        pool = pd.read_csv(os.path.join(out, "pd_pool.csv"))
        assert not pool.path.str.contains("copied_from_pv").any()
        assert sp.mask_ok.mean() > 0.9
        print("prepare_data OK:", {k: au[k] for k in ("L2_files_with_suffix", "L3_near_duplicate_pairs",
                                                      "L5_pd_vs_pv_removed", "pd_pool_final")})


def test_hash_invariance():
    rng = np.random.default_rng(1)
    a = leaf(rng)[0]; b = leaf(rng)[0]
    ha = d4_hashes(a)
    for t in (a.rotate(90), a.rotate(270), a.transpose(Image.FLIP_TOP_BOTTOM)):
        assert near_duplicates(ha[None], d4_hashes(t)[:1], 6).shape[0] == 1
    assert near_duplicates(ha[None], d4_hashes(b)[:1], 6).shape[0] == 0


def test_stats():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    y = np.r_[np.zeros(100, int), np.ones(100, int)]
    pa = y.copy(); pb = y.copy(); pb[:30] = 1
    chi2, p = mcnemar(y, pa, pb)
    assert p < 0.001
    d, lo, hi = paired_bootstrap(y, pa, pb, np.array([0, 1]), n=500)
    assert lo > 0 and d > 0
    chi, pf, ranks, cd = friedman_nemenyi(np.array([[3, 2, 1], [3, 1, 2], [3, 2, 1.5]]))
    assert ranks[0] == 1.0 and cd > 0


if __name__ == "__main__":
    test_hash_invariance(); test_stats(); test_prepare_data(); print("all tests passed")
