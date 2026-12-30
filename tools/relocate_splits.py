"""Point the released split files at your own copy of the datasets.

The CSV files in splits/ store image paths relative to a placeholder, DATA_ROOT/, for example
    DATA_ROOT/PlantVillage-Dataset/raw/color/Apple___Apple_scab/....JPG
This script replaces DATA_ROOT with the folder that holds your datasets and writes the result to a
new folder, which you then pass to the training and evaluation scripts with --splits.

    python tools/relocate_splits.py --data_root /data --out splits_local
    python train.py --splits splits_local ...

Expected layout under --data_root:
    PlantVillage-Dataset/raw/{color,segmented}/<class>/...
    PlantDoc-Dataset/{train,test}/<class>/...
    dtd/images/<texture>/...
"""
import argparse, glob, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True, help="folder that holds the datasets")
ap.add_argument("--splits", default="splits", help="folder with the released CSV files")
ap.add_argument("--out", default="splits_local")
ap.add_argument("--check", type=int, default=200, help="check that this many paths exist (0 = skip)")
a = ap.parse_args()

root = os.path.abspath(a.data_root).rstrip("/") + "/"
os.makedirs(a.out, exist_ok=True)
missing = []
for f in sorted(glob.glob(os.path.join(a.splits, "*.csv"))):
    text = open(f, encoding="utf-8").read().replace("DATA_ROOT/", root)
    out = os.path.join(a.out, os.path.basename(f))
    open(out, "w", encoding="utf-8").write(text)
    if a.check:
        import pandas as pd
        for p in pd.read_csv(out).path.head(a.check):
            if not os.path.exists(p):
                missing.append(p)
for f in glob.glob(os.path.join(a.splits, "*.json")):
    shutil.copy(f, a.out)
print(f"wrote {len(glob.glob(os.path.join(a.out, '*.csv')))} split files to {a.out}")
if missing:
    print(f"WARNING: {len(missing)} checked paths do not exist, e.g. {missing[0]}")
    print("Check that --data_root holds the folders listed at the top of this script.")
