"""S3: few-shot transfer to iCassava with a frozen backbone (Table 10).

Linear probe (logistic regression) and nearest-prototype (cosine) classifiers on pooled
pre-logit features; ten support-set draws per k. Full fine-tuning uses train.py with
--train_csv splits/cassava_train.csv --val_csv splits/cassava_val.csv --num_classes 5 --init <ckpt>.
  python fewshot.py --ckpt runs/fieldlitevit/seed0/best.pt
"""
import argparse, json, os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data import CsvDataset
from models import Net


@torch.no_grad()
def features(model, csv, size, dev):
    ds = CsvDataset(csv, size, train=False)
    F, Y = [], []
    for x, y, _, _ in DataLoader(ds, 128, num_workers=min(8, os.cpu_count() or 4)):
        F.append(model.embed(x.to(dev)).float().cpu()); Y.append(y)
    return torch.cat(F).numpy(), torch.cat(Y).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--shots", default="5,10,20")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--img_size", type=int, default=224)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    model = Net(ck["args"]["model"], ck["args"]["num_classes"], pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    Xtr, Ytr = features(model, os.path.join(a.splits, "cassava_train.csv"), a.img_size, dev)
    Xte, Yte = features(model, os.path.join(a.splits, "cassava_test.csv"), a.img_size, dev)
    res = {}
    for k in map(int, a.shots.split(",")):
        lp, pr = [], []
        for d in range(a.draws):
            rng = np.random.default_rng(1000 * k + d)
            idx = np.concatenate([rng.choice(np.where(Ytr == c)[0], k, replace=False) for c in np.unique(Ytr)])
            sc = StandardScaler().fit(Xtr[idx])
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xtr[idx]), Ytr[idx])
            lp.append(f1_score(Yte, clf.predict(sc.transform(Xte)), average="macro") * 100)
            nz = lambda z: z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
            protos = np.stack([nz(Xtr[idx][Ytr[idx] == c]).mean(0) for c in np.unique(Ytr)])
            pr.append(f1_score(Yte, (nz(Xte) @ nz(protos).T).argmax(1), average="macro") * 100)
        res[f"linear_k{k}"] = (float(np.mean(lp)), float(np.std(lp)))
        res[f"proto_k{k}"] = (float(np.mean(pr)), float(np.std(pr)))
    json.dump(res, open(os.path.join(os.path.dirname(a.ckpt), "metrics_cassava_fewshot.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
