"""Evaluate a checkpoint on every test set; fit temperature on the SOURCE validation split only.

Writes <run>/preds_<name>.npz (probs, labels, paths) and <run>/metrics_<name>.json.
  python evaluate.py --ckpt runs/fieldlitevit/seed0/best.pt
"""
import argparse, json, os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CsvDataset
from losses import background_reliance
from metrics import abstention, aurc, brier, classification, ece
from models import Net

DEFAULT_SETS = {"pv_test": "pv27_test.csv", "pd_pool": "pd_pool.csv", "pd_test": "pd_test.csv",
                "pw": "pw.csv", "pd_pool_noL5": "pd_pool_noL5.csv"}


@torch.no_grad()
def predict(model, csv, size, dev, bs=128, workers=min(8, os.cpu_count() or 4), masks=False):
    ds = CsvDataset(csv, size, train=False, need_mask=masks)
    dl = DataLoader(ds, bs, num_workers=workers)
    L, Y, BR, V = [], [], [], []
    model.eval()
    for x, y, m, valid in dl:
        logits, ev, _ = model(x.to(dev), with_map=True)
        L.append(logits.float().cpu()); Y.append(y)
        if masks:
            BR.append(background_reliance(ev, y.to(dev), m.to(dev)).cpu()); V.append(valid)
    out = dict(logits=torch.cat(L).numpy(), labels=torch.cat(Y).numpy(), paths=ds.df.path.values)
    if masks:
        v = torch.cat(V).bool()
        out["bg_reliance"] = float(torch.cat(BR)[v].mean() * 100)
    return out


def fit_temperature(logits, labels):
    t = torch.zeros(1, requires_grad=True)
    lg, lb = torch.tensor(logits), torch.tensor(labels)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / t.exp(), lb)
        loss.backward(); return loss
    opt.step(closure)
    return float(t.detach().exp())


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--val_csv", default="pv27_val.csv")
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS), help="comma list of names or name=file.csv")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--coverage_target", type=float, default=0.95)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    args = ck["args"]
    model = Net(args["model"], args["num_classes"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    run = os.path.dirname(a.ckpt)

    val = predict(model, os.path.join(a.splits, a.val_csv), a.img_size, dev)
    T = fit_temperature(val["logits"], val["labels"])                     # L6: source only
    pv = softmax(val["logits"] / T)
    gamma = float(np.quantile(pv.max(1), 1 - a.coverage_target))          # 95% of source val accepted
    labels = np.arange(args["num_classes"])
    for item in a.sets.split(","):
        name, f = item.split("=") if "=" in item else (item, DEFAULT_SETS.get(item, item + ".csv"))
        path = os.path.join(a.splits, f)
        if not os.path.exists(path):
            print("skip", name); continue
        r = predict(model, path, a.img_size, dev, masks=name.startswith("pv"))
        prob = softmax(r["logits"] / T)
        present = np.unique(r["labels"])                                   # macro over classes present
        met = classification(r["labels"], prob, present)
        met.update(ece=ece(r["labels"], prob), brier=brier(r["labels"], prob),
                   aurc=aurc(r["labels"], prob), temperature=T, gamma=gamma, n=int(len(prob)),
                   **abstention(r["labels"], prob, gamma, present))
        if "bg_reliance" in r:
            met["bg_reliance"] = r["bg_reliance"]
        np.savez_compressed(os.path.join(run, f"preds_{name}.npz"), probs=prob, labels=r["labels"],
                            paths=np.asarray(r["paths"]).astype(str))
        json.dump(met, open(os.path.join(run, f"metrics_{name}.json"), "w"), indent=1)
        print(name, {k: round(v, 3) for k, v in met.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
