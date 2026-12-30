"""Train baselines, the teacher and FieldLiteViT students.

Model selection uses ONLY the source validation CSV (leakage step L6).

Examples
  # baseline, standard recipe
  python train.py --model mobilevit_s --out runs/mvits_std/seed0 --seed 0
  # teacher with SPBR + BAP
  python train.py --model convnext_tiny --cs --br --bap 0.5 --lr 2e-4 --epochs 40 --out runs/teacher/seed0
  # FieldLiteViT
  python train.py --model mobilevit_s --cs --br --bap 0.5 --teacher runs/teacher/seed0/best.pt \
      --teacher_model convnext_tiny --out runs/fieldlitevit/seed0
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from data import Backgrounds, CsvDataset
from losses import background_reliance, bap_loss, kd_loss
from models import Net


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s + wid); random.seed(s + wid)


@torch.no_grad()
def evaluate(model, loader, device):
    """Source-validation macro-F1, accuracy and background reliance (used for the lambda rule)."""
    model.eval()
    ys, ps, br = [], [], []
    for x, y, m, valid in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, ev, _ = model(x.to(device), with_map=True)
        ps.append(logits.argmax(1).cpu()); ys.append(y)
        r = background_reliance(ev, y.to(device), m.to(device)).cpu()
        br.append(r[valid.bool()])
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    br = torch.cat(br)
    return (f1_score(y, p, average="macro") * 100, (y == p).mean() * 100,
            float(br.mean() * 100) if len(br) else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilevit_s")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--train_csv", default=None, help="default: <splits>/pv27_train.csv")
    ap.add_argument("--val_csv", default=None, help="default: <splits>/pv27_val.csv (source only)")
    ap.add_argument("--num_classes", type=int, default=27)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from (S4 / cassava)")
    ap.add_argument("--target_aware", action="store_true",
                    help="S4 upper bound only: allows PlantDoc training data; results reported separately")
    ap.add_argument("--recipe", default="standard", choices=["standard", "augmix", "ra_mixup"])
    ap.add_argument("--cs", action="store_true", help="capture simulation")
    ap.add_argument("--br", action="store_true", help="background randomisation")
    ap.add_argument("--bg_source", default="dtd", choices=["dtd", "black", "solid", "noise"])
    ap.add_argument("--p_bg", type=float, default=0.7)
    ap.add_argument("--bap", type=float, default=0.0, help="lambda for the BAP loss")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--teacher_model", default="convnext_tiny")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_csv = a.train_csv or os.path.join(a.splits, "pv27_train.csv")
    va_csv = a.val_csv or os.path.join(a.splits, "pv27_val.csv")
    if not a.target_aware:
        assert not any(k in os.path.basename(va_csv) for k in ("pd_", "pw")), \
            "L6 violation: validation must come from the source domain (use --target_aware for S4)"
        assert not any(k in os.path.basename(tr_csv) for k in ("pd_", "pw")), "L6 violation"

    bg = Backgrounds(a.bg_source, os.path.join(a.splits, "dtd.csv")) if a.br else None
    train_ds = CsvDataset(tr_csv, a.img_size, train=True, recipe=a.recipe, cs=a.cs, br=a.br,
                          bg=bg, p_bg=a.p_bg, need_mask=a.bap > 0)
    val_ds = CsvDataset(va_csv, a.img_size, train=False, need_mask=True)
    g = torch.Generator(); g.manual_seed(a.seed)
    tl = DataLoader(train_ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=True, worker_init_fn=worker_init, generator=g, persistent_workers=a.workers > 0)
    vl = DataLoader(val_ds, a.bs * 2, num_workers=a.workers, pin_memory=True)

    model = Net(a.model, a.num_classes).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location="cpu")["model"]
        sd = {k: v for k, v in sd.items() if v.shape == model.state_dict()[k].shape}
        print("init:", model.load_state_dict(sd, strict=False))
    teacher = None
    if a.teacher:
        teacher = Net(a.teacher_model, a.num_classes, pretrained=False).to(dev).eval()
        teacher.load_state_dict(torch.load(a.teacher, map_location="cpu")["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
    mixup = v2.MixUp(alpha=0.2, num_classes=a.num_classes) if a.recipe == "ra_mixup" else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(tl), a.warmup * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              max(1e-6 / a.lr, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best, bad, log, start = -1.0, 0, [], 0
    last_f = os.path.join(a.out, "last.pt")          # resume after a disconnect (Colab)
    if os.path.exists(last_f):
        ck = torch.load(last_f, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        best, bad, log, start = ck["best"], ck["bad"], ck["log"], ck["epoch"] + 1
        torch.manual_seed(a.seed + start)
        print(f"resumed from epoch {start} (best val macro-F1 {best:.2f})")
    for ep in range(start, a.epochs):
        if bad >= a.patience:
            break
        model.train(); t0 = time.time(); tot = {"ce": 0, "kd": 0, "bap": 0}
        for x, y, m, valid in tl:
            x, y, m, valid = x.to(dev, non_blocking=True), y.to(dev), m.to(dev), valid.to(dev)
            target = y
            if mixup is not None:
                x, target = mixup(x, y)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                if a.bap > 0:
                    logits, ev, _ = model(x, with_map=True)
                else:
                    logits = model(x)
                ce = F.cross_entropy(logits, target, label_smoothing=a.smoothing if mixup is None else 0.0)
                loss = ce if teacher is None else (1 - a.alpha) * ce
                if teacher is not None:
                    with torch.no_grad():
                        tlog = teacher(x)
                    kd = kd_loss(logits.float(), tlog.float(), a.T)
                    loss = loss + a.alpha * kd; tot["kd"] += kd.item()
            if a.bap > 0:
                b = bap_loss(ev, y, m, valid.bool())
                loss = loss + a.bap * b; tot["bap"] += b.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot["ce"] += ce.item()
        f1, acc, vbr = evaluate(model, vl, dev)
        rec = dict(epoch=ep, val_macro_f1=f1, val_acc=acc, val_bg_reliance=vbr, sec=time.time() - t0,
                   **{k: v / len(tl) for k, v in tot.items()})
        log.append(rec); print(json.dumps(rec))
        if f1 > best:
            best, bad = f1, 0
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep}, os.path.join(a.out, "best.pt"))
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad, "log": log},
                   last_f + ".tmp")
        os.replace(last_f + ".tmp", last_f)
        if bad >= a.patience:
            break
    best_rec = max(log, key=lambda r: r["val_macro_f1"])
    json.dump({"args": vars(a), "log": log, "best_val_macro_f1": best,
               "best_val_bg_reliance": best_rec["val_bg_reliance"]},
              open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    if os.path.exists(last_f):
        os.remove(last_f)                               # training finished: keep only best.pt


if __name__ == "__main__":
    main()
