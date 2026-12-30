"""Quantitative explanation scoring on PlantDoc detection images (Table 12, Fig. 4).

Energy-in-box, pointing game (15 px tolerance) and deletion AUC for Grad-CAM at the last
spatial layer. Boxes come from the PlantDoc object-detection release (CSV or Pascal VOC XML).
  python explain.py --ckpt runs/fieldlitevit/seed0/best.pt --det_root PlantDoc-Object-Detection-Dataset
"""
import argparse, glob, json, os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from config import PD_TO_SHARED
from data import eval_tf
from models import Net


def load_boxes(det_root):
    """Return {image_path: [(label, x0, y0, x1, y1), ...]} for images with exactly one shared class."""
    boxes = defaultdict(list)
    csvs = glob.glob(os.path.join(det_root, "*labels*.csv"))
    if csvs:
        for c in csvs:
            split = "TRAIN" if "train" in os.path.basename(c).lower() else "TEST"
            for r in pd.read_csv(c).itertuples():
                cls = str(r[4]).strip().lower()
                if cls in PD_TO_SHARED:
                    p = os.path.join(det_root, split, r.filename)
                    boxes[p].append((PD_TO_SHARED[cls], r.xmin, r.ymin, r.xmax, r.ymax))
    else:
        for x in glob.glob(os.path.join(det_root, "**", "*.xml"), recursive=True):
            t = ET.parse(x).getroot()
            p = os.path.join(os.path.dirname(x), t.findtext("filename"))
            for o in t.iter("object"):
                cls = o.findtext("name").strip().lower()
                if cls in PD_TO_SHARED:
                    b = o.find("bndbox")
                    boxes[p].append((PD_TO_SHARED[cls], *[float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return {p: v for p, v in boxes.items() if len({b[0] for b in v}) == 1 and os.path.exists(p)}


def gradcam(model, x, cls):
    raw = model.m.forward_features(x)
    f, _ = model.to_spatial(raw)
    logits = model.m.forward_head(raw)
    g = torch.autograd.grad(logits[torch.arange(len(cls)), cls].sum(), f)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1))
    return cam.detach(), logits.detach()


@torch.no_grad()
def deletion_auc(model, x, cam, cls, steps=50):
    """x: (1,3,H,W) normalised; cam: (H,W). Zero (= dataset mean after normalisation) top pixels."""
    order = torch.argsort(cam.flatten(), descending=True)
    n = order.numel(); probs = []
    batch = []
    for s in range(steps + 1):
        xs = x.clone().flatten(2)
        xs[:, :, order[: int(n * s / steps)]] = 0
        batch.append(xs.view_as(x))
    xb = torch.cat(batch)
    for i in range(0, len(xb), 26):
        probs.append(F.softmax(model(xb[i:i + 26]), 1)[:, cls].cpu())
    p = torch.cat(probs).numpy()
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(p, dx=1.0 / steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--det_root", required=True)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--tol", type=int, default=15)
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--save_examples", type=int, default=12)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    model = Net(ck["args"]["model"], ck["args"]["num_classes"], pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    tf = eval_tf(a.img_size)
    data = sorted(load_boxes(a.det_root).items())
    if a.max_images:
        data = data[: a.max_images]
    eib, pg, dels, examples = [], [], [], []
    run = os.path.dirname(a.ckpt)
    for k, (p, bx) in enumerate(data):
        img = Image.open(p).convert("RGB"); W, H = img.size
        x = tf(img)[None].to(dev)
        y = torch.tensor([bx[0][0]], device=dev)
        cam, _ = gradcam(model, x, y)
        cam_img = F.interpolate(cam[None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        inside = np.zeros((H, W), bool); near = np.zeros((H, W), bool)
        for _, x0, y0, x1, y1 in bx:
            inside[int(max(0, y0)):int(min(H, y1)), int(max(0, x0)):int(min(W, x1))] = True
            near[int(max(0, y0 - a.tol)):int(min(H, y1 + a.tol)), int(max(0, x0 - a.tol)):int(min(W, x1 + a.tol))] = True
        tot = cam_img.sum()
        eib.append(cam_img[inside].sum() / tot * 100 if tot > 0 else np.nan)
        r, c = np.unravel_index(cam_img.argmax(), cam_img.shape)
        pg.append(100.0 * near[r, c])
        cam224 = F.interpolate(cam[None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        dels.append(deletion_auc(model, x, cam224, int(y)))
        if k < a.save_examples:
            examples.append(dict(path=p, cam=cam_img.astype(np.float16), boxes=bx))
    res = dict(n=len(data), eib=float(np.nanmean(eib)), pointing_game=float(np.mean(pg)),
               deletion_auc=float(np.mean(dels)))
    json.dump(res, open(os.path.join(run, "metrics_xai_pd.json"), "w"), indent=1)
    np.save(os.path.join(run, "xai_examples.npy"), np.array(examples, dtype=object), allow_pickle=True)
    print(res)


if __name__ == "__main__":
    main()
