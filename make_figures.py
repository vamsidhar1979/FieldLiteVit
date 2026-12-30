"""Fig. 2 (critical-difference diagram), Fig. 3 (confusion matrices), Fig. 4 (Grad-CAM grid)."""
import argparse, glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix

from config import SHARED_CLASSES


def cd_diagram(runs, out):
    f = os.path.join(runs, "cd.json")
    if not os.path.exists(f):
        return
    d = json.load(open(f)); names, ranks, cd = d["names"], np.array(d["ranks"]), d["cd"]
    o = np.argsort(ranks)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.2))
    ax.hlines(0, 1, len(names), color="k"); ax.set_xlim(len(names) + 0.5, 0.5); ax.set_yticks([])
    for k, i in enumerate(o):
        ax.plot(ranks[i], 0, "ko", ms=4)
        ax.annotate(f"{names[i]} ({ranks[i]:.2f})", (ranks[i], 0), (ranks[i], -0.3 - 0.25 * k),
                    arrowprops=dict(arrowstyle="-", lw=0.6), fontsize=8, ha="center")
    ax.plot([1, 1 + cd], [0.3, 0.3], "k-", lw=2); ax.text(1 + cd / 2, 0.4, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.set_ylim(-0.5 - 0.25 * len(names), 0.7); ax.set_xlabel("Mean rank (lower is better)")
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_cd.png"), dpi=300); plt.close(fig)


def confusions(runs, out):
    names = [f"{c} {n}" for _, c, n, _, _ in SHARED_CLASSES]
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, (title, cfg) in zip(axs, [("(a) MobileViT-S", "mobilevit_s_std"), ("(b) FieldLiteViT", "fieldlitevit")]):
        f = os.path.join(runs, cfg, "seed0", "preds_pd_pool.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        cm = confusion_matrix(z["labels"], z["probs"].argmax(1), labels=range(len(names)), normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.set_title(title)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_confusion.png"), dpi=300); plt.close(fig)


def cam_grid(runs, out, n=6):
    cfgs = [("MobileViT-S", "mobilevit_s_std"), ("+ SPBR", "abl_cs_br"), ("FieldLiteViT", "fieldlitevit")]
    ex = {}
    for _, c in cfgs:
        f = os.path.join(runs, c, "seed0", "xai_examples.npy")
        if os.path.exists(f):
            ex[c] = list(np.load(f, allow_pickle=True))
    if len(ex) < len(cfgs):
        return
    fig, axs = plt.subplots(n, len(cfgs) + 1, figsize=(2.4 * (len(cfgs) + 1), 2.4 * n))
    for r in range(n):
        e0 = ex[cfgs[0][1]][r]; img = np.asarray(Image.open(e0["path"]).convert("RGB"))
        axs[r, 0].imshow(img)
        for col, (title, c) in enumerate(cfgs, start=1):
            cam = ex[c][r]["cam"].astype(np.float32); cam = cam / (cam.max() + 1e-8)
            axs[r, col].imshow(img); axs[r, col].imshow(cam, cmap="jet", alpha=0.45)
            for _, x0, y0, x1, y1 in e0["boxes"]:
                axs[r, col].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="w", lw=1))
            if r == 0:
                axs[r, col].set_title(title, fontsize=9)
        for ax in axs[r]:
            ax.axis("off")
    axs[0, 0].set_title("Image", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_gradcam.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cd_diagram(a.runs, a.out); confusions(a.runs, a.out); cam_grid(a.runs, a.out)
    print("figures in", a.out)
