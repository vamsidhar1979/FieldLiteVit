"""Datasets and transforms: standard recipe, SPBR (background randomisation + capture simulation)."""
import io, random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy import ndimage
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision import transforms as T1
from torchvision.transforms import v2
import torchvision.transforms.v2.functional as TF

from config import IMAGENET_MEAN, IMAGENET_STD

NORM = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)


def load_mask(path, size):
    a = np.asarray(Image.open(path).convert("L").resize(size, Image.NEAREST), dtype=np.uint8)
    m = ndimage.binary_opening(a > 10, structure=np.ones((3, 3)))
    return m.astype(np.float32)


# ---------------------------------------------------------------- backgrounds
class Backgrounds:
    def __init__(self, source, dtd_csv=None):
        self.source = source
        self.paths = pd.read_csv(dtd_csv).path.tolist() if source == "dtd" else []

    def sample(self, w, h):
        if self.source == "black":
            return np.zeros((h, w, 3), np.float32)
        if self.source == "solid":
            return np.ones((h, w, 3), np.float32) * np.random.rand(1, 1, 3).astype(np.float32) * 255
        if self.source == "noise":
            return np.clip(np.random.randn(h, w, 3) * 60 + 127, 0, 255).astype(np.float32)
        img = Image.open(random.choice(self.paths)).convert("RGB")
        s = random.uniform(1.0, 2.0) * max(w / img.width, h / img.height)   # random scale >= cover
        img = img.resize((max(w, int(img.width * s)), max(h, int(img.height * s))))
        x0, y0 = random.randint(0, img.width - w), random.randint(0, img.height - h)
        img = img.crop((x0, y0, x0 + w, y0 + h))
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = v2.ColorJitter(0.3, 0.3, 0.3, 0.05)(img)
        return np.asarray(img, dtype=np.float32)


def composite(img, mask, bg, sigma=2.0):
    """SPBR compositing: x~ = m^ * x + (1 - m^) * b, m^ = Gaussian-feathered mask (Eq. 1)."""
    soft = ndimage.gaussian_filter(mask, sigma)[..., None]
    out = soft * np.asarray(img, np.float32) + (1 - soft) * bg
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


# ---------------------------------------------------------------- capture simulation
class CaptureSim:
    """Symptom-preserving capture simulation (Section 4.2). Operates jointly on image + mask."""

    def __init__(self, size=224, min_leaf=0.5):
        self.size, self.min_leaf = size, min_leaf
        self.geo = v2.Compose([v2.RandomPerspective(0.2, p=0.5), v2.RandomRotation(30),
                               v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()])
        self.color = v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02)
        self.erase = v2.RandomErasing(p=0.5, scale=(0.02, 0.10), value=0)

    def crop(self, img, mask_t):
        total = mask_t.sum().item()
        for _ in range(10):
            i, j, h, w = T1.RandomResizedCrop.get_params(img, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3))
            if total == 0 or mask_t[..., i:i + h, j:j + w].sum().item() >= self.min_leaf * total:
                break
        else:
            i, j, h, w = 0, 0, img.height, img.width
        img = TF.resized_crop(img, i, j, h, w, [self.size, self.size], antialias=True)
        mask_t = TF.resized_crop(mask_t, i, j, h, w, [self.size, self.size],
                                 interpolation=v2.InterpolationMode.NEAREST)
        return img, mask_t

    def __call__(self, img, mask):
        mask_t = tv_tensors.Mask(torch.from_numpy(mask)[None])
        img, mask_t = self.crop(img, mask_t)
        img, mask_t = self.geo(img, mask_t)
        img = self.color(img)
        if random.random() < 0.5:                       # colour temperature shift
            a = np.asarray(img, np.float32)
            t = random.uniform(-0.1, 0.1)
            a[..., 0] *= 1 + t; a[..., 2] *= 1 - t
            img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        if random.random() < 0.3:                       # defocus or motion blur
            k = random.choice([3, 5, 7, 9])
            if random.random() < 0.5:
                img = img.filter(ImageFilter.GaussianBlur(k / 3))
            else:
                ker = np.zeros((k, k)); ker[k // 2, :] = 1.0 / k
                ker = ndimage.rotate(ker, random.uniform(0, 180), reshape=False)
                ker /= max(ker.sum(), 1e-6)
                a = np.asarray(img, np.float32)
                a = np.stack([ndimage.convolve(a[..., c], ker) for c in range(3)], -1)
                img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        if random.random() < 0.5:                       # JPEG re-compression
            buf = io.BytesIO(); img.save(buf, "JPEG", quality=random.randint(30, 95))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        x = TF.to_dtype(TF.to_image(img), torch.float32, scale=True)
        if random.random() < 0.5:                       # sensor noise
            x = (x + torch.randn_like(x) * random.uniform(0, 0.03)).clamp(0, 1)
        x = self.erase(x)
        return NORM(x), mask_t.float()


# ---------------------------------------------------------------- transforms
def standard_train(size, recipe):
    ops = [v2.RandomResizedCrop(size, antialias=True), v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()]
    if recipe == "augmix":
        ops.append(v2.AugMix())
    else:
        ops.append(v2.RandAugment(num_ops=2, magnitude=9))
    return v2.Compose(ops + [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), NORM])


def eval_tf(size):
    # direct resize (no centre crop) so that PlantDoc boxes stay valid for explanation scoring
    return v2.Compose([v2.Resize((size, size), antialias=True), v2.ToImage(),
                       v2.ToDtype(torch.float32, scale=True), NORM])


class CsvDataset(Dataset):
    """Rows: path, mask_path, mask_ok, label. Returns (x, y, mask[1,H,W], valid)."""

    def __init__(self, csv, size=224, train=False, recipe="standard", cs=False, br=False,
                 bg=None, p_bg=0.7, need_mask=False):
        self.df = pd.read_csv(csv).fillna({"mask_path": ""})
        self.size, self.train, self.recipe = size, train, recipe
        self.cs, self.br, self.bg, self.p_bg, self.need_mask = cs, br, bg, p_bg, need_mask
        self.std = standard_train(size, recipe) if train else eval_tf(size)
        self.sim = CaptureSim(size)

    def __len__(self):
        return len(self.df)

    def _joint_standard(self, img, mask):
        """Standard-recipe equivalent that keeps the mask aligned (v2.RandAugment does not accept
        masks): joint crop/flips/affine, then RandAugment-like photometric ops on the image only."""
        m = tv_tensors.Mask(torch.from_numpy(mask)[None])
        img, m = v2.RandomResizedCrop(self.size, antialias=True)(img, m)
        img, m = v2.RandomHorizontalFlip()(img, m)
        img, m = v2.RandomVerticalFlip()(img, m)
        img, m = v2.RandomAffine(degrees=30, translate=(0.1, 0.1), shear=10)(img, m)
        img = v2.Compose([v2.ColorJitter(0.4, 0.4, 0.4, 0.02), v2.RandomAutocontrast(),
                          v2.RandomEqualize(p=0.2), v2.RandomAdjustSharpness(2, p=0.3)])(img)
        return NORM(TF.to_dtype(TF.to_image(img), torch.float32, scale=True)), m

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.path).convert("RGB")
        valid = bool(r.mask_ok) and isinstance(r.mask_path, str) and r.mask_path != ""
        mask = load_mask(r.mask_path, img.size) if (valid and (self.train or self.need_mask)) else None
        if self.train and (self.cs or self.br):
            if mask is None:
                mask = np.ones((img.height, img.width), np.float32)
            if self.br and valid and random.random() < self.p_bg:
                img = composite(img, mask, self.bg.sample(img.width, img.height))
            if self.cs:
                x, m = self.sim(img, mask)
            else:
                x, m = self._joint_standard(img, mask)
            return x, int(r.label), m.float(), valid
        if self.train and self.need_mask and mask is not None:
            # standard recipe applied jointly to image and mask (ablation: BAP without SPBR)
            x, m = self._joint_standard(img, mask)
            return x, int(r.label), m.float(), valid
        x = self.std(img)
        if mask is not None:
            m = torch.from_numpy(np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (self.size, self.size), Image.NEAREST), np.float32) / 255.0)[None]
            if self.train:   # standard recipe: geometric aug changes layout, so mask is unusable
                valid = False
        else:
            m = torch.ones(1, self.size, self.size)
        return x, int(r.label), m, valid
