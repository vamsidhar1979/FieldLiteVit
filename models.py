"""Model wrapper that returns logits, a per-location evidence (class activation) map and features."""
import math

import timm
import torch
import torch.nn as nn

from config import MODELS


class Net(nn.Module):
    def __init__(self, name, num_classes, pretrained=True):
        super().__init__()
        self.name = name
        self.m = timm.create_model(MODELS.get(name, name), pretrained=pretrained, num_classes=num_classes)
        self.prefix = getattr(self.m, "num_prefix_tokens", 0)

    def to_spatial(self, f):
        """Backbone features as (B, C, h, w), plus a flag saying whether they came from tokens."""
        if f.dim() == 4:
            return f, False
        t = f[:, self.prefix:, :]                       # tokens (B, N, C)
        s = int(math.isqrt(t.shape[1]))
        return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], s, s), True

    def head_per_location(self, f, tokens):
        """Apply the classification head at every spatial location -> (B, K, h, w).

        For heads that are linear after global pooling (MobileViT, ResNet, EfficientNet) this is
        exactly the CAM of Zhou et al. (2016); for heads with a non-linearity after pooling
        (MobileNetV3, ConvNeXt LayerNorm) it is the local-logit map, a differentiable analogue.
        """
        B, C, h, w = f.shape
        loc = f.permute(0, 2, 3, 1).reshape(B * h * w, C)
        loc = loc[:, None, :] if tokens else loc[:, :, None, None]
        out = self.m.forward_head(loc)
        return out.reshape(B, h, w, -1).permute(0, 3, 1, 2)

    def forward(self, x, with_map=False):
        raw = self.m.forward_features(x)
        logits = self.m.forward_head(raw)
        if not with_map:
            return logits
        f, tokens = self.to_spatial(raw)
        return logits, self.head_per_location(f, tokens), f

    @torch.no_grad()
    def embed(self, x):
        f = self.m.forward_features(x)
        return self.m.forward_head(f, pre_logits=True)
