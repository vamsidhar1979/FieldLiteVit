"""Distillation loss (Eq. 4) and background-attention penalty (Eq. 3)."""
import torch
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, T=4.0):
    return F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1),
                    reduction="batchmean") * T * T


def bap_loss(evidence, y, mask, valid, eps=1e-6):
    """Share of positive ground-truth-class evidence lying outside the leaf mask.

    evidence: (B, K, h, w) per-location class scores; y: (B,); mask: (B, 1, H, W) in [0, 1];
    valid: (B,) bool. Returns a scalar (0 if no valid sample).
    """
    if valid.sum() == 0:
        return evidence.new_zeros(())
    e = evidence.float()[torch.arange(len(y)), y]                     # (B, h, w)
    m = F.adaptive_avg_pool2d(mask.float(), e.shape[-2:])[:, 0]       # leaf fraction per cell
    a = F.relu(e)
    a = a / (a.sum((1, 2), keepdim=True) + eps)
    per = ((1 - m) * a).sum((1, 2))
    return per[valid].mean()


@torch.no_grad()
def background_reliance(evidence, y, mask, eps=1e-6):
    """Per-image share of positive CAM energy outside the leaf (Table 12, PlantVillage)."""
    e = evidence.float()[torch.arange(len(y)), y]
    m = F.adaptive_avg_pool2d(mask.float(), e.shape[-2:])[:, 0]
    a = F.relu(e)
    return ((1 - m) * a).sum((1, 2)) / (a.sum((1, 2)) + eps)
