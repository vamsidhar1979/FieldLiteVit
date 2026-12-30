"""Metrics and statistics that do not need torch (classification, calibration, tests)."""
import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score


def classification(y, prob, labels=None):
    p = prob.argmax(1)
    labels = labels if labels is not None else np.unique(y)
    return dict(acc=float((p == y).mean() * 100),
                macro_f1=float(f1_score(y, p, labels=labels, average="macro", zero_division=0) * 100),
                bal_acc=float(balanced_accuracy_score(y, p) * 100),
                per_class_f1={int(c): float(v * 100) for c, v in
                              zip(labels, f1_score(y, p, labels=labels, average=None, zero_division=0))})


def ece(y, prob, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def brier(y, prob):
    oh = np.zeros_like(prob); oh[np.arange(len(y)), y] = 1
    return float(((prob - oh) ** 2).sum(1).mean())


def aurc(y, prob):
    conf = prob.max(1); err = (prob.argmax(1) != y).astype(float)
    order = np.argsort(-conf)
    risks = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    return float(risks.mean())


def abstention(y, prob, gamma, labels=None):
    acc_mask = prob.max(1) >= gamma
    out = dict(coverage=float(acc_mask.mean() * 100))
    if acc_mask.sum() > 0:
        out["macro_f1_accepted"] = classification(y[acc_mask], prob[acc_mask], labels)["macro_f1"]
    return out


def macro_f1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0) * 100


def paired_bootstrap(y, pa, pb, labels, n=10000, seed=0):
    """95% CI of macro-F1(a) - macro-F1(b) resampling test images (Efron & Tibshirani 1993)."""
    rng = np.random.default_rng(seed)
    d0 = macro_f1(y, pa, labels) - macro_f1(y, pb, labels)
    ds = np.empty(n)
    for k in range(n):
        i = rng.integers(0, len(y), len(y))
        ds[k] = macro_f1(y[i], pa[i], labels) - macro_f1(y[i], pb[i], labels)
    return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def mcnemar(y, pa, pb):
    """McNemar chi-square with continuity correction (Dietterich 1998)."""
    a_ok, b_ok = pa == y, pb == y
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    if b01 + b10 == 0:
        return 0.0, 1.0
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return float(chi2), float(stats.chi2.sf(chi2, 1))


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj.tolist()


# Nemenyi critical values q_alpha (alpha = 0.05) for k = 2..10 classifiers (Demsar 2006, Table 5a)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(scores):
    """scores: (n_datasets, k_models), higher is better. Returns chi2, p, mean ranks, CD."""
    scores = np.asarray(scores, float)
    n, k = scores.shape
    ranks = np.vstack([stats.rankdata(-r) for r in scores]).mean(0)
    chi2, p = stats.friedmanchisquare(*scores.T) if n > 1 and k > 2 else (float("nan"), float("nan"))
    cd = Q05.get(k, float("nan")) * np.sqrt(k * (k + 1) / (6 * n))
    return float(chi2), float(p), ranks.tolist(), float(cd)
