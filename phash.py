"""Rotation/flip-invariant perceptual hashing and fast near-duplicate search (numpy only)."""
import numpy as np
from PIL import Image
from scipy.fft import dctn

_HAS_BITCOUNT = hasattr(np, "bitwise_count")
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x):
    if _HAS_BITCOUNT:
        return np.bitwise_count(x)
    return _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def _phash_array(a):
    """a: 32x32 float grayscale -> uint64 pHash (Zauner 2010 style)."""
    c = dctn(a, type=2, norm="ortho")[:8, :8].ravel()
    med = np.median(c[1:])                       # exclude DC term from the median
    bits = (c > med).astype(np.uint8)
    return np.uint64(int("".join(map(str, bits)), 2))


def d4_hashes(path_or_img):
    """Return the 8 pHashes of the image under the dihedral group D4 (4 rotations x mirror)."""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    a = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    out = []
    for flip in (False, True):
        b = a[:, ::-1] if flip else a
        for k in range(4):
            out.append(_phash_array(np.rot90(b, k)))
    return np.array(out, dtype=np.uint64)


def near_duplicates(q8, db, tau, same_set=False, chunk=None, keep_dist_upto=None, mem_bytes=4e8):
    """Find pairs (i, j, d) with min_t hamming(q8[i, t], db[j]) <= max(tau, keep_dist_upto).

    q8: (n, 8) uint64 D4 hashes of queries; db: (m,) uint64 canonical (identity) hashes.
    same_set=True means q and db are the same images: pairs (i < j) found in either direction.
    """
    limit = tau if keep_dist_upto is None else max(tau, keep_dist_upto)
    out_i, out_j, out_d = [], [], []
    if len(q8) == 0 or len(db) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if chunk is None:                                         # keep (c, m) uint64 under mem_bytes
        chunk = max(1, int(mem_bytes // (8 * len(db))))
    for s in range(0, len(q8), chunk):
        q = q8[s:s + chunk]                                   # (c, 8)
        d = _popcount64(q[:, 0, None] ^ db[None, :]).astype(np.uint8)
        for t in range(1, q.shape[1]):
            np.minimum(d, _popcount64(q[:, t, None] ^ db[None, :]).astype(np.uint8), out=d)
        if same_set:   # exclude self-matches; both directions kept, symmetrised below
            ii = np.arange(s, s + len(q))[:, None]
            d = np.where(np.arange(len(db))[None, :] != ii, d, 255)
        i, j = np.nonzero(d <= limit)
        out_i.append(i + s); out_j.append(j); out_d.append(d[i, j])
    if not out_i:
        return np.zeros((0, 3), dtype=np.int64)
    res = np.stack([np.concatenate(out_i), np.concatenate(out_j),
                    np.concatenate(out_d)], axis=1).astype(np.int64)
    if same_set and len(res):
        # D4-min distance is not exactly symmetric: keep (i<j) with the smaller of both directions
        lo, hi = np.minimum(res[:, 0], res[:, 1]), np.maximum(res[:, 0], res[:, 1])
        order = np.lexsort((res[:, 2], hi, lo))
        res = np.stack([lo, hi, res[:, 2]], 1)[order]
        keep = np.r_[True, (np.diff(res[:, 0]) != 0) | (np.diff(res[:, 1]) != 0)]
        res = res[keep]
    return res


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def groups(self):
        return np.array([self.find(i) for i in range(len(self.p))])
