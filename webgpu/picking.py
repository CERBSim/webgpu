"""CPU helpers for :meth:`BaseRenderer.select_in_rect` implementations."""

import numpy as np


def project(points, view_proj):
    """NDC xy (n, 2) and clip w (n,) of world points (n, 3)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(view_proj, dtype=np.float64)
    hc = p @ m[:, :3].T + m[:, 3]
    w = hc[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = hc[:, :2] / w[:, None]
    return xy, w


def _separated(p, corners):
    """Per primitive (n, k, 2): True if an edge normal of the primitive separates it from the rect."""
    k = p.shape[1]
    sep = np.zeros(len(p), dtype=bool)
    for a in range(k if k > 2 else 1):
        b = (a + 1) % k
        e = p[:, b] - p[:, a]
        nrm = np.stack([-e[:, 1], e[:, 0]], axis=1)
        tp = np.einsum("nk,njk->nj", nrm, p)
        cp = nrm @ corners.T
        sep |= (cp.max(axis=1) < tp.min(axis=1)) | (cp.min(axis=1) > tp.max(axis=1))
    return sep


def primitives_in_rect(points, rect_ndc, view_proj):
    """Mask of primitives (n, k, 3) with k = 2 (segments) or 3 (triangles) whose projection
    overlaps the NDC rectangle (x0, y0, x1, y1). Primitives crossing the camera plane are
    dropped."""
    pts = np.asarray(points, dtype=np.float64)
    n, k = pts.shape[:2]
    if n == 0:
        return np.zeros(0, dtype=bool)
    xy, w = project(pts.reshape(-1, 3), view_proj)
    p = xy.reshape(n, k, 2)
    x0, y0, x1, y1 = rect_ndc
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    lo, hi = p.min(axis=1), p.max(axis=1)
    hit = (w.reshape(n, k) > 1e-9).all(axis=1)
    hit &= (lo[:, 0] <= x1) & (hi[:, 0] >= x0) & (lo[:, 1] <= y1) & (hi[:, 1] >= y0)
    idx = np.flatnonzero(hit)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    hit[idx] = ~_separated(p[idx], corners)
    return hit


def clipping_keep(clipping, points):
    """Mask of primitives (n, k, 3) with at least one vertex on the visible side of ``clipping``
    (a :class:`webgpu.clipping.Clipping` or None)."""
    pts = np.asarray(points, dtype=np.float64)
    keep = np.ones(pts.shape[:-1], dtype=bool)
    mode = int(getattr(clipping, "mode", 0) or 0) if clipping is not None else 0
    if mode & 3:
        n = np.array(clipping.normal, dtype=np.float64)
        nn = np.linalg.norm(n)
        n = n / nn if nn else np.array([0.0, 0.0, -1.0])
        # same as Clipping.update: the offset moves the plane and the sphere centre
        c = np.array(clipping.center, dtype=np.float64) + n * float(clipping.offset)
        if mode & 1:
            keep &= pts @ n - c @ n <= 0
        if mode & 2:
            keep &= np.linalg.norm(pts - c, axis=-1) <= float(clipping.radius)
    return keep.any(axis=-1) if keep.ndim > 1 else keep
