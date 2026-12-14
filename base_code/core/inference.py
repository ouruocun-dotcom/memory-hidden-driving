"""Finite-sample tools: Hausdorff moment-cone witness and grid-variation lower bound."""
import numpy as np


def hausdorff_matrices(y):
    """Hankel matrices whose positivity characterizes the truncated Hausdorff moment cone
    for consecutive moments y_0, ..., y_m."""
    y = np.asarray(y, float)
    m = len(y) - 1
    if m < 1:
        raise ValueError('at least two consecutive moments are required')
    d = m // 2

    def hank(v, size):
        return np.array([[v[i + j] for j in range(size)] for i in range(size)])

    if m % 2 == 0:
        return [hank(y, d + 1), hank(y[1:-1] - y[2:], d)]
    return [hank(y[1:], d + 1), hank(y[:-1] - y[1:], d + 1)]


def cm_witness(y, radius):
    """Conservative eigenvalue witness given a common simultaneous radius for the entries of y.

    An h x h Hankel matrix built from entries with error at most r has operator error at most h r
    (2 h r for the differenced matrix). Rejects equilibrium if a minimum eigenvalue lies below
    minus its error bound.
    """
    rows = []
    for H, factor in zip(hausdorff_matrices(y), [1., 2.]):
        threshold = H.shape[0] * factor * radius
        mineig = float(np.linalg.eigvalsh(H)[0])
        rows.append(dict(min_eigenvalue=mineig, error_bound=threshold, reject=mineig < -threshold))
    return any(r['reject'] for r in rows), rows


def variation_box_lower(c, radius):
    """Lower bound on the grid variation excess of a normalized correlation c (with c[0] = 1)
    over a box of simultaneous radii (radius[0] must be zero)."""
    c = np.asarray(c, float)
    r = np.broadcast_to(np.asarray(radius, float), c.shape)
    if len(c) < 2 or np.any(r < 0) or abs(c[0] - 1) > 1e-10 or r[0] != 0:
        raise ValueError('c[0] must be 1 with zero radius')
    terms = np.maximum(0, np.abs(np.diff(c)) - r[1:] - r[:-1])
    return max(0., float(terms.sum() + max(0., abs(c[-1]) - r[-1]) - 1.))
