import numpy as np

Z95 = 1.95996398454


def wilson(k, n):
    """95% Wilson interval for a binomial proportion k/n."""
    p = k / n
    d = 1 + Z95 * Z95 / n
    c = (p + Z95 * Z95 / (2 * n)) / d
    h = Z95 * np.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def proportion(event):
    k = int(np.sum(event))
    n = len(event)
    return dict(count=k, rate=k / n, wilson95=wilson(k, n))


def dmu_from_nu(nu):
    """Kinesin chemical-potential bound (kT) from a variation excess nu."""
    nu = np.asarray(nu)
    return 6 * np.arctanh(np.sqrt(nu * (nu + 2)) / np.sqrt(3))


def covstat(v, weights):
    """Lag-0 and lag-j covariances about a common mean from per-molecule sums.

    Columns of v: mean(y), mean(y^2), mean(y_k y_{k+j}), mean(y_k + y_{k+j}).
    Each row of `weights` gives one (bootstrap) weighting of the molecules.
    """
    a = weights @ v
    mu = a[:, 0]
    return np.column_stack([a[:, 1] - mu * mu, a[:, 2] - mu * a[:, 3] + mu * mu])


def two_point_bounds(v, truth, W):
    """Lower confidence bounds on the two-point variation excess for one data set.

    v: per-molecule sums (N x 4); truth: exact (gamma_0, gamma_j); W: bootstrap weights (B x N).
    Returns [signed bootstrap, clipped bootstrap, fixed-mean bootstrap, confidence box,
    box covers truth, gamma_0 estimate, gamma_j estimate].
    """
    N = len(v)
    g = covstat(v, np.full((1, N), 1 / N))[0]
    gb = covstat(v, W)
    # Signed statistic with the mean and normalization recomputed in every resample.
    signed = -2 * g[1] / g[0]
    sb = -2 * gb[:, 1] / gb[:, 0]
    signed_low = max(0., 2 * signed - np.quantile(sb, .95))
    # Same statistic, clipped at zero before the bootstrap.
    clipped = max(0., signed)
    clipped_low = max(0., 2 * clipped - np.quantile(np.maximum(0., sb), .95))
    # Bootstrap that keeps the mean of the original sample fixed.
    mu = v[:, 0].mean()
    vg = np.column_stack([v[:, 1] - 2 * mu * v[:, 0] + mu * mu, v[:, 2] - mu * v[:, 3] + mu * mu])
    bg = W @ vg
    fixed_low = max(0., 2 * clipped - np.quantile(np.maximum(0., -2 * bg[:, 1] / bg[:, 0]), .95))
    # Simultaneous studentized box for (gamma_0, gamma_j); minimize the variation over the box.
    scale = np.maximum(np.std(gb, axis=0, ddof=1), 1e-15)
    crit = np.quantile(np.max(np.abs((gb - g) / scale), axis=1), .95)
    rad = crit * scale
    box_low = 2 * max(0., -(g[1] + rad[1])) / (g[0] + rad[0])
    covered = float(np.all(np.abs(g - truth) <= rad))
    return [signed_low, clipped_low, fixed_low, box_low, covered, *g]


METHODS = [('signed', 0), ('clipped', 1), ('fixed_mean', 2), ('box', 3)]


def summarize(vals, nu):
    rec = {}
    for name, col in METHODS:
        rec[name + '_coverage'] = proportion(vals[:, col] <= nu + 1e-12)
        rec[name + '_positive'] = proportion(vals[:, col] > 1e-12)
    rec['covariance_box_coverage'] = proportion(vals[:, 4] > 0)
    return rec
