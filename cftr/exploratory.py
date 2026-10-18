"""Exploratory diagnostics of the CFTR covariance; not part of the fixed protocol.

1. Variance decomposition of the 5 s windows: white component (lag 0 minus lag 1), decay between
   0.1 and 2 s, plateau at 2 s, and the share of variance carried by per-molecule means.
2. Longer windows (10, 20, 40 s; surviving molecules only) and the non-monotone excess on lags >= 1,
   which does not change when a constant is added to the covariance.
3. The same for the idealized Idl trace.
4. Discrete second differences of the covariance with a hierarchical bootstrap (500 resamples);
   a completely monotone covariance is convex.
"""
import json
import numpy as np
from cftr.data import experiment
from core.paths import output

DATA = [experiment(k) for k in range(1, 9)]


def windows(key, W, clip):
    out = []
    for d in DATA:
        X = d[key][d['last'] >= W, :W]
        out.append(np.clip(X, 0, 1) if clip else X)
    return out


def covariance(X, lags):
    Xc = X - X.mean()
    W = X.shape[1]
    return np.array([np.mean(Xc[:, :W - l] * Xc[:, l:]) if l > 0 else np.mean(Xc * Xc) for l in lags])


def pooled(per, lags):
    return np.mean([covariance(X, lags) for X in per], 0)


def nonmonotone_excess(c):
    """sum |c_{k+1} - c_k| - (c_first - c_last); zero if and only if c is nonincreasing."""
    return max(0.0, float(np.sum(np.abs(np.diff(c))) - (c[0] - c[-1])))


out = {}
lags = np.arange(0, 21)
per = windows('fret', 50, True)
cov = pooled(per, lags)
out['variance_decomposition_5s'] = dict(total=float(cov[0]), white=float(cov[0] - cov[1]),
                                        decay_01_to_2s=float(cov[1] - cov[20]), plateau_2s=float(cov[20]))
out['molecule_mean_variance_fraction_5s'] = float(np.mean([X.mean(1).var() / X.var() for X in per]))
print('5 s windows: variance', {k: round(v, 5) for k, v in out['variance_decomposition_5s'].items()})
print(f"share of variance in per-molecule means: {out['molecule_mean_variance_fraction_5s']:.3f}")

for W in [100, 200, 400]:
    L = np.unique(np.round(np.logspace(0, np.log10(W // 2), 25)).astype(int))
    per = windows('fret', W, True)
    c = pooled(per, np.concatenate([[0], L]))
    c = c / c[0]
    out[f'fret_{W // 10}s'] = dict(molecules=int(sum(len(X) for X in per)), lags_s=(L * .1).tolist(),
                                    correlation=c[1:].tolist(), nonmonotone_excess=nonmonotone_excess(c[1:]))
    print(f'FRET, {W // 10} s windows ({sum(len(X) for X in per)} molecules): c falls from {c[1]:.3f} to '
          f'{c[-1]:.3f} at {L[-1] / 10:g} s; non-monotone excess {nonmonotone_excess(c[1:]):.4f}')

for W in [50, 200]:
    L = np.arange(0, min(W // 2, 100) + 1)
    per = windows('idl', W, False)
    c = pooled(per, L)
    c = c / c[0]
    out[f'idl_{W // 10}s'] = dict(molecules=int(sum(len(X) for X in per)), min_correlation=float(c.min()),
                                   nonmonotone_excess=nonmonotone_excess(c[1:]))
    print(f'Idl, {W // 10} s windows: minimum c {c.min():.3f}; non-monotone excess {nonmonotone_excess(c[1:]):.4f}')

rng = np.random.default_rng(11)
for key, W, clip in [('fret', 50, True), ('fret', 200, True), ('idl', 200, False)]:
    lags = np.arange(1, (20 if W == 50 else 60) + 1)
    per = windows(key, W, clip)
    c = pooled(per, lags)
    d2 = c[2:] - 2 * c[1:-1] + c[:-2]
    boots = []
    for _ in range(500):
        chosen = rng.integers(0, 8, 8)
        cb = np.mean([covariance(per[e][rng.integers(0, len(per[e]), len(per[e]))], lags) for e in chosen], 0)
        boots.append(cb[2:] - 2 * cb[1:-1] + cb[:-2])
    z = d2 / np.array(boots).std(0)
    j = int(np.argmin(z))
    out[f'convexity_{key}_{W // 10}s'] = dict(most_negative_d2_over_se=float(z[j]), at_lag_s=float(lags[j + 1] / 10),
                                               negative_second_differences=int(np.sum(d2 < 0)), lags=len(d2))
    print(f'{key}, {W // 10} s windows: most negative second difference {z[j]:.2f} standard errors at {lags[j + 1] / 10:.1f} s')
json.dump(out, open(output('cftr_exploratory.json'), 'w'), indent=1)
