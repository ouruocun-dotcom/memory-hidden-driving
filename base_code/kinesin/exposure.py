"""Exposure-integrated binary readout (Fig. C1c,d).

Exact continuous-time trajectories are integrated over nonoverlapping exposures of width
0.367-12 ms. The latent variance mu(1 - mu) of the binary readout is used as the denominator,
with mu and the lag covariance re-estimated in every bootstrap resample.
200 data sets of 100 molecules observed for 0.2 s each; detector noise 0 or 0.3.
"""
import json
import numpy as np
from core.kinesin import generator
from core.mori import MoriScalar, stationary
from core.paths import output
from core.stats import dmu_from_nu

rng = np.random.default_rng(2026101603)
L, _ = generator(316.23)
f = np.array([1, 1, 0, 0, 0, 0.])
pi = stationary(L)
M = MoriScalar(L, f)
lam, a = M.corr_modes()
v = M.var
rates = -L.diagonal()
jump = L.copy()
np.fill_diagonal(jump, 0)
jump /= rates
cum = jump.cumsum(0)
R = 200
N = 100
B = 999
T = .2


def estimate(g):
    mean = g[..., 0]
    cov = g[..., 1] - mean * g[..., 2] + mean ** 2
    return -2 * cov / (mean * (1 - mean))


results = []
for width in [.000367, .001, .003, .006, .012]:
    n = int(T / width)
    lag = max(1, round(.00734 / width))
    t = lag * width
    x = lam * width
    # Population covariance of the binned signal at a nonoverlapping lag, and the binned variance.
    cv = v * np.real(np.sum(a * np.exp(-lam * (t - width)) * (-np.expm1(-x)) ** 2 / x ** 2))
    vb = v * np.real(np.sum(a * 2 * (np.expm1(-x) + x) / x ** 2))
    nu = max(0., -2 * cv / v)
    Y = np.empty((R * N, n))
    edges = np.arange(n + 1) * width
    for m in range(R * N):
        s = rng.choice(6, p=pi)
        clock = 0.
        times = [0.]
        areas = [0.]
        states = [s]
        area = 0.
        while clock < edges[-1]:
            end = clock + rng.exponential(1 / rates[s])
            area += f[s] * (end - clock)
            clock = end
            times.append(clock)
            areas.append(area)
            s = min(int(np.searchsorted(cum[:, s], rng.random())), 5)
            states.append(s)
        ix = np.searchsorted(times, edges, side='right') - 1
        integral = np.array(areas)[ix] + f[np.array(states)[ix]] * (edges - np.array(times)[ix])
        Y[m] = np.diff(integral) / width
    for noise in [0., .3]:
        X = Y + noise * rng.normal(size=Y.shape)
        V = np.column_stack([X.mean(1), (X[:, :-lag] * X[:, lag:]).mean(1),
                             (X[:, :-lag] + X[:, lag:]).mean(1)]).reshape(R, N, 3)
        stats = []
        for r in range(R):
            w = rng.multinomial(N, np.full(N, 1 / N), B) / N
            h = estimate(V[r].mean(0))
            hb = estimate(w @ V[r])
            stats.append([max(0., 2 * h - np.quantile(hb, .95)), h])
        vals = np.array(stats)
        np.savez_compressed(output(f'exposure_{width}_{noise}.npz'), statistics=vals, target_nu=nu)
        rec = dict(exposure=width, lag=lag, t=t, noise=noise, N=N, T=T, R=R, B=B, latent_variance=v,
                   binned_variance=vb, binned_covariance=cv, target_nu=nu, target_dmu=float(dmu_from_nu(nu)),
                   median_lower_nu=float(np.median(vals[:, 0])), positive_fraction=float(np.mean(vals[:, 0] > 0)),
                   coverage=float(np.mean(vals[:, 0] <= nu + 1e-12)),
                   median_dmu_lower=float(dmu_from_nu(float(np.median(vals[:, 0])))))
        results.append(rec)
        print(f"exposure {width * 1e3:6.3f} ms, noise {noise}: target {rec['target_dmu']:.3f} kT, "
              f"median bound {rec['median_dmu_lower']:.3f} kT, coverage {rec['coverage']:.3f}", flush=True)
    json.dump(results, open(output('exposure.json'), 'w'), indent=2)
