"""Repeated-sampling performance of the finite-data variation certificates (Fig. C1a,b).

Kinesin network at 316.23 uM ATP, readout 1{1,2}, sampling interval 0.367 ms, lag j = 20.
Designs: N = 100 or 25 molecules, T = 1 or 0.1 s per molecule, detector noise 0 or 0.3.
Models: the driven network, a reversible network with the same stationary distribution
(symmetrized stationary fluxes), and a fast symmetric two-state chain whose covariance at the
chosen lag is essentially zero. 300 independent data sets per design and 999 molecule-level
bootstrap resamples per data set. The target is the exact two-point variation on the same grid,
normalized by the lag-0 variance including detector noise.
"""
import json
import numpy as np
from scipy.linalg import expm
from core.kinesin import generator
from core.mori import stationary
from core.paths import output
from core.stats import two_point_bounds, summarize

R = 300
B = 999
DT = .000367
LAG = 20
rng = np.random.default_rng(2026101601)

L, _ = generator(316.23)
pi = stationary(L)
flow = L * pi[None, :]
L_rev = (flow + flow.T) / 2 / pi[None, :]
models = [('driven', L, np.array([1, 1, 0, 0, 0, 0.])),
          ('reversible', L_rev, np.array([1, 1, 0, 0, 0, 0.])),
          ('boundary', np.array([[-2000., 2000.], [2000., -2000.]]), np.array([0., 1.]))]
designs = [(100, 1., 0.), (25, 1., 0.), (100, .1, 0.), (100, 1., .3), (25, .1, .3)]
records = []
for model, A, f in models:
    for N, T, noise in designs:
        p = stationary(A)
        g = f - p @ f
        g0 = p @ (g * g)
        gj = (g @ expm(A * (LAG * DT)) @ (p * g)).real
        truth = np.array([g0 + noise ** 2, gj])
        nu = max(0., -2 * gj / truth[0])
        P = np.maximum(expm(A * DT), 0)
        P /= P.sum(0)
        cum = P.cumsum(0)
        n = int(T / DT)
        s = rng.choice(len(p), R * N, p=p)
        X = np.empty((R * N, n), np.float32)
        for k in range(n):
            X[:, k] = f[s]
            u = rng.random(len(s))
            s = np.minimum((u[:, None] > cum[:, s].T).sum(1), len(p) - 1)
        if noise:
            X += rng.normal(0, noise, X.shape).astype(np.float32)
        X = X.astype(float)
        v = np.column_stack([X.mean(1), (X * X).mean(1), (X[:, :-LAG] * X[:, LAG:]).mean(1),
                             (X[:, :-LAG] + X[:, LAG:]).mean(1)]).reshape(R, N, 4)
        del X
        vals = []
        for k in range(R):
            W = rng.multinomial(N, np.full(N, 1 / N), size=B) / N
            vals.append(two_point_bounds(v[k], truth, W))
        vals = np.array(vals)
        np.savez_compressed(output(f'calibration_{model}_N{N}_T{T}_s{noise}.npz'), statistics=vals, truth=truth, nu=nu)
        rec = dict(model=model, N=N, T=T, noise=noise, repeats=R, bootstrap=B, truth_cov=truth.tolist(), nu_grid=nu)
        rec.update(summarize(vals, nu))
        records.append(rec)
        json.dump(records, open(output('calibration.json'), 'w'), indent=2)
        print(f"{model:10s} N={N:3d} T={T:3g} s noise={noise:3g}: coverage signed {rec['signed_coverage']['rate']:.3f}, "
              f"box {rec['box_coverage']['rate']:.3f}; positive signed {rec['signed_positive']['rate']:.3f}, "
              f"box {rec['box_positive']['rate']:.3f}", flush=True)
