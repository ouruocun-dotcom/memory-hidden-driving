"""Long-record designs for the confidence-box certificate (Fig. 4a).

Same model, readout and lag as kinesin/calibration.py; N = 100 molecules observed for 4 or 16 s,
detector noise 0 or 0.3, 300 data sets per design and 999 bootstrap resamples. Trajectories are
streamed (core/sampler.py), so only per-molecule sums are kept; they are saved with the results.
"""
import json
import numpy as np
from scipy.linalg import expm
from core.kinesin import generator
from core.mori import stationary
from core.paths import output
from core.sampler import lag_sums
from core.stats import two_point_bounds, summarize, dmu_from_nu

R = 300
B = 999
N = 100
DT = .000367
LAG = 20

L, _ = generator(316.23)
p = stationary(L)
f = np.array([1, 1, 0, 0, 0, 0.])
g = f - p @ f
g0 = p @ (g * g)
gj = float(g @ expm(L * DT * LAG) @ (p * g))
P = np.maximum(expm(L * DT), 0)
P /= P.sum(0)
rows = []
for k, (T, noise) in enumerate([(4., 0.), (16., 0.), (4., .3), (16., .3)]):
    seed = 2026101811 + k
    steps = int(T / DT)
    V = lag_sums(P, p, f, R * N, steps, LAG, noise, seed).reshape(R, N, 4)
    truth = np.array([g0 + noise ** 2, gj])
    nu = max(0., -2 * gj / truth[0])
    boot = np.random.default_rng(seed + 100)
    vals = np.array([two_point_bounds(v, truth, boot.multinomial(N, np.full(N, 1 / N), B) / N) for v in V])
    np.savez_compressed(output(f'calibration_long_T{T}_s{noise}.npz'), statistics=vals, truth=truth, nu=nu,
                        molecule_sums=V)
    rec = dict(model='driven', N=N, T=T, noise=noise, steps=steps, dt=DT, lag=LAG, repeats=R, bootstrap=B,
               seed=seed, bootstrap_seed=seed + 100, truth_cov=truth.tolist(), nu_grid=nu)
    rec.update(summarize(vals, nu))
    rec['box_dmu_q10_median_q90'] = np.quantile(dmu_from_nu(vals[:, 3]), [.1, .5, .9]).tolist()
    rows.append(rec)
    json.dump(rows, open(output('calibration_long.json'), 'w'), indent=2)
    q = rec['box_dmu_q10_median_q90']
    print(f"T={T:4g} s noise={noise:3g}: box coverage {rec['box_coverage']['rate']:.3f}, "
          f"Delta mu bound median {q[1]:.3f} kT (10-90%: {q[0]:.3f}-{q[2]:.3f})", flush=True)
