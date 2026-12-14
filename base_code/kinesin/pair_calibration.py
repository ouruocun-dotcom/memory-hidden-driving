"""Repeated-sampling calibration of the asymptotic independent-pair certificate.

For M independent pairs of stationary trajectories only the four endpoint states of each pair
matter, so each data set is drawn exactly as a multinomial over those 6^4 endpoint combinations.
2000 data sets per M; driven, reversible and fast two-state models as in kinesin/calibration.py.
"""
import itertools
import json
import numpy as np
from scipy.linalg import expm
from core.kinesin import generator
from core.mori import stationary
from core.paths import output
from core.stats import proportion

rng = np.random.default_rng(2026101602)
R = 2000
t = .000367 * 20
L, _ = generator(316.23)
p = stationary(L)
flow = L * p
L_rev = (flow + flow.T) / 2 / p
results = []
for name, A, f in [('driven', L, np.array([1, 1, 0, 0, 0, 0.])),
                   ('reversible', L_rev, np.array([1, 1, 0, 0, 0, 0.])),
                   ('boundary', np.array([[-2000, 2000], [2000, -2000.]]), np.array([0, 1.]))]:
    pi = stationary(A)
    J = expm(A * t) * pi[None, :]
    probs = []
    values = []
    for a, b, c, d in itertools.product(range(len(pi)), repeat=4):
        probs.append(J[b, a] * J[d, c])
        values.append([.5 * (f[a] - f[c]) ** 2, .5 * (f[a] - f[c]) * (f[b] - f[d])])
    probs = np.maximum(np.array(probs), 0)
    probs /= probs.sum()
    V = np.array(values)
    truth = probs @ V
    nu = max(0., -2 * truth[1] / truth[0])
    for M in [10000, 30000, 100000, 1000000]:
        counts = rng.multinomial(M, probs, R)
        g = counts @ V / M
        second = np.einsum('rk,ki,kj->rij', counts, V, V) / M
        C = (second - np.einsum('ri,rj->rij', g, g)) / (M - 1)
        signed = -2 * g[:, 1] / g[:, 0]
        grad = np.column_stack([2 * g[:, 1] / g[:, 0] ** 2, -2 / g[:, 0]])
        se = np.sqrt(np.maximum(0, np.einsum('ri,rij,rj->r', grad, C, grad)))
        low = np.maximum(0, signed - 1.644853627 * se)
        rec = dict(model=name, M=M, repeats=R, nu_exact=nu, coverage=proportion(low <= nu + 1e-12),
                   positive=proportion(low > 1e-12))
        results.append(rec)
        print(f"{name:10s} M={M:8d}: coverage {rec['coverage']['rate']:.4f}, positive {rec['positive']['rate']:.4f}")
json.dump(results, open(output('pair_calibration.json'), 'w'), indent=2)
