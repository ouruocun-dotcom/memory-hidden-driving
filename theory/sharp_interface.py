"""Overdamped diffusion in a four-well potential on [-2, 2], discretized by the square-root
approximation (which keeps detailed balance), lumped into x < 0 and x > 0.

As the grid is refined (n = 80 ... 1280) we follow M_LL, M_LL + int K_LL (the Hummer-Szabo value),
K_LL(t) at fixed t > 0, the local slope d ln K_LL / d ln t at short times, and the ratio of K_LL(t)
to the leading term rho_eq(0) sqrt(D) / (4 sqrt(pi) Pi_L) t^(-3/2).
Two potentials: central barrier 6 kT with side barriers 3 kT, and the reverse.
"""
import json
import numpy as np
from core.lumping import LumpedGME
from core.paths import output


def potential(x, central, side):
    """Wells at +-0.5 and +-1.5, barrier `central` at 0 and `side` at +-1, steep walls beyond |x| = 2."""
    return np.where(np.abs(x) < 1, central, side) * 0.5 * (1 + np.cos(2 * np.pi * x)) + 200 * np.maximum(np.abs(x) - 2, 0) ** 2


def sqra(x, V, D=1.0):
    n = len(x)
    h = x[1] - x[0]
    L = np.zeros((n, n))
    for i in range(n - 1):
        k_f = D / h ** 2 * np.exp(-(V[i + 1] - V[i]) / 2)
        k_b = D / h ** 2 * np.exp(-(V[i] - V[i + 1]) / 2)
        L[i + 1, i] += k_f
        L[i, i] -= k_f
        L[i, i + 1] += k_b
        L[i + 1, i + 1] -= k_b
    return L


def model(n, central, side):
    x = np.linspace(-2, 2, n + 1)[:-1] + 2.0 / n
    V = potential(x, central, side)
    g = LumpedGME(sqra(x, V), [list(np.where(x < 0)[0]), list(np.where(x > 0)[0])])
    rho, weights = g.kernel_modes()
    rates = np.real(rho)
    w = np.array([np.real(W[0, 0]) for W in weights])
    p = np.exp(-V)
    p /= p.sum() * (x[1] - x[0])
    rho0 = p[np.argmin(abs(x))] / g.Pi[0]
    return g, rates, w, rho0


out = {}
times = np.array([2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2])
for central, side in [(6.0, 3.0), (3.0, 6.0)]:
    rows = []
    print(f'central barrier {central} kT, side barriers {side} kT')
    for n in [80, 160, 320, 640, 1280]:
        g, rates, w, rho0 = model(n, central, side)
        K = np.array([np.sum(w * np.exp(-rates * t)) for t in times])
        slopes = np.diff(np.log(K)) / np.diff(np.log(times))
        leading = rho0 / (4 * np.sqrt(np.pi)) * times ** -1.5
        rows.append(dict(n=n, M_LL=float(g.M[0, 0]), hummer_szabo_LL=float((g.M + g.K_integral())[0, 0]),
                         times=times.tolist(), K_LL=K.tolist(), local_slopes=slopes.tolist(),
                         ratio_to_leading_term=(K / leading).tolist()))
        print(f'  n={n:5d}  M_LL={g.M[0, 0]:9.3f}  M_LL+int K_LL={rows[-1]["hummer_szabo_LL"]:.6f}  '
              f'slope at 2e-4: {slopes[0]:.3f}  K/leading at 2e-4, 1e-3: {K[0] / leading[0]:.3f}, {K[2] / leading[2]:.3f}',
              flush=True)
    out[f'central{central:g}_side{side:g}'] = rows
json.dump(out, open(output('sharp_interface.json'), 'w'), indent=1)
