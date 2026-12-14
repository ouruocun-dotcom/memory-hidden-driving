"""Recovering memory poles from sampled correlations by matrix-pencil fits.

Exact correlations of two kinesin readouts are sampled on several grids and fitted with several
model orders; the zeros of the fitted chat are compared with the exact ones. A second part adds
independent Gaussian perturbations of size 1e-8 to 1e-3 to the 1 ms correlation grid.
"""
import json
import numpy as np
from scipy.linalg import hankel
from core.kinesin import generator
from core.mori import MoriScalar, phase, zeros_from_modes
from core.paths import output
from core.pencil import matrix_pencil

CASES = [(31.62, [0, 3, 4, 5]), (3162.27766, [0, 2])]

fits = []
for ATP, obs in CASES:
    L, _ = generator(ATP)
    f = np.zeros(6)
    f[obs] = 1
    M = MoriScalar(L, f)
    lam, a = M.corr_modes()
    z = M.chat_zeros()
    exact = phase(z)
    for dt, K in [(.001, 150), (.0001, 1500), (.00001, 1500), (.000001, 1500)]:
        y = np.real(np.exp(-np.outer(np.arange(1, K + 1) * dt, lam)) @ a)
        sv = np.linalg.svd(hankel(y[:K // 2], y[K // 2 - 1:]), compute_uv=False)
        for order in [3, 4, 5]:
            try:
                lm, am = matrix_pencil(y, dt, order)
                a0 = am * np.exp(lm * dt)
                a0 /= a0.sum()
                zz = zeros_from_modes(lm, a0)
                ratio = phase(zz)
                err = max([min(abs(v - zz)) for v in z]) if len(zz) else np.inf
                fit = np.real(np.exp(-np.outer(np.arange(K) * dt, lm)) @ am)
                rel = np.linalg.norm(fit - y) / np.linalg.norm(y)
            except Exception:
                ratio, err, rel = 0, float('inf'), float('inf')
            fits.append(dict(ATP=ATP, obs=[x + 1 for x in obs], dt=dt, K=K, order=order, exact_ratio=exact,
                             fitted_ratio=ratio, max_zero_error=err, relative_fit_error=rel,
                             singular_value_ratios=(sv[:6] / sv[0]).tolist(),
                             decay_rates=[[float(x.real), float(x.imag)] for x in lam],
                             amplitudes_abs=np.abs(a).tolist()))
            print(f"ATP {ATP:8.2f}  dt {dt:.0e} s  K {K:5d}  order {order}: ratio {ratio:.6f} "
                  f"(exact {exact:.6f}), zero error {err:.3g}", flush=True)

rng = np.random.default_rng(2026101604)
perturbed = []
for ATP, obs in CASES:
    L, _ = generator(ATP)
    f = np.zeros(6)
    f[obs] = 1
    M = MoriScalar(L, f)
    lam, a = M.corr_modes()
    dt = .001
    K = 150
    order = 4 if ATP < 100 else 3
    y = np.real(np.exp(-np.outer(np.arange(1, K + 1) * dt, lam)) @ a)
    for eps in [0, 1e-8, 1e-6, 1e-4, 1e-3]:
        ratios = []
        for rep in range(100):
            lm, am = matrix_pencil(y + eps * rng.normal(size=K), dt, order)
            ratios.append(phase(zeros_from_modes(lm, am * np.exp(lm * dt))))
        q = np.quantile(ratios, [.1, .5, .9])
        perturbed.append(dict(ATP=ATP, dt=dt, K=K, order=order, perturbation=eps, repeats=100,
                              exact_ratio=phase(M.chat_zeros()), q10_median_q90=q.tolist()))
        print(f"ATP {ATP:8.2f}  perturbation {eps:.0e}: ratio 10/50/90% = {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}")
json.dump(dict(fits=fits, perturbed=perturbed), open(output('zero_fits.json'), 'w'), indent=2)
