"""Equilibrium control on the HP35 folding trajectory.

Indicator readouts of the three most populated macrostates are sampled every 1 ns. Their
autocovariances on the lag grids 1..12 ns and 2..48 ns get a simultaneous max-norm band from a
bootstrap over 30 blocks of 10 us. We report the Hankel witness and the grid variation excess.
"""
import json
import numpy as np
from core.inference import cm_witness, variation_box_lower
from core.paths import output
from hp35.common import load_macro, STEP

x = load_macro()[::STEP]
nb = 30
blen = len(x) // nb
rng = np.random.default_rng(3)
pops = np.bincount(x, minlength=12) / len(x)
out = {}
for state in np.argsort(-pops)[:3]:
    y = (x[:nb * blen] == state).astype(float).reshape(nb, blen)
    mu = y.mean()
    for nlags, step in [(12, 1), (24, 2)]:
        lags = step * np.arange(1, nlags + 1)

        def cov(blocks):
            yc = blocks - mu
            return np.array([np.mean(yc[:, :-l] * yc[:, l:]) for l in lags]), np.mean(yc * yc)

        g, v = cov(y)
        boots = []
        for b in range(400):
            gb, vb = cov(y[rng.integers(0, nb, nb)])
            boots.append(np.concatenate([[vb], gb]))
        est = np.concatenate([[v], g])
        rad = float(np.quantile(np.abs(np.array(boots) - est).max(1), 0.95))
        reject, witness = cm_witness(g, rad)
        c = np.concatenate([[1.0], g / v])
        if v > rad:
            r = np.r_[0.,rad*(1+np.abs(c[1:]))/(v-rad)]
            nu_low = variation_box_lower(c, r)
        else:
            nu_low = 0.0
        nu_hat = float(np.sum(np.abs(np.diff(c))) + abs(c[-1]) - 1)
        key = f'state{state + 1}_lags{step}x{nlags}'
        out[key] = dict(population=float(pops[state]), radius=rad, reject=bool(reject), witness=witness,
                        grid_variation_excess=nu_hat, variation_lower=nu_low, correlation=c.tolist())
        print(f"state {state + 1} (population {pops[state]:.3f}), lags {step}..{step * nlags} ns: reject {reject}, "
              f"grid excess {nu_hat:.4f}, minimum eigenvalues {[round(d['min_eigenvalue'], 6) for d in witness]}, "
              f"error bounds {[round(d['error_bound'], 4) for d in witness]}", flush=True)
json.dump(out, open(output('hp35_equilibrium_control.json'), 'w'), indent=1)
