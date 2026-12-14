"""Variation certificates from independent pairs of stationary trajectories (Fig. 4b).

Binary readout in [0, 1], instantaneous sampling. The two-point grid {0, t*} uses the time of the
exact correlation minimum. Z_j = (Y1_0 - Y2_0)(Y1_j - Y2_j) / 2 estimates gamma_j without the mean.
Finite-sample: Hoeffding box of radius sqrt(log(2p/alpha) / (2M)) with p = 2, giving
nu_L = 2 max(0, -(g_j + r)) / (g_0 + r). Asymptotic: one-sided delta-method bound.
Five independent repeats per number of pairs M.
"""
import json
import math
import numpy as np
import scipy.linalg as sl
from core.kinesin import generator, chemical_potential, dmu_lower
from core.mori import MoriScalar, phase
from core.paths import output

rng = np.random.default_rng(20261015)
ALPHA = 0.05


def pairs(L, f, dt, nlag, M):
    P = sl.expm(L * dt)
    cum = np.cumsum(P, axis=0)
    w, v = np.linalg.eig(L)
    pi = np.real(v[:, np.argmin(np.abs(w))])
    pi /= pi.sum()
    out = []
    for _ in range(2):
        s = rng.choice(len(pi), size=M, p=pi)
        X = np.empty((M, nlag + 1))
        for k in range(nlag + 1):
            X[:, k] = f[s]
            r = rng.random(M)
            s = np.minimum((r[:, None] > cum[:, s].T).sum(1), len(pi) - 1)
        out.append(X)
    return out


def certificates(L, f, tstar, dt, M):
    j = int(round(tstar / dt))
    A, B = pairs(L, f, dt, j, M)
    Z0 = 0.5 * (A[:, 0] - B[:, 0]) ** 2
    Zj = 0.5 * (A[:, 0] - B[:, 0]) * (A[:, j] - B[:, j])
    g0, gj = Z0.mean(), Zj.mean()
    r = math.sqrt(math.log(2 * 2 / ALPHA) / (2 * M))
    finite_sample = 2 * max(0.0, -(gj + r)) / (g0 + r)
    C = np.cov(np.vstack([Z0, Zj])) / M
    nu_hat = 2 * max(0.0, -gj) / g0
    grad = np.array([2 * gj / g0 ** 2, -2 / g0]) if gj < 0 else np.zeros(2)
    se = math.sqrt(max(grad @ C @ grad, 0))
    asymptotic = max(0.0, nu_hat - 1.645 * se)
    return nu_hat, finite_sample, asymptotic


def q_of(nu):
    return math.sqrt(nu * (nu + 2))


if __name__ == '__main__':
    cases = [dict(ATP=316.23, obs=[1, 2]), dict(ATP=56.23, obs=[1, 2, 3]), dict(ATP=31.62, obs=[1, 4, 5, 6])]
    results = []
    for case in cases:
        L, w = generator(case['ATP'])
        dmu = chemical_potential(case['ATP'])
        f = np.zeros(6)
        f[[i - 1 for i in case['obs']]] = 1.0
        M = MoriScalar(L, f)
        lam, a = M.corr_modes()
        ts = np.linspace(0, 10 / np.min(np.abs(lam.real)), 20001)
        c = np.real(np.exp(-np.outer(ts, lam)) @ a)
        tstar = float(ts[np.argmin(c)])
        cmin = float(c.min())
        nu_exact = 2 * max(0, -cmin)
        dt = tstar / 20 if tstar > 0 else 1e-3
        print(f"\n{case['ATP']} uM, readout {case['obs']}: Delta mu = {dmu:.2f}, min c = {cmin:.4f} at "
              f"{tstar * 1e3:.2f} ms, exact two-point bound {dmu_lower(q_of(nu_exact)):.3f} kT", flush=True)
        row = dict(ATP=case['ATP'], obs=case['obs'], dmu=dmu, phi_exact=phase(M.chat_zeros()), cmin=cmin, tstar_s=tstar,
                   nu_two_point_exact=nu_exact, dmu_low_two_point_exact=dmu_lower(q_of(nu_exact)), tv=[])
        if cmin < 0:
            for npairs in [10 ** 4, 3 * 10 ** 4, 10 ** 5, 3 * 10 ** 5, 10 ** 6]:
                reps = [certificates(L, f, tstar, dt, npairs) for _ in range(5)]
                fs = [x[1] for x in reps]
                asy = [x[2] for x in reps]
                rec = dict(M_pairs=npairs, molecule_time_s=2 * npairs * tstar,
                           nu_hat_mean=float(np.mean([x[0] for x in reps])),
                           finite_sample_detect_frac=float(np.mean(np.array(fs) > 0)),
                           finite_sample_dmu_low_median=float(np.median([dmu_lower(q_of(x)) for x in fs])),
                           asymptotic_detect_frac=float(np.mean(np.array(asy) > 0)),
                           asymptotic_dmu_low_median=float(np.median([dmu_lower(q_of(x)) for x in asy])))
                row['tv'].append(rec)
                print(f"  {npairs:8d} pairs ({rec['molecule_time_s']:.0f} molecule s): "
                      f"finite-sample {rec['finite_sample_dmu_low_median']:.3f} kT, "
                      f"asymptotic {rec['asymptotic_dmu_low_median']:.3f} kT", flush=True)
        results.append(row)
    json.dump(results, open(output('pair_design.json'), 'w'), indent=1)
