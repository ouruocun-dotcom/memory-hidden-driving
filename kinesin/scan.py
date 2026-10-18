"""Model-based certificates for the kinesin network over ATP (Fig. 3).

For every [ATP] (ADP = Pi = 100 uM, zero load) and each of the 31 binary readouts:
  zero channel:      phi = largest oscillation-to-decay ratio of the zeros of chat;
  variation channel: nu = grid total variation of c(t) minus one (5000 log-spaced times);
  combined:          q = max(phi, sqrt(nu (nu + 2))), Delta mu >= 6 artanh(q / sqrt 3).
The main scan uses row [15]; the balance convention and rows [9] and [12] are varied separately.
"""
import json
import math
import numpy as np
import scipy.linalg as sl
from core.kinesin import generator, chemical_potential, dmu_lower, parameters, affinity, READOUTS
from core.mori import MoriScalar, phase
from core.paths import output


def grid_variation(M):
    w = np.linalg.eigvals(M.S)
    nz = np.abs(w) > 1e-9
    lmin = np.min(np.abs(w[nz].real))
    lmax = np.max(np.abs(w))
    ts = np.concatenate([[0.0], np.logspace(np.log10(1e-3 / lmax), np.log10(40 / lmin), 5000)])
    lam, a = M.corr_modes()
    c = np.real(np.exp(-np.outer(ts, lam)) @ a)
    return float(np.sum(np.abs(np.diff(c))) + abs(c[-1]) - 1.0), ts, c


def scan(row='15', policy='derive_k65', ATPs=None):
    ATPs = ATPs if ATPs is not None else 10 ** np.linspace(-1, 4, 21)
    rows = []
    for ATP in ATPs:
        L, w = generator(float(ATP), row=row, policy=policy)
        dmu = chemical_potential(ATP)
        ev = np.linalg.eigvals(L)
        real_spectrum = bool(np.max(np.abs(ev.imag)) < 1e-8 * np.max(np.abs(ev)))
        best = dict(phi=(0.0, None), nu=(0.0, None), q=(0.0, None))
        for s in READOUTS:
            f = np.zeros(6)
            f[list(s)] = 1.0
            M = MoriScalar(L, f)
            ratio = phase(M.chat_zeros())
            nu, _, _ = grid_variation(M)
            q = max(ratio, math.sqrt(max(nu, 0) * (max(nu, 0) + 2)))
            states = [i + 1 for i in s]
            if ratio > best['phi'][0]:
                best['phi'] = (ratio, states)
            if nu > best['nu'][0]:
                best['nu'] = (nu, states)
            if q > best['q'][0]:
                best['q'] = (q, states)
        q_nu = math.sqrt(best['nu'][0] * (best['nu'][0] + 2))
        r = dict(row=row, policy=policy, ATP_uM=float(ATP), dmu=dmu, A_star=2 * dmu, real_micro_spectrum=real_spectrum,
                 phi=best['phi'][0], phi_obs=best['phi'][1], nu=best['nu'][0], nu_obs=best['nu'][1],
                 q_combined=best['q'][0], q_obs=best['q'][1],
                 dmu_low_phase=dmu_lower(best['phi'][0]), dmu_low_TV=dmu_lower(q_nu),
                 dmu_low_combined=dmu_lower(best['q'][0]), Astar_low_topology_free=2 * math.pi * best['q'][0])
        rows.append(r)
        print(f"[{row}/{policy}] ATP {ATP:9.2f} uM  dmu {dmu:5.2f}  real spectrum {str(real_spectrum):5s}  "
              f"zero {r['dmu_low_phase']:.3f}  variation {r['dmu_low_TV']:.3f}  "
              f"combined {r['dmu_low_combined']:.3f} ({100 * r['dmu_low_combined'] / dmu:.1f}%)", flush=True)
    return rows


if __name__ == '__main__':
    p = parameters()
    print(f"row [15]: kappa_65 = {p['k65']:.10f} (derived), kappa_54 = {p['k54']:.6e}")
    for row in ['15', '9', '12']:
        for policy in ['derive_k65', 'derive_k16']:
            L, w = generator(1000., row=row, policy=policy)
            mu = chemical_potential(1000.)
            assert abs(affinity(w, [1, 2, 5, 6]) - mu) < 1e-10 and abs(affinity(w, [4, 5, 2, 3]) - mu) < 1e-10
            assert abs(affinity(w, [1, 2, 3, 4, 5, 6]) - 2 * mu) < 1e-10
    print('cycle affinities: forward = backward = Delta mu, futile = 2 Delta mu (checked for all rows)\n')
    out = dict(main=scan())
    out['derive_k16'] = scan(policy='derive_k16', ATPs=10 ** np.linspace(-1, 4, 11))
    out['row9'] = scan(row='9', ATPs=10 ** np.linspace(-1, 4, 11))
    out['row12'] = scan(row='12', ATPs=10 ** np.linspace(-1, 4, 11))
    diffs = []
    for ATP in [10.0, 1000.0]:
        L, w = generator(ATP)
        for s in [(0, 1), (0, 2), (0, 1, 2)]:
            f = np.zeros(6)
            f[list(s)] = 1.0
            M = MoriScalar(L, f)
            nu, ts, c = grid_variation(M)
            c2 = np.array([M.u @ sl.expm(M.S * t) @ M.u for t in ts])
            diffs.append(float(np.max(np.abs(c - c2))))
    out['modal_vs_expm_max_abs_diff'] = max(diffs)
    print('largest difference between modal and matrix-exponential correlations:', max(diffs))
    print('\nparameters      max zero bound      max variation bound   max fraction   variation bound, real spectrum, ATP >= 100 uM')
    for key in ['main', 'derive_k16', 'row9', 'row12']:
        rows = out[key]
        z = max(rows, key=lambda r: r['dmu_low_phase'])
        v = max(rows, key=lambda r: r['dmu_low_TV'])
        frac = max(r['dmu_low_combined'] / r['dmu'] for r in rows)
        real = [r['dmu_low_TV'] for r in rows if r['real_micro_spectrum'] and r['ATP_uM'] >= 100]
        print(f"{key:12s} {z['dmu_low_phase']:5.2f} kT ({z['ATP_uM']:6.1f} uM)  {v['dmu_low_TV']:5.2f} kT ({v['ATP_uM']:6.1f} uM)"
              f"   {100 * frac:5.1f}%         {min(real):.2f}-{max(real):.2f} kT")
    json.dump(out, open(output('kinesin_scan.json'), 'w'), indent=1)
