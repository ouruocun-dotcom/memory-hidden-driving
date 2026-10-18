"""Sensitivity of the kinesin zero-channel ratios to the amplitude threshold used to drop
numerically dark modes (thresholds 1e-7, 1e-9 and 1e-12)."""
import json
import numpy as np
from core.kinesin import generator, READOUTS
from core.mori import MoriScalar, phase
from core.paths import output

rows = []
for ATP in 10 ** np.linspace(-1, 4, 21):
    L, _ = generator(ATP)
    for subset in READOUTS:
        f = np.zeros(6)
        f[list(subset)] = 1
        M = MoriScalar(L, f)
        rho, res = M.kernel_modes()
        row = dict(ATP=float(ATP), obs=[x + 1 for x in subset], thresholds=[])
        for tol in [1e-7, 1e-9, 1e-12]:
            zz = M.chat_zeros(tol)
            active = -rho[abs(res) > tol * max(abs(res).sum(), 1e-300)]
            row['thresholds'].append(dict(tol=tol, zeros=len(zz), active_poles=len(active),
                                          ratio=phase(zz), active_pole_ratio=phase(active)))
        rows.append(row)
json.dump(rows, open(output('zero_thresholds.json'), 'w'), indent=1)
spread = max(np.ptp([x['ratio'] for x in r['thresholds']]) for r in rows)
print(f'{len(rows)} readouts; largest change of a single readout ratio across thresholds: {spread:.4g}')
best_spread = best_gap = 0.
for ATP in sorted({r['ATP'] for r in rows}):
    group = [r for r in rows if r['ATP'] == ATP]
    best = [max(r['thresholds'][i]['ratio'] for r in group) for i in range(3)]
    best_active = [max(r['thresholds'][i]['active_pole_ratio'] for r in group) for i in range(3)]
    best_spread = max(best_spread, np.ptp(best))
    best_gap = max(best_gap, max(abs(a - b) for a, b in zip(best, best_active)))
print(f'best ratio per ATP: largest change across thresholds {best_spread:.2g}, '
      f'largest difference from the residue-pruned kernel poles {best_gap:.2g}')
