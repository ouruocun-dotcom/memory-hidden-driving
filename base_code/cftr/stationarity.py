"""Mean FRET in the first and second halves of the 5 s windows (a descriptive stationarity check)."""
import json
import numpy as np
from cftr.data import read
from core.paths import output

rows = []
for k in range(1, 9):
    x = np.clip(read(k, max_rows=50)[:, 1::4], 0, 1)
    delta = x[25:].mean(0) - x[:25].mean(0)
    rows.append(dict(experiment=k, mean_early=float(x[:25].mean()), mean_late=float(x[25:].mean()),
                     late_minus_early=float(delta.mean()), standard_error=float(delta.std(ddof=1) / np.sqrt(len(delta)))))
d = np.array([x['late_minus_early'] for x in rows])
out = dict(experiments=rows, mean_shift=float(d.mean()), standard_error=float(d.std(ddof=1) / np.sqrt(8)))
json.dump(out, open(output('cftr_stationarity.json'), 'w'), indent=2)
print(f"late minus early mean FRET: {out['mean_shift']:.4f} +/- {out['standard_error']:.4f} (across experiments)")
