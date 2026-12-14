"""Basic properties of the eight CFTR files: frames, time axis, molecules, padding, and the relation
FRET = acceptor / (donor + acceptor) on all nonzero FRET samples. Zeros inside a trace (before the
padding) occur where the total intensity donor + acceptor is close to zero; they are counted separately."""
import json
import numpy as np
from cftr.data import read
from core.paths import output

rows = []
for k in range(1, 9):
    a = read(k)
    t = a[:, 0]
    fret, donor, acceptor = a[:, 1::4], a[:, 3::4], a[:, 4::4]
    frames = np.arange(1, len(t) + 1)
    last = np.max(np.where(fret != 0, frames[:, None], 0), axis=0)
    valid = frames[:, None] <= last[None, :]
    internal = (fret == 0) & valid
    good = (fret != 0) & (np.abs(donor + acceptor) > 1e-6)
    ratio_error = np.abs(fret[good] - acceptor[good] / (donor + acceptor)[good])
    rows.append(dict(experiment=k, frames=len(t), first_time=float(t[0]), last_time=float(t[-1]),
                     dt=float(np.median(np.diff(t))), molecules=fret.shape[1],
                     valid_frames_median=float(np.median(last)), valid_frames_total=int(last.sum()),
                     internal_zeros=int(internal.sum()),
                     internal_zero_total_intensity_median_abs=float(np.median(np.abs(donor + acceptor)[internal])),
                     fret_ratio_max_error=float(ratio_error.max()), fret_range=[float(fret[fret != 0].min()), float(fret[fret != 0].max())]))
    r = rows[-1]
    print(f"expt_{k}.txt: {r['frames']} frames, {r['first_time']:g}-{r['last_time']:g} s, dt {r['dt']:g} s, "
          f"{r['molecules']} molecules, median {r['valid_frames_median']:g} frames before padding, "
          f"max |FRET - A/(D+A)| = {r['fret_ratio_max_error']:.1e}, {r['internal_zeros']} internal zeros")
molecules = sum(r['molecules'] for r in rows)
out = dict(files=rows, molecules=molecules, window_molecule_seconds=molecules * 5.0,
           valid_molecule_seconds=sum(r['valid_frames_total'] for r in rows) * 0.1)
json.dump(out, open(output('cftr_format.json'), 'w'), indent=2)
print(f"{molecules} molecules; 5 s windows: {out['window_molecule_seconds']:.0f} molecule s; "
      f"all frames before padding: {out['valid_molecule_seconds']:.0f} molecule s")
