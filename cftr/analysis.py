"""Primary covariance analysis of the CFTR FRET recordings (Fig. 5).

Protocol, fixed before any correlation was computed:
  readout     measured FRET clipped to [0, 1] (the idealized Idl column is not used);
  padding     zeros after the last nonzero frame are removed, internal zeros kept;
  window      the first 50 frames (5 s) of every molecule, lags 1-20 frames (0.1-2 s);
  centering   one common mean per experiment, never per trace;
  weighting   the eight experiments are averaged with equal weights;
  bootstrap   2000 hierarchical resamples (experiments, then molecules), seed 2026101503.
Secondary readouts: unclipped FRET and the binary readout FRET > 0.37. Sensitivity windows: 10 and 20 s.
"""
import json
import numpy as np
from cftr.data import experiment, DT
from core.paths import output

SEED = 2026101503
NBOOT = 2000
LAGS = np.arange(1, 21)


def sufficient(X):
    """Per-molecule means needed for the common-mean covariance at lags 0 and LAGS."""
    W = X.shape[1]
    prod = np.array([(X[:, :W - j] * X[:, j:]).mean(1) for j in LAGS]).T
    left = np.array([X[:, :W - j].mean(1) for j in LAGS]).T
    right = np.array([X[:, j:].mean(1) for j in LAGS]).T
    return np.column_stack([X.mean(1), (X * X).mean(1), prod, left, right])


def covariance(s):
    a = s.mean(0)
    m = a[0]
    v = a[1] - m * m
    g = a[2:22] - m * (a[22:42] + a[42:62]) + m * m
    return np.r_[v, g], m


rng = np.random.default_rng(SEED)
sums = {}
files = []
example = None
for k in range(1, 9):
    d = experiment(k)
    fret, last = d['fret'], d['last']
    files.append(dict(experiment=k, molecules=len(fret), frames=len(d['time']), dt=float(np.median(np.diff(d['time']))),
                      molecules_with_50_frames=int(np.sum(last >= 50)), valid_frames=int(last.sum())))
    for W in [50, 100, 200]:
        raw = fret[last >= W, :W]
        for name, X in [('clipped', np.clip(raw, 0, 1)), ('unclipped', raw), ('binary', (raw > .37).astype(float))]:
            sums.setdefault((W, name), []).append(sufficient(X))
    if example is None:
        example = dict(fret=fret[0, :200].tolist(), valid_frames=int(last[0]))

results = {}
for (W, name), sets in sums.items():
    per_experiment = [covariance(s) for s in sets]
    gs = np.array([x[0] for x in per_experiment])
    g = gs.mean(0)
    c = g / g[0]
    rec = dict(window_frames=W, molecules=[len(s) for s in sets], covariance=g.tolist(), correlation=c.tolist(),
               min_positive_lag_correlation=float(c[1:].min()),
               undershoot_excess=float(2 * max(0, -c[1:].min())),
               grid_variation_excess=float(np.sum(np.abs(np.diff(c))) + abs(c[-1]) - 1),
               experiment_min_correlations=[float((x / x[0])[1:].min()) for x in gs])
    if W == 50 and name == 'clipped':
        boots = []
        for _ in range(NBOOT):
            chosen = rng.integers(0, 8, 8)
            gb = []
            for i in chosen:
                s = sets[i]
                gb.append(covariance(s[rng.integers(0, len(s), len(s))])[0])
            gb = np.mean(gb, axis=0)
            boots.append(gb / gb[0])
        boots = np.asarray(boots)
        radius = float(np.quantile(np.max(abs(boots[:, 1:] - c[None, 1:]), axis=1), .95))
        nu_low = 2 * max(0, -float((c[1:] + radius).min()))
        y = g[1:6]
        H = np.array([[y[i + j] for j in range(3)] for i in range(3)])
        rec.update(simultaneous_radius=radius, undershoot_excess_lower=nu_low,
                   hankel_min_eigenvalue=float(np.linalg.eigvalsh(H)[0]))
    results[f'{name}_{W}'] = rec

summary = dict(files=files, total_molecules=sum(x['molecules'] for x in files), results=results, example=example)
json.dump(summary, open(output('cftr_analysis.json'), 'w'), indent=2)
p = results['clipped_50']
print(f"{summary['total_molecules']} molecules; c(0.1 s) = {p['correlation'][1]:.6f}, c(2 s) = {p['correlation'][20]:.6f}")
print(f"simultaneous bootstrap half-width {p['simultaneous_radius']:.6f}; grid variation excess "
      f"{p['grid_variation_excess']:.3g}; undershoot lower bound {p['undershoot_excess_lower']:.3g}")
print(f"3x3 Hankel minimum eigenvalue {p['hankel_min_eigenvalue']:.3e}")
for key in ['unclipped_50', 'binary_50', 'clipped_100', 'clipped_200']:
    r = results[key]
    print(f"{key:13s}: {sum(r['molecules'])} molecules, minimum positive-lag correlation {r['min_positive_lag_correlation']:.6f}")
