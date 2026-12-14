"""Finite-sample Hausdorff (equilibrium-compatibility) test for the CFTR recordings.

Within each experiment, consecutive molecules are paired, and the paired products
(Y1_0 - Y2_0)(Y1_j - Y2_j) / 2, j = 1..5, estimate the lag covariances without the mean
(first 5 s, FRET clipped to [0, 1]). Hoeffding's inequality gives a simultaneous radius r for the
five entries at level 0.05/8 per experiment. The 3x3 Hankel matrix has operator error at most 3r
and the 2x2 differenced matrix at most 4r. The test assumes stationary, independent molecules.
"""
import json
import math
import numpy as np
from cftr.data import read
from core.paths import output

rows = []
for k in range(1, 9):
    X = np.clip(read(k, max_rows=50)[:, 1::4].T, 0, 1)
    M = len(X) // 2
    A = X[:2 * M:2]
    B = X[1:2 * M:2]
    y = (.5 * (A[:, 0] - B[:, 0])[:, None] * (A[:, 1:6] - B[:, 1:6])).mean(0)
    r = math.sqrt(math.log(2 * 5 / (.05 / 8)) / (2 * M))
    H = np.array([[y[i + j] for j in range(3)] for i in range(3)])
    dy = y[1:-1] - y[2:]
    K = np.array([[dy[i + j] for j in range(2)] for i in range(2)])
    mins = [float(np.linalg.eigvalsh(H)[0]), float(np.linalg.eigvalsh(K)[0])]
    bounds = [3 * r, 4 * r]
    reject = any(x < -b for x, b in zip(mins, bounds))
    rows.append(dict(experiment=k, molecules=len(X), pairs=M, radius=r, minimum_eigenvalues=mins,
                     error_bounds=bounds, reject=reject))
    print(f'experiment {k}: {M} pairs, entry radius {r:.3f}, minimum eigenvalues {mins[0]:.2e} / {mins[1]:.2e}, '
          f'error bounds {bounds[0]:.3f} / {bounds[1]:.3f}, reject: {reject}')
json.dump(dict(level=.05, experiments=rows, any_rejection=any(x['reject'] for x in rows)),
          open(output('cftr_paired_test.json'), 'w'), indent=2)
