"""Dynamical coring and the memory kernel of the HP35 macrostate model.

For coring times of 0, 1, 2 and 5 ns we count macrostate transitions and compute the norms of the
first and fifth kernel elements (1 ns steps) and held-out Chapman-Kolmogorov errors of the
generalized master equation as a function of the kernel cutoff, for four train/test splits.
"""
import json
import time
import numpy as np
from core.paths import output
from hp35.common import load_macro, transition_matrix, kernel_from_T, propagate, ck_error, core, STEP, NPROP, EVAL

raw = load_macro()
N = raw.max() + 1
CUTOFFS = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80]


def heldout(traj, train, test):
    Tref = np.array([transition_matrix(traj, n * STEP, N, *test)[0] for n in EVAL])
    Ts = np.array([np.eye(N)] + [transition_matrix(traj, n * STEP, N, *train)[0] for n in range(1, max(CUTOFFS) + 3)])
    K = kernel_from_T(Ts)
    errors = {tk: ck_error(propagate(Ts[1], K[:tk + 1], NPROP), Tref) for tk in CUTOFFS}
    return errors, float(np.linalg.norm(K[1], 2)), float(np.linalg.norm(K[5], 2))


nf = len(raw)
splits = {'first half -> second half': ((0, nf // 2), (nf // 2, None)),
          'second half -> first half': ((nf // 2, None), (0, nf // 2)),
          'first 20% -> rest': ((0, nf // 5), (nf // 5, None)),
          'first 10% -> rest': ((0, nf // 10), (nf // 10, None))}
out = {}
t0 = time.time()
for tc_ns in [0, 1, 2, 5]:
    traj = core(raw, int(round(tc_ns / 0.2)))
    transitions = int(np.sum(np.diff(traj) != 0))
    out[tc_ns] = dict(transitions=transitions)
    for name, (train, test) in splits.items():
        errors, k1, k5 = heldout(traj, train, test)
        out[tc_ns][name] = dict(ck_error=errors, K1_norm=k1, K5_norm=k5)
        best = min(errors, key=errors.get)
        print(f'coring {tc_ns} ns, {name}: {transitions} transitions, |K1| = {k1:.4f}, |K5| = {k5:.5f}, '
              f'CK error MSM {errors[0]:.3f}, best cutoff {best} ns ({errors[best]:.3f})  [{time.time() - t0:.0f} s]',
              flush=True)
    json.dump(out, open(output('hp35_coring.json'), 'w'), indent=1)
