"""Kernel-cutoff selection for HP35 with separate training, validation and test blocks.

The trajectory is split into train (50%), validation (25%) and test (25%) blocks separated by 2 us
gaps, in forward and in reversed time order. The validation loss is the Chapman-Kolmogorov error
(50 ns to 2 us) averaged over five validation sub-blocks; the shortest cutoff within one standard
error of the minimum is chosen and then scored once on the test block. Raw and 2 ns-cored states.
"""
import json
import numpy as np
from core.paths import output
from hp35.common import load_macro, transition_matrix, kernel_from_T, propagate, ck_error, core, STEP

raw = load_macro()
N = raw.max() + 1
nf = len(raw)
GAP = int(2000 / 0.2)
EVAL = np.arange(50, 2001, 50)
CUTOFFS = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80]


def loss(traj, P, segment):
    Tref = np.array([transition_matrix(traj, n * STEP, N, *segment)[0] for n in EVAL])
    return ck_error(P, Tref, EVAL)


out = {}
for layout in ['forward', 'reversed']:
    if layout == 'forward':
        a = int(0.5 * nf)
        b = a + GAP
        c = b + int(0.25 * nf) - GAP
        d = c + GAP
        train, valid, test = (0, a), (b, c), (d, nf)
    else:
        a = int(0.25 * nf) - GAP
        b = a + GAP
        c = int(0.5 * nf) - GAP
        d = int(0.5 * nf)
        test, valid, train = (0, a), (b, c), (d, nf)
    res = {}
    for name, tc in [('raw', 0), ('cored 2 ns', 10)]:
        traj = core(raw, tc)
        Ts = np.array([np.eye(N)] + [transition_matrix(traj, n * STEP, N, *train)[0] for n in range(1, max(CUTOFFS) + 2)])
        K = kernel_from_T(Ts)
        preds = {tk: propagate(Ts[1], K[:tk + 1], max(EVAL)) for tk in CUTOFFS}
        sub = np.linspace(valid[0], valid[1], 6).astype(int)
        vl = {tk: [loss(traj, preds[tk], (sub[i], sub[i + 1])) for i in range(5)] for tk in CUTOFFS}
        vmean = {tk: float(np.mean(v)) for tk, v in vl.items()}
        vse = {tk: float(np.std(v, ddof=1) / np.sqrt(5)) for tk, v in vl.items()}
        best = min(vmean, key=vmean.get)
        chosen = min(tk for tk in CUTOFFS if vmean[tk] <= vmean[best] + vse[best])
        res[name] = dict(validation_mean=vmean, validation_se=vse, validation_best=best, chosen=chosen,
                         test_loss_chosen=loss(traj, preds[chosen], test),
                         test_loss_all={tk: loss(traj, preds[tk], test) for tk in CUTOFFS})
        print(f"{layout}, {name}: validation minimum at {best} ns, one-SE choice {chosen} ns; "
              f"test loss {res[name]['test_loss_chosen']:.3f} (MSM {res[name]['test_loss_all'][0]:.3f}, "
              f"50 ns {res[name]['test_loss_all'][50]:.3f})", flush=True)
    out[layout] = res
json.dump(out, open(output('hp35_cutoff_selection.json'), 'w'), indent=1)
