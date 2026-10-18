"""Shared tools for the villin headpiece (HP35) analyses.

The 300 us trajectory of Piana, Lindorff-Larsen and Shaw (PNAS 109, 17845 (2012)) is available
from D. E. Shaw Research on request. The 12-macrostate assignment of Nagel, Sartore and Stock
(JCTC 19, 3391 (2023)) is distributed with their benchmark. Set HP35_DATA to the directory that
contains MPP/hp35.mindists2.gaussian10f_microstates_pcs5_p153.mpp50_transitions.dat.renamed_by_q.pop0.005_qmin0.50.macrotraj_lumped13
(one macrostate label per 0.2 ns frame).
"""
import os
from pathlib import Path
import numpy as np

MACRO_FILE = ('MPP/hp35.mindists2.gaussian10f_microstates_pcs5_p153.mpp50_transitions.dat'
              '.renamed_by_q.pop0.005_qmin0.50.macrotraj_lumped13')
FRAME_NS = 0.2
STEP = 5                              # 1 ns in frames
NPROP = 3000                          # propagation horizon (ns)
EVAL = np.arange(50, NPROP + 1, 50)   # Chapman-Kolmogorov test lags (ns)


def load_macro():
    root = os.environ.get('HP35_DATA')
    if not root:
        raise SystemExit('Set HP35_DATA to the HP35 benchmark directory (see hp35/common.py).')
    return np.loadtxt(Path(root) / MACRO_FILE, comments='#', dtype=int) - 1


def count(traj, lag, k, start=0, stop=None):
    """Transition counts C[to, from] at the given lag (frames) within traj[start:stop]."""
    s = traj[start:stop]
    idx = s[:-lag] * k + s[lag:]
    return np.bincount(idx, minlength=k * k).reshape(k, k).T.astype(float)


def transition_matrix(traj, lag, k, start=0, stop=None):
    """Detailed-balance (symmetrized counts) transition matrix and stationary distribution."""
    C = count(traj, lag, k, start, stop)
    C = 0.5 * (C + C.T)
    cs = C.sum(0, keepdims=True)
    cs[cs == 0] = 1
    return C / cs, C.sum(0) / C.sum()


def kernel_from_T(Ts):
    """Discrete memory kernel: K_n = T_{n+1} - T_1 T_n - sum_{m=1}^{n-1} K_m T_{n-m}."""
    nmax = len(Ts) - 2
    N = Ts.shape[1]
    K = np.zeros((nmax + 1, N, N))
    for n in range(1, nmax + 1):
        acc = Ts[n + 1] - Ts[1] @ Ts[n]
        for m in range(1, n):
            acc -= K[m] @ Ts[n - m]
        K[n] = acc
    return K


def propagate(T1, K, nsteps):
    """Generalized master equation T_{n+1} = T_1 T_n + sum_{m>=1} K_m T_{n-m}."""
    N = T1.shape[0]
    nK = len(K) - 1
    Ts = np.zeros((nsteps + 1, N, N))
    Ts[0] = np.eye(N)
    Ts[1] = T1
    for n in range(1, nsteps):
        m = min(n, nK)
        conv = np.einsum('mij,mjk->ik', K[1:m + 1], Ts[n - 1::-1][:m]) if m > 0 else 0
        Ts[n + 1] = T1 @ Ts[n] + conv
    return Ts


def ck_error(P, Tref, lags=EVAL):
    """Mean over test lags of the largest error in the diagonal (self-transition) probabilities."""
    return float(np.mean([np.max(np.abs(np.diag(P[n]) - np.diag(Tref[i]))) for i, n in enumerate(lags)]))


def core(traj, tc):
    """Dynamical coring: a new state is accepted only if it persists for at least tc frames."""
    if tc <= 1:
        return traj.copy()
    out = traj.copy()
    cur = traj[0]
    n = len(traj)
    change = np.flatnonzero(np.diff(traj)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    for s, e in zip(starts, ends):
        if traj[s] != cur and (e - s) >= tc:
            cur = traj[s]
        out[s:e] = cur
    return out
