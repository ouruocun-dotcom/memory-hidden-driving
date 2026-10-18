"""Two macrostates on random driven networks: is the macrostate correlation completely monotone
exactly when the memory kernel is? 20000 networks with 4-8 states."""
import json
import numpy as np
from core.lumping import LumpedGME
from core.paths import output

rng = np.random.default_rng(9)


def random_driven(n):
    W = (rng.random((n, n)) < 0.6).astype(float)
    np.fill_diagonal(W, 0)
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1
    W = np.maximum(W, W.T)
    R = W * np.exp(rng.normal(0, 1.5, (n, n)))
    np.fill_diagonal(R, 0)
    return R - np.diag(R.sum(0))


def correlation_modes(g):
    w, V = np.linalg.eig(g.L)
    Vi = np.linalg.inv(V)
    a = g.A[:, 0]
    p0 = g.pi * a
    return [(w[k], (a @ V[:, k]) * (Vi[k, :] @ p0)) for k in range(g.n) if abs(w[k]) > 1e-10]


def kernel_modes(g):
    w, V = np.linalg.eig(g.G)
    Vi = np.linalg.inv(V)
    return [(w[k], (g.C @ V[:, k])[0] * (Vi[k, :] @ g.B)[0]) for k in range(len(w))]


def completely_monotone(modes, tol=1e-10):
    """Real rates and nonnegative weights for every mode that contributes."""
    contributing = [(r, c) for r, c in modes if abs(c) > tol]
    if any(abs(np.imag(r)) > 1e-8 for r, _ in contributing):
        return False
    return all(np.real(c) >= -tol for _, c in contributing)


counts = dict(both_cm=0, neither=0, correlation_cm_only=0, kernel_cm_only=0)
for _ in range(20000):
    n = rng.integers(4, 9)
    L = random_driven(n)
    perm = rng.permutation(n)
    c = rng.integers(1, n)
    g = LumpedGME(L, [list(perm[:c]), list(perm[c:])])
    c_cm = completely_monotone(correlation_modes(g))
    k_cm = completely_monotone(kernel_modes(g))
    key = 'both_cm' if c_cm and k_cm else 'neither' if not (c_cm or k_cm) else (
        'correlation_cm_only' if c_cm else 'kernel_cm_only')
    counts[key] += 1
json.dump(counts, open(output('two_state_equivalence.json'), 'w'), indent=1)
print(json.dumps(counts, indent=1))
