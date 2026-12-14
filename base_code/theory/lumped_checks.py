"""Checks for lumped macrostate models.

1. Sector bound on random multicycle graphs with two macrostates: hidden-eigenvalue ratio <= c_Q <= Gamma.
2. Three macrostates: the weighted transition matrix is completely monotone exactly when M is symmetric
   and the matrix kernel is completely monotone (reversible, weakly driven and strongly driven networks).
3. Strengthened principal-angle bound rho_1 >= r_1 + (r_N - r_1) cos^2(Theta) on reversible networks.
4. Four-state model (end rates k = 0.1, central rate h = 0.1): dominant memory-model pole versus the
   Hummer-Szabo rate, showing that the integrated kernel does not reproduce the slow relaxation.
"""
import json
import numpy as np
import networkx as nx
from core.lumping import LumpedGME, random_reversible
from core.paths import output

rng = np.random.default_rng(777)
out = {}

ratio_violations = cq_violations = 0
ratios = []
for trial in range(600):
    n = int(rng.integers(4, 7))
    graph = nx.gnp_random_graph(n, 0.7, seed=int(rng.integers(1e9)))
    for i in range(n - 1):
        graph.add_edge(i, i + 1)
    R = np.zeros((n, n))
    for i, j in graph.edges():
        R[i, j] = np.exp(rng.normal(0, 1.5))
        R[j, i] = np.exp(rng.normal(0, 1.5))
    L = R - np.diag(R.sum(0))
    gamma = 0.0
    for cyc in nx.simple_cycles(graph):
        if len(cyc) < 3:
            continue
        A = sum(np.log(R[cyc[(a + 1) % len(cyc)], cyc[a]] / R[cyc[a], cyc[(a + 1) % len(cyc)]]) for a in range(len(cyc)))
        gamma = max(gamma, np.tanh(abs(A) / (2 * len(cyc))) / np.tan(np.pi / len(cyc)))
    perm = rng.permutation(n)
    c = int(rng.integers(1, n - 1))
    g = LumpedGME(L, [list(perm[:c]), list(perm[c:])])
    G = g.G
    H = -(G + G.T) / 2
    J = (G - G.T) / 2
    e, V = np.linalg.eigh(H)
    Hm = V @ np.diag(e ** -0.5) @ V.T
    cq = np.linalg.norm(Hm @ J @ Hm, 2)
    rho = -np.linalg.eigvals(G)
    ratio = np.max(np.abs(rho.imag) / rho.real)
    ratio_violations += ratio > cq + 1e-10
    cq_violations += cq > gamma + 1e-10
    if gamma > 0:
        ratios.append(cq / gamma)
out['sector_multicycle'] = dict(graphs=600, ratio_above_cQ=int(ratio_violations), cQ_above_Gamma=int(cq_violations),
                                max_cQ_over_Gamma=float(max(ratios)), median_cQ_over_Gamma=float(np.median(ratios)))


def matrix_cm(weights_and_rates):
    for rate, W in weights_and_rates:
        if np.abs(W).max() < 1e-10:
            continue
        if abs(rate.imag) > 1e-9:
            return False
        Wr = np.real(W)
        if np.abs(Wr - Wr.T).max() > 1e-8 or np.linalg.eigvalsh((Wr + Wr.T) / 2).min() < -1e-9:
            return False
    return True


def transition_cm(g):
    w, Vv = np.linalg.eig(g.S)
    Vi = np.linalg.inv(Vv)
    return matrix_cm([(w[k], np.outer(g.U.T @ Vv[:, k], Vi[k, :] @ g.U)) for k in range(len(w))])


def kernel_cm(g):
    w, Q = np.linalg.eig(g.G)
    Qi = np.linalg.inv(Q)
    return matrix_cm([(w[k], np.outer(g.C @ Q[:, k], Qi[k, :] @ g.B)) for k in range(len(w))])


table = dict(networks=4000, agree=0, disagree=0, transition_cm=0)
for trial in range(4000):
    n = int(rng.integers(5, 9))
    if rng.random() < 0.5:
        L = random_reversible(n, rng)
        if rng.random() < 0.5:
            # break detailed balance on one edge
            R = L - np.diag(np.diag(L))
            i, j = rng.choice(n, 2, replace=False)
            R[i, j] += rng.uniform(0.01, 1)
            L = R - np.diag(R.sum(0))
    else:
        R = np.exp(rng.normal(0, 1.5, (n, n))) * (rng.random((n, n)) < 0.6)
        np.fill_diagonal(R, 0)
        for i in range(n - 1):
            R[i, i + 1] = R[i, i + 1] or 1.0
            R[i + 1, i] = R[i + 1, i] or 1.0
        L = R - np.diag(R.sum(0))
    perm = rng.permutation(n)
    a, b = sorted(rng.choice(np.arange(1, n), 2, replace=False))
    g = LumpedGME(L, [list(perm[:a]), list(perm[a:b]), list(perm[b:])])
    lhs = transition_cm(g)
    rhs = np.abs(g.Mt - g.Mt.T).max() < 1e-9 and kernel_cm(g)
    table['transition_cm'] += lhs
    table['agree' if lhs == rhs else 'disagree'] += 1
out['three_macrostates'] = table

violations = 0
tightness = []
for trial in range(400):
    n = int(rng.integers(5, 12))
    N = int(rng.integers(2, min(5, n - 1) + 1))
    L = random_reversible(n, rng)
    perm = rng.permutation(n)
    cuts = np.sort(rng.choice(np.arange(1, n), N - 1, replace=False))
    g = LumpedGME(L, [list(x) for x in np.split(perm, cuts)])
    w, V = np.linalg.eigh(g.S)
    order = np.argsort(-w)
    r = -w[order]
    Qs, _ = np.linalg.qr(V[:, order[:N]])
    cos2 = np.min(np.linalg.svd(g.U.T @ Qs, compute_uv=False)) ** 2
    rho1 = np.min(np.linalg.eigvalsh(-g.G))
    bound = r[1] + (r[N] - r[1]) * cos2
    violations += rho1 < bound - 1e-9
    tightness.append(rho1 / bound)
out['strengthened_angle_bound'] = dict(networks=400, violations=int(violations), min_ratio=float(min(tightness)))
out['four_state_k01_h01'] = dict(dominant_pole=float(-0.2 + np.sqrt(0.02)), hummer_szabo_rate=float(-0.1 + 0.01 / 0.3))
json.dump(out, open(output('lumped_checks.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
