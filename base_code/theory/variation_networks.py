"""Total-variation bound TV(c) <= sqrt(1 + Gamma^2) on 300 random multicycle networks with Gaussian
observables. c(t) is evaluated by matrix exponentials on 4000 log-spaced times plus the endpoint
distance to zero, which is a lower bound on the full variation."""
import json
import numpy as np
import networkx as nx
import scipy.linalg as sl
from core.mori import MoriScalar
from core.paths import output

rng = np.random.default_rng(99)


def grid_variation(M):
    S, u = M.S, M.u
    w = np.linalg.eigvals(S)
    lmin = np.min(np.abs(w.real[np.abs(w) > 1e-10]))
    lmax = np.max(np.abs(w))
    ts = np.concatenate([[0], np.logspace(np.log10(1e-3 / lmax), np.log10(40 / lmin), 4000)])
    c = np.array([u @ sl.expm(S * t) @ u for t in ts])
    return float(np.sum(np.abs(np.diff(c))) + abs(c[-1]))


violations = 0
ratios = []
for k in range(300):
    n = int(rng.integers(3, 7))
    G = nx.gnp_random_graph(n, 0.6, seed=int(rng.integers(1e9)))
    for i in range(n):
        G.add_edge(i, (i + 1) % n)
    R = np.zeros((n, n))
    for i, j in G.edges():
        R[i, j] = np.exp(rng.normal(0, 1.5))
        R[j, i] = np.exp(rng.normal(0, 1.5))
    L = R - np.diag(R.sum(0))
    f = rng.normal(size=n)
    gamma = 0
    for cyc in nx.simple_cycles(G):
        if len(cyc) < 3:
            continue
        A = abs(sum(np.log(R[cyc[(a + 1) % len(cyc)], cyc[a]] / R[cyc[a], cyc[(a + 1) % len(cyc)]]) for a in range(len(cyc))))
        gamma = max(gamma, np.tanh(A / (2 * len(cyc))) / np.tan(np.pi / len(cyc)))
    tv = grid_variation(MoriScalar(L, f))
    bound = np.sqrt(1 + gamma ** 2)
    violations += tv > bound + 1e-6
    ratios.append((tv - 1) / (bound - 1) if bound > 1 else 0)
out = dict(networks=300, violations=int(violations), largest_excess_over_envelope=float(max(ratios)))
json.dump(out, open(output('variation_networks.json'), 'w'), indent=1)
print(f"{out['violations']} violations in 300 networks; largest nu / (sqrt(1 + Gamma^2) - 1) = "
      f"{out['largest_excess_over_envelope']:.4f}")
