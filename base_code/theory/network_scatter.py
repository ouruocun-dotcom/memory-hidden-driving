"""Oscillation-to-decay ratio and grid variation excess on random multicycle networks (Fig. 2)."""
import json
import numpy as np
import networkx as nx
from core.mori import MoriScalar, phase
from core.paths import output

rng = np.random.default_rng(31415)
points = []
for trial in range(800):
    n = int(rng.integers(3, 7))
    G = nx.gnp_random_graph(n, 0.6, seed=int(rng.integers(1e9)))
    for i in range(n):
        G.add_edge(i, (i + 1) % n)
    R = np.zeros((n, n))
    for i, j in G.edges():
        R[i, j] = np.exp(rng.normal(0, 1.5))
        R[j, i] = np.exp(rng.normal(0, 1.5))
    L = R - np.diag(R.sum(0))
    f = rng.normal(size=n) if rng.random() < .5 else (rng.random(n) < .5).astype(float)
    if np.ptp(f) == 0:
        continue
    Gamma = 0.0
    Astar = 0.0
    for cyc in nx.simple_cycles(G):
        if len(cyc) < 3:
            continue
        A = abs(sum(np.log(R[cyc[(a + 1) % len(cyc)], cyc[a]] / R[cyc[a], cyc[(a + 1) % len(cyc)]])
                    for a in range(len(cyc))))
        Gamma = max(Gamma, np.tanh(A / (2 * len(cyc))) / np.tan(np.pi / len(cyc)))
        Astar = max(Astar, A)
    M = MoriScalar(L, f)
    ratio = phase(M.chat_zeros())
    w = np.linalg.eigvals(M.S)
    lmin = np.min(np.abs(w.real[np.abs(w) > 1e-10]))
    lmax = np.max(np.abs(w))
    ts = np.concatenate([[0], np.logspace(np.log10(1e-3 / lmax), np.log10(40 / lmin), 2500)])
    lam, a = M.corr_modes()
    c = np.real(np.exp(-np.outer(ts, lam)) @ a)
    nu = float(np.sum(np.abs(np.diff(c))) + abs(c[-1]) - 1)
    points.append(dict(Gamma=float(Gamma), Astar=float(Astar), phase=ratio, nu=nu))
json.dump(points, open(output('network_scatter.json'), 'w'), indent=1)
print(len(points), 'networks; largest ratio phi/Gamma =',
      round(max(p['phase'] / p['Gamma'] for p in points if p['Gamma'] > 0), 4))
