"""Checks of Theorems 1 and 2 on random multicycle networks.

(1) active kernel poles coincide with the zeros of chat(s);
(2) phi <= c_Q <= Gamma <= A*/(2 pi);
(3) cot(pi/n) tanh(A/2n) increases with n;
(4) how often networks with a real microscopic spectrum have complex memory poles.
"""
import json
import numpy as np
import networkx as nx
from core.mori import MoriScalar, phase, gamma_cycle
from core.paths import output

rng = np.random.default_rng(4242)
out = dict(networks=0, zero_pole_mismatches=0, sector_violations=0, universal_violations=0,
           real_spectrum=0, real_spectrum_complex_poles=0, largest_phi_over_universal=0.0)
for trial in range(3000):
    n = int(rng.integers(3, 8))
    graph = nx.gnp_random_graph(n, 0.6, seed=int(rng.integers(1e9)))
    for i in range(n):
        graph.add_edge(i, (i + 1) % n)
    R = np.zeros((n, n))
    for i, j in graph.edges():
        R[i, j] = np.exp(rng.normal(0, 1.5))
        R[j, i] = np.exp(rng.normal(0, 1.5))
    L = R - np.diag(R.sum(0))
    f = rng.normal(size=n) if rng.random() < 0.5 else (rng.random(n) < 0.5).astype(float)
    if np.ptp(f) == 0:
        continue
    M = MoriScalar(L, f)
    out['networks'] += 1
    rho, res = M.kernel_modes()
    active = rho[np.abs(res) > 1e-8 * np.abs(res).sum()] if np.abs(res).sum() > 0 else np.array([])
    z = M.chat_zeros()
    for r in active:
        if np.min(np.abs(z + r)) > 1e-5 * max(1, abs(r)):
            out['zero_pole_mismatches'] += 1
            break
    H = -(M.G + M.G.T) / 2
    J = (M.G - M.G.T) / 2
    e, V = np.linalg.eigh(H)
    Hm = V @ np.diag(e ** -0.5) @ V.T
    cq = np.linalg.norm(Hm @ J @ Hm, 2)
    Astar = 0.0
    Gamma = 0.0
    for cyc in nx.simple_cycles(graph):
        if len(cyc) < 3:
            continue
        A = abs(sum(np.log(R[cyc[(a + 1) % len(cyc)], cyc[a]] / R[cyc[a], cyc[(a + 1) % len(cyc)]])
                    for a in range(len(cyc))))
        Astar = max(Astar, A)
        Gamma = max(Gamma, gamma_cycle(len(cyc), A))
    ratio = phase(z)
    if ratio > cq + 1e-8:
        out['sector_violations'] += 1
    if cq > Gamma + 1e-8:
        out['sector_violations'] += 1
    if ratio > Astar / (2 * np.pi) + 1e-8:
        out['universal_violations'] += 1
    if Astar > 0:
        out['largest_phi_over_universal'] = max(out['largest_phi_over_universal'], ratio / (Astar / (2 * np.pi)))
    if np.max(np.abs(np.linalg.eigvals(L).imag)) < 1e-9:
        out['real_spectrum'] += 1
        if ratio > 1e-3:
            out['real_spectrum_complex_poles'] += 1
out['gamma_increasing_in_n'] = bool(all(gamma_cycle(n + 1, A) >= gamma_cycle(n, A) - 1e-14
                                        for n in range(3, 200) for A in np.logspace(-3, 3, 60)))
json.dump(out, open(output('network_checks.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
