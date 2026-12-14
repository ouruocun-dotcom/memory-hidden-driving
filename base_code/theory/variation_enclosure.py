"""Two-sided numerical bounds on the full total variation of a modal correlation function.

On each interval the variation is bracketed using the derivative at the midpoint and a bound on
c''; ambiguous intervals are bisected. The variation beyond time T is bounded by
sum |a lam| exp(-Re(lam) T) / Re(lam). Arithmetic is ordinary double precision.
Run after kinesin/scan.py, whose output selects the kinesin readouts.
"""
import heapq
import json
import math
import numpy as np
import networkx as nx
from core.mori import MoriScalar
from core.kinesin import generator
from core.paths import output
from theory.three_state_ring import benchmark


def enclose(lam, amp, tol=1e-9):
    lam = np.asarray(lam, complex)
    amp = np.asarray(amp, complex)
    rho = lam.real
    if np.any(rho <= 0):
        raise ValueError('decay rates must have positive real parts')

    def val(t):
        return float(np.real(np.sum(amp * np.exp(-lam * t))))

    def tail(t):
        return float(np.sum(abs(amp) * abs(lam) / rho * np.exp(-rho * t)))

    T = 1 / min(rho)
    while tail(T) > tol / 8:
        T *= 1.5
    nodes = np.r_[0, np.geomspace(min(1e-4 / max(abs(lam)), T / 100), T, 180)]

    def bracket(a, b):
        h = b - a
        m = (a + b) / 2
        d = abs(np.real(np.sum(-lam * amp * np.exp(-lam * m))))
        M = float(np.sum(abs(amp * lam ** 2) * np.exp(-rho * a)))
        lo = abs(val(b) - val(a))
        # If |c'(m)| > M h / 2, c' keeps its sign on [a, b] and the variation equals |c(b) - c(a)|.
        up = lo if d > h * M / 2 else max(lo, h * d + M * h * h / 4)
        return lo, up

    heap = []
    serial = 0
    gap = 0.
    for a, b in zip(nodes[:-1], nodes[1:]):
        lo, up = bracket(a, b)
        heapq.heappush(heap, (-(up - lo), serial, a, b, lo, up))
        serial += 1
        gap += up - lo
    iterations = 0
    while gap + tail(T) > tol:
        _, _, a, b, lo, up = heapq.heappop(heap)
        gap -= up - lo
        m = (a + b) / 2
        for x, y in [(a, m), (m, b)]:
            low, high = bracket(x, y)
            heapq.heappush(heap, (-(high - low), serial, x, y, low, high))
            serial += 1
            gap += high - low
        iterations += 1
        if iterations > 100000:
            raise RuntimeError('refinement did not converge')
    low = math.fsum(x[4] for x in heap) + abs(val(T))
    high = math.fsum(x[5] for x in heap) + tail(T)
    return dict(nu_lower=max(0., low - 1), nu_upper=max(0., high - 1), tail_bound=tail(T),
                discretization_gap=math.fsum(x[5] - x[4] for x in heap), T=T, intervals=len(heap))


def main():
    rows = []
    for A in [.5, 1, 3, 6, 12]:
        b = benchmark(A)
        R = enclose([b['alpha'] + 1j * b['beta'], b['alpha'] - 1j * b['beta']], [.5, .5])
        R.update(case='three_state', A=A, analytic_nu=b['variation_excess'], envelope=math.hypot(1, b['q']) - 1)
        assert R['nu_lower'] - 2e-14 <= b['variation_excess'] <= R['nu_upper'] + 2e-14
        rows.append(R)
    scan = json.load(open(output('kinesin_scan.json')))['main']
    for idx in [0, 5, 10, 11, 13, 14, 16, 18, 20]:
        row = scan[idx]
        obs = row['nu_obs']
        L, _ = generator(row['ATP_uM'])
        f = np.zeros(6)
        f[np.array(obs) - 1] = 1
        lam, a = MoriScalar(L, f).corr_modes()
        R = enclose(lam, a)
        gamma = np.sqrt(3) * np.tanh(row['dmu'] / 6)
        R.update(case='kinesin', ATP=row['ATP_uM'], obs=obs, grid_nu=row['nu'], envelope=math.hypot(1, gamma) - 1)
        rows.append(R)
    # Random complete networks, keeping the first eight whose grid excess exceeds 1e-3.
    rng = np.random.default_rng(2026101802)
    accepted = 0
    proposed = 0
    while accepted < 8:
        idx = proposed
        proposed += 1
        n = int(rng.integers(3, 7))
        R0 = np.exp(rng.normal(0, 1.5, (n, n)))
        np.fill_diagonal(R0, 0)
        L = R0 - np.diag(R0.sum(0))
        f = rng.normal(size=n)
        lam, a = MoriScalar(L, f).corr_modes()
        times = np.r_[0., np.geomspace(1e-4 / max(abs(lam)), 40 / min(lam.real), 2500)]
        c = np.real(np.exp(-np.outer(times, lam)) @ a)
        grid_nu = float(np.sum(abs(np.diff(c))) + abs(c[-1]) - 1)
        if grid_nu <= 1e-3:
            continue
        R = enclose(lam, a)
        accepted += 1
        gamma = 0.
        for cyc in nx.simple_cycles(nx.DiGraph(R0.T)):
            if len(cyc) < 3:
                continue
            A = abs(sum(np.log(R0[cyc[(j + 1) % len(cyc)], i] / R0[i, cyc[(j + 1) % len(cyc)]]) for j, i in enumerate(cyc)))
            gamma = max(gamma, np.tanh(A / (2 * len(cyc))) / np.tan(np.pi / len(cyc)))
        R.update(case='random', index=idx, grid_nu=grid_nu, L=L.tolist(), f=f.tolist(), envelope=math.hypot(1, gamma) - 1)
        rows.append(R)
    print(f'{"case":12s} {"nu lower":>12s} {"nu upper":>12s} {"envelope":>10s}')
    for r in rows:
        assert r['nu_upper'] <= r['envelope'] + 1e-8
        label = r['case'] + ' ' + str(r.get('A', r.get('ATP', r.get('index'))))[:7]
        print(f"{label:20s} {r['nu_lower']:.6e} {r['nu_upper']:.6e} {r['envelope']:.4f}")
    print(f'{accepted} random networks accepted out of {proposed} proposed')
    json.dump(rows, open(output('variation_enclosure.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
