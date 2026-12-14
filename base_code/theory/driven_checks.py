"""Numerical checks of the driven-network results in the Supplementary Material.

1. Search for a four-state integer generator with a real spectrum and complex memory poles,
   with the characteristic polynomials in exact rational arithmetic.
2. Random complete networks: sector bound, Schur-complement form of chat, and the
   total-variation bound evaluated on a fine grid.
3. A six-state network with k(0) = 0 but complex memory poles.
4. Divergence of the modal negative mass near an exceptional point at fixed affinity.
5. Level of the paired-trajectory Hankel witness for a reversible two-state chain.
6. Exposure binning of a single decaying mode.
"""
import json
import math
from fractions import Fraction
import numpy as np
from core.paths import output

rng = np.random.default_rng(20261015)


def stationary(L):
    A = L.copy()
    A[-1] = 1
    b = np.zeros(len(L))
    b[-1] = 1
    return np.linalg.solve(A, b)


def blocks(L, f):
    p = stationary(L)
    z = np.sqrt(p)
    u = z * (f - p @ f)
    u /= np.linalg.norm(u)
    S = L * z[None, :] / z[:, None]
    V = np.linalg.svd(np.stack([z, u]), full_matrices=True)[2][2:].T
    return p, S, u, V, V.T @ S @ V


def cycles(L):
    """(length, |affinity|) of every simple cycle of length >= 3."""
    n = len(L)
    found = []

    def walk(path, start):
        i = path[-1]
        if len(path) >= 3 and L[start, i] > 0:
            A = sum(math.log(L[path[(k + 1) % len(path)], v] / L[v, path[(k + 1) % len(path)]])
                    for k, v in enumerate(path))
            found.append((len(path), abs(A)))
        for j in range(start + 1, n):
            if j not in path and L[j, i] > 0:
                walk(path + [j], start)

    for start in range(n):
        walk([start], start)
    return found


def random_generator(n):
    L = np.exp(rng.uniform(-2, 2, (n, n)))
    np.fill_diagonal(L, 0)
    L -= np.diag(L.sum(0))
    return L


def exact_solve(A, b):
    a = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(A, b)]
    n = len(b)
    for i in range(n):
        k = next(k for k in range(i, n) if a[k][i])
        a[i], a[k] = a[k], a[i]
        q = a[i][i]
        a[i] = [x / q for x in a[i]]
        for k in range(n):
            if k != i:
                q = a[k][i]
                a[k] = [x - q * y for x, y in zip(a[k], a[i])]
    return [row[-1] for row in a]


def rational_example(L, f):
    n = len(L)
    A = L.astype(int).tolist()
    A[-1] = [1] * n
    p = exact_solve(A, [0] * (n - 1) + [1])
    mean = sum(p[i] * Fraction(f[i]) for i in range(n))
    g = [Fraction(x) - mean for x in f]
    v = [p[i] * g[i] for i in range(n)]
    var = sum(g[i] * v[i] for i in range(n))
    mu = [Fraction(1)]
    for _ in range(2):
        v = [sum(Fraction(int(L[i, j])) * v[j] for j in range(n)) for i in range(n)]
        mu.append(sum(g[i] * v[i] for i in range(n)) / var)
    d = np.rint(np.poly(L)[1:4]).astype(int)
    b = Fraction(int(d[0])) + mu[1]
    c = Fraction(int(d[1])) + int(d[0]) * mu[1] + mu[2]
    a, bD, cD = map(int, d)
    disc = a * a * bD * bD - 4 * bD ** 3 - 4 * a ** 3 * cD - 27 * cD * cD + 18 * a * bD * cD
    return dict(L=L.astype(int).tolist(), f=f.tolist(), pi=[str(x) for x in p], denominator=[1, *map(int, d)],
                numerator=['1', str(b), str(c)], cubic_discriminant=str(disc), quadratic_discriminant=str(b * b - 4 * c))


# 1. Minimal four-state example.
example = None
for trial in range(100000):
    L = rng.integers(1, 21, (4, 4)).astype(float)
    np.fill_diagonal(L, 0)
    L -= np.diag(L.sum(0))
    if np.max(abs(np.linalg.eigvals(L).imag)) > 1e-8:
        continue
    for f in [np.array([1, 0, 0, 0]), rng.integers(-3, 4, 4)]:
        if np.ptp(f) == 0:
            continue
        p, S, u, V, G = blocks(L, f)
        w = np.linalg.eigvals(G)
        if max(abs(w.imag)) > .1:
            example = rational_example(L, f)
            example.update(micro_eigenvalues=np.linalg.eigvals(L).real.tolist(),
                           memory_poles=[[float(z.real), float(z.imag)] for z in w])
            break
    if example:
        break
assert example is not None

# 2. Random networks.
max_sector = max_phase = max_tv = -1
max_schur = 0.
tv_cases = 0
real_complex = 0
for trial in range(600):
    n = 3 + trial % 5
    L = random_generator(n)
    f = rng.normal(size=n)
    p, S, u, V, G = blocks(L, f)
    H = -(S + S.T) / 2
    J = (S - S.T) / 2
    hq = V.T @ H @ V
    jq = V.T @ J @ V
    ev, E = np.linalg.eigh(hq)
    ih = (E / np.sqrt(ev)) @ E.T
    cq = np.linalg.norm(ih @ jq @ ih, 2)
    cs = cycles(L)
    Gamma = max(1 / np.tan(np.pi / k) * np.tanh(A / (2 * k)) for k, A in cs)
    Astar = max(A for k, A in cs)
    ratio = max(abs(w.imag) / (-w.real) for w in np.linalg.eigvals(G))
    max_sector = max(max_sector, cq - Gamma)
    max_phase = max(max_phase, ratio - cq)
    assert Gamma <= Astar / (2 * np.pi) + 1e-10
    if np.max(abs(np.linalg.eigvals(L).imag)) < 1e-8 and np.max(abs(np.linalg.eigvals(G).imag)) > 1e-7:
        real_complex += 1
    for s in [complex(.7, .3), complex(3, 2)]:
        chat = u @ np.linalg.solve(s * np.eye(n) - S, u)
        m = u @ S @ u
        k = u @ S @ V @ np.linalg.solve(s * np.eye(n - 2) - G, V.T @ S @ u)
        max_schur = max(max_schur, abs(chat - 1 / (s - m - k)))
    if trial < 120:
        # Grid variation is a lower bound on the full variation.
        w, E = np.linalg.eig(S)
        Ei = np.linalg.inv(E)
        amp = (u @ E) * (Ei @ u)
        gap = min(-x.real for x in w if x.real < -1e-8)
        ts = np.linspace(0, 30 / gap, 6001)
        c = np.real(amp @ np.exp(w[:, None] * ts))
        tv = np.abs(np.diff(c)).sum() + abs(c[-1])
        max_tv = max(max_tv, tv - math.sqrt(1 + Gamma ** 2))
        tv_cases += 1
assert max_sector < 1e-8 and max_phase < 1e-8 and max_schur < 1e-8 and max_tv < 1e-6

# 3. Driven three-ring coupled to a two-state spin: k(0) = 0 but complex memory poles.
A = 3.
p = math.exp(A / 6)
q = 1 / p
alpha = 1.5 * (p + q)
beta = math.sqrt(3) * (p - q) / 2
gamma = alpha - math.sqrt(2) * beta
Lc = np.zeros((3, 3))
for i in range(3):
    Lc[(i + 1) % 3, i] = p
    Lc[(i - 1) % 3, i] = q
Lc -= np.diag(Lc.sum(0))
Ls = np.array([[-gamma / 2, gamma / 2], [gamma / 2, -gamma / 2]])
L6 = np.kron(Lc, np.eye(2)) + np.kron(np.eye(3), Ls)
f6 = np.repeat(np.sqrt(2) * np.cos(2 * np.pi * np.arange(3) / 3), 2) / np.sqrt(2) + np.tile([1., -1.], 3) / np.sqrt(2)
_, S, u, V, G = blocks(L6, f6)
m = u @ S @ u
k0 = u @ S @ S @ u - m * m
assert abs(k0) < 1e-12
zeros = np.roots(np.array([1., -beta / np.sqrt(2), beta * beta / 2])) - alpha
assert max(abs(zeros.imag)) > .1

# 4. Exceptional point at fixed affinity A = 1/2.
ep = []
Aep = .5
p = math.exp(Aep / 6)
q = 1 / p
v0 = p + q
tep = 2 * ((v0 * v0 - 2) - math.sqrt((v0 * v0 - 1) * (v0 * v0 - 4))) / (v0 * v0)
for eps in [1e-3, 1e-5, 1e-7, 1e-9]:
    t = tep - eps
    L = np.zeros((3, 3))
    for i, a in enumerate([t, 1, 1]):
        j = (i + 1) % 3
        L[j, i] = a * p
        L[i, j] = a * q
    L -= np.diag(L.sum(0))
    pp, S, uu, V, G = blocks(L, np.array([1., 0., 0.]))
    bb = v0 * (t + 2)
    disc = v0 * v0 * t * t + (8 - 4 * v0 * v0) * t + 4
    mm = uu @ S @ uu
    a_slow = .5 + (mm + bb / 2) / math.sqrt(disc)
    a_fast = 1 - a_slow
    ep.append(dict(distance=eps, negative_mass=max(0, -a_slow) + max(0, -a_fast), affinity=cycles(L)[0][1]))
assert ep[-1]['negative_mass'] > 100 * ep[0]['negative_mass']

# 5. Paired-trajectory Hankel witness under a reversible two-state null.
M = 3000
reps = 200
alpha_test = .05
nlags = 5
dt = .4
decay = math.exp(-dt)
radius = math.sqrt(math.log(2 * nlags / alpha_test) / (2 * M))
rejections = 0
for _ in range(reps):
    s = rng.integers(0, 2, (2, M))
    initial = s.copy()
    Z = []
    for j in range(nlags):
        flip = rng.random((2, M)) < (1 - decay) / 2
        s = s ^ flip
        Z.append(.5 * (initial[0] - initial[1]) * (s[0] - s[1]))
    yh = np.array(Z).mean(1)
    H = np.array([[yh[i + j] for j in range(3)] for i in range(3)])
    if np.linalg.eigvalsh(H)[0] < -3 * radius:
        rejections += 1

# 6. Exposure binning: positive lags of a binned single mode remain a single exponential.
lam = -2.
width = .3
factor = 2 * (math.cosh(lam * width) - 1) / (lam * width) ** 2
lag0 = 2 * (math.exp(lam * width) - 1 - lam * width) / (lam * width) ** 2
a = (np.arange(600) + .5) * width / 600
quad = np.exp(lam * (width + a[:, None] - a[None, :])).mean()
assert abs(quad - factor * math.exp(lam * width)) < 1e-6

out = dict(random_networks=600, sector_max_excess=max_sector, phase_max_excess=max_phase,
           schur_max_error=max_schur, variation_cases=tv_cases, variation_bound_max_excess=max_tv,
           real_spectrum_complex_poles=real_complex, four_state_example=example,
           zero_initial_kernel=dict(A=A, alpha=alpha, beta=beta, gamma=gamma, k0=float(k0),
                                    memory_poles=[[float(z.real), float(z.imag)] for z in zeros]),
           exceptional_point=dict(A=Aep, t_star=tep, sequence=ep),
           paired_null=dict(pairs=M, replicates=reps, alpha=alpha_test, rejections=rejections),
           binning=dict(factor=factor, lag0=lag0, quadrature_error=abs(quad - factor * math.exp(lam * width))))
json.dump(out, open(output('driven_checks.json'), 'w'), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != 'four_state_example'}, indent=2))
print('four-state example: L =', example['L'], 'f =', example['f'])
