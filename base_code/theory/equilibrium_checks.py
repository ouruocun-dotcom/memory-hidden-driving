"""Numerical checks of the equilibrium structure of memory kernels in the Supplementary Material.

Two independent sets of 400 reversible random networks: Schur-complement (Laplace-space GME)
identity, symmetric positive kernel weights, kernel detailed balance, interlacing of kernel and
microscopic rates, the principal-angle bound, the Hummer-Szabo identity and the kernel tail bounds.
300 driven networks: the Schur and Hummer-Szabo identities without detailed balance. Driven rings:
the sector bound on hidden eigenvalues. Also the four-state model in three time conventions, the
reversible-embedding LMIs, the sharp-interface t^(-3/2) law for free diffusion and the first-order
pole shift under kernel truncation.
"""
import json
import numpy as np
import scipy.linalg as sl
from core.lumping import project, ring, LumpedGME, random_reversible
from core.paths import output


def schur_residual(g, s):
    S, U, G, B, C, M = (g[x] for x in ['S', 'U', 'G', 'B', 'C', 'M'])
    R = U.T @ np.linalg.solve(s * np.eye(len(S)) - S, U)
    return float(np.linalg.norm((s * np.eye(len(M)) - M - C @ np.linalg.solve(s * np.eye(len(G)) - G, B)) @ R
                                - np.eye(len(M)), 2))


def random_groups(n, N, rng):
    order = rng.permutation(n)
    cuts = np.sort(rng.choice(np.arange(1, n), N - 1, replace=False))
    return [list(x) for x in np.split(order, cuts)]


def reversible_checks(rng, count=400):
    eq = dict(networks=count, max_schur_residual=0., max_interlacing_violation=0., max_angle_violation=0.,
              max_stronger_angle_violation=0., min_weight_eigenvalue=0., max_HS_residual=0.,
              max_tail_bound_violation=0.)
    hs_example = None
    for _ in range(count):
        n = int(rng.integers(5, 14))
        N = int(rng.integers(2, min(5, n - 1) + 1))
        pi = rng.uniform(.2, 2, n)
        pi /= pi.sum()
        flux = rng.uniform(.02, 1, (n, n))
        flux = (flux + flux.T) / 2
        np.fill_diagonal(flux, 0)
        L = flux / pi[None, :]
        np.fill_diagonal(L, -L.sum(0))
        g = project(L, random_groups(n, N, rng), pi)
        S, U, G, B, C, M = (g[x] for x in ['S', 'U', 'G', 'B', 'C', 'M'])
        rh, Q = np.linalg.eigh(-(G + G.T) / 2)
        r, E = np.linalg.eigh(-(S + S.T) / 2)
        r = r[1:]
        eq['max_interlacing_violation'] = max(eq['max_interlacing_violation'],
                                              float(max(np.max(r[:len(rh)] - rh), np.max(rh - r[N - 1:]))))
        cos2 = float(np.linalg.svd(U.T @ E[:, :N], compute_uv=False).min() ** 2)
        eq['max_angle_violation'] = max(eq['max_angle_violation'], float(r[N - 1] * cos2 - rh[0]))
        eq['max_stronger_angle_violation'] = max(eq['max_stronger_angle_violation'],
                                                 float(r[0] + (r[N - 1] - r[0]) * cos2 - rh[0]))
        weights = [np.outer(C @ q, C @ q) for q in Q.T]
        eq['min_weight_eigenvalue'] = min(eq['min_weight_eigenvalue'],
                                          *(float(np.linalg.eigvalsh(w).min()) for w in weights))
        for s in [.05, .7, 3.]:
            eq['max_schur_residual'] = max(eq['max_schur_residual'], schur_residual(g, s))
        F = M - C @ np.linalg.solve(G, B)
        z = np.sqrt(g['Pi'])
        Z = np.outer(np.sqrt(pi), np.sqrt(pi))
        R = U.T @ (np.linalg.inv(Z - S) - Z) @ U
        HS = np.outer(z, z) - np.linalg.inv(np.outer(z, z) + R)
        eq['max_HS_residual'] = max(eq['max_HS_residual'], float(np.linalg.norm(F - HS, 2)))
        if hs_example is None:
            rate = np.sqrt(g['Pi'])[:, None] * HS / np.sqrt(g['Pi'])[None, :]
            off = rate.copy()
            np.fill_diagonal(off, 0)
            if off.min() < -1e-5:
                hs_example = dict(L=L.tolist(), pi=pi.tolist(), HS_macro_rates=rate.tolist(),
                                  minimum_offdiagonal=float(off.min()))
        norm0 = np.linalg.norm(C @ B, 2)
        for t in [.01, .1, 1.]:
            K = sum(w * np.exp(-rr * t) for rr, w in zip(rh, weights))
            tail = sum(w * np.exp(-rr * t) / rr for rr, w in zip(rh, weights))
            eq['max_tail_bound_violation'] = max(eq['max_tail_bound_violation'],
                                                 float(np.linalg.norm(K, 2) - norm0 * np.exp(-rh[0] * t)),
                                                 float(np.linalg.norm(tail, 2) - norm0 / rh[0] * np.exp(-rh[0] * t)))
    return eq, hs_example


def driven_ring_checks(rng, count=800):
    ne = dict(rings=count, max_sector_eigenvalue_violation=0., max_sector_compression_violation=0.,
              max_schur_residual=0., four_state_max_imaginary=0.)
    for j in range(count):
        n = int(rng.integers(4, 11))
        A = float(rng.uniform(.05, 30))
        lp = rng.uniform(-2, 2, n)
        lm = rng.uniform(-2, 2, n)
        lp += (A - (lp - lm).sum()) / n
        g = project(ring(np.exp(lp), np.exp(lm)), random_groups(n, 2, rng))
        G = g['G']
        H = -(G + G.T) / 2
        J = (G - G.T) / 2
        w, V = np.linalg.eigh(H)
        Q = (V / np.sqrt(w)) @ V.T
        cq = float(np.linalg.norm(Q @ J @ Q, 2))
        ct = float(1 / np.tan(np.pi / n) * np.tanh(A / (2 * n)))
        rho = -np.linalg.eigvals(G)
        ratio = float(np.max(abs(rho.imag) / rho.real))
        ne['max_sector_eigenvalue_violation'] = max(ne['max_sector_eigenvalue_violation'], ratio - cq)
        ne['max_sector_compression_violation'] = max(ne['max_sector_compression_violation'], cq - ct)
        ne['max_schur_residual'] = max(ne['max_schur_residual'], schur_residual(g, .7))
        if j < 200:
            g4 = project(ring(np.exp(rng.uniform(-2, 2, 4)), np.exp(rng.uniform(-2, 2, 4))), [[0, 1], [2, 3]])
            ne['four_state_max_imaginary'] = max(ne['four_state_max_imaginary'],
                                                 float(max(abs(np.linalg.eigvals(g4['G']).imag))))
    return ne


def toy_model():
    rows = []
    for k, h in [(.5, .1), (.1, .1), (.1, .5)]:
        L = np.array([[-k, k, 0, 0], [k, -k - h, h, 0], [0, h, -h - k, k], [0, 0, k, -k]])
        g = project(L, [[0, 1], [2, 3]], np.ones(4) / 4)
        rho, Q = np.linalg.eigh(-g['G'])
        weights = [np.outer(g['C'] @ q, g['C'] @ q) for q in Q.T]
        err = 0.
        for t in [0, .1, 1, 3]:
            err = max(err, abs(sum(w[0, 0] * np.exp(-r * t) for r, w in zip(rho, weights))
                               - .5 * h * h * np.exp(-(2 * k + h) * t)))
        rows.append(dict(k=k, h=h, kernel_rates=rho.tolist(), kernel_weights_11=[float(x[0, 0]) for x in weights],
                         closed_form_error=err, euler_g=1 - 2 * k - h,
                         euler_tau=float(-1 / np.log(abs(1 - 2 * k - h))),
                         euler_sign_alternation=bool(1 - 2 * k - h < 0), euler_K1_11=h * h / 2))
    return rows


def embedding_lmis(rng, count=200):
    out = dict(cases=count, feasible=0, infeasible=0, shifted_margin_checks=0)
    for _ in range(count):
        N = 3
        m = 4
        V = rng.normal(0, float(rng.uniform(.01, .6)), (N, m))
        z = np.ones(N) / np.sqrt(N)
        V -= z[:, None] * (z @ V)[None, :]
        gg = rng.uniform(.15, .85, m)
        Om = .5 * np.eye(N) + .5 * np.outer(z, z)
        E = np.block([[Om, V], [V.T, np.diag(gg)]])
        mine = float(np.linalg.eigvalsh(E).min())
        maxe = float(np.linalg.eigvalsh(E).max())
        d1 = float(np.linalg.eigvalsh(Om - (V / gg) @ V.T).min())
        d2 = float(np.linalg.eigvalsh(np.eye(N) - Om - (V / (1 - gg)) @ V.T).min())
        feasible = mine >= -1e-10 and maxe <= 1 + 1e-10
        assert feasible == (d1 >= -1e-10 and d2 >= -1e-10)
        out['feasible' if feasible else 'infeasible'] += 1
        cap = .95
        _, _, zz = np.linalg.svd(z[None, :], full_matrices=True)
        Zc = zz[1:].T
        zfull = np.r_[z, np.zeros(m)]
        _, _, qq = np.linalg.svd(zfull[None, :], full_matrices=True)
        Qc = qq[1:].T
        slack = cap * np.eye(N - 1) - Zc.T @ (Om + (V / (cap - gg)) @ V.T) @ Zc
        assert (np.linalg.eigvalsh(Qc.T @ E @ Qc).max() <= cap + 1e-10) == (np.linalg.eigvalsh(slack).min() >= -1e-10)
        out['shifted_margin_checks'] += 1
    return out


def sharp_interface():
    """Free diffusion on [-1, 1] lumped at 0: K_LL(t) = sum rho_j exp(-rho_j t) ~ t^(-3/2) / (4 sqrt(pi))."""
    roots = []
    for j in range(1, 1201):
        lo = j * np.pi + 1e-10
        hi = (j + .5) * np.pi - 1e-10
        for _ in range(45):
            mid = (lo + hi) / 2
            if np.tan(mid) - mid > 0:
                hi = mid
            else:
                lo = mid
        roots.append((lo + hi) / 2)
    rr = np.array(roots) ** 2
    rows = []
    for t in [1e-3, 1e-4, 1e-5]:
        val = float(np.sum(rr * np.exp(-rr * t)))
        rows.append(dict(t=t, K_LL=val, ratio_to_leading_term=val / (t ** -1.5 / (4 * np.sqrt(np.pi)))))
    return rows


def truncation_pole_shift():
    h = .1
    rho = .3
    a = .2 - np.sqrt(.02)
    dlam = 1 + h * h / (rho - a) ** 2
    rows = []
    for cutoff in [10., 20., 40.]:
        x = -a
        for _ in range(20):
            u = x + rho
            ex = np.exp(-u * cutoff)
            f = x + h - h * h * (1 - ex) / u
            fp = 1 + h * h * (1 - ex - cutoff * u * ex) / (u * u)
            x -= f / fp
        first = -h * h * np.exp(-(rho - a) * cutoff) / (rho - a) / dlam
        rows.append(dict(cutoff=cutoff, pole_shift=float(x + a), first_order_shift=float(first),
                         ratio=float((x + a) / first)))
    return rows


def second_reversible_set(count=400):
    """Independent set of reversible networks built differently (random energies and barriers)."""
    rng = np.random.default_rng(2026)
    failures = {}

    def fail(key):
        failures[key] = failures.get(key, 0) + 1

    ratios = []
    for _ in range(count):
        n = rng.integers(5, 14)
        N = rng.integers(2, min(5, n - 1) + 1)
        L = random_reversible(n, rng, eps=rng.uniform(0.5, 3), bar=rng.uniform(0.3, 2))
        perm = rng.permutation(n)
        cuts = np.sort(rng.choice(np.arange(1, n), N - 1, replace=False))
        g = LumpedGME(L, [list(x) for x in np.split(perm, cuts)])
        for s in [0.05, 0.7, 3.0]:
            That = g.A.T @ np.linalg.solve(s * np.eye(n) - g.L, np.diag(g.pi) @ g.A @ np.diag(1 / g.Pi))
            if not np.allclose(That, np.linalg.inv(s * np.eye(N) - g.M - g.K_laplace(s)), atol=1e-8):
                fail('laplace_identity')
        rho, Ws = g.kernel_modes()
        if np.max(np.abs(rho.imag)) > 1e-8:
            fail('complex_kernel_rate')
        for W in Ws:
            Wr = np.real(W)
            if np.abs(Wr - Wr.T).max() > 1e-8 or np.linalg.eigvalsh((Wr + Wr.T) / 2).min() < -1e-9:
                fail('weight_not_psd')
        for t in [0, 0.3, 2.0]:
            Kt = g.Ktilde(t)
            if np.abs(Kt - Kt.T).max() > 1e-8 or np.linalg.eigvalsh(Kt).min() < -1e-9:
                fail('kernel_not_psd')
            KP = g.K(t) @ np.diag(g.Pi)
            if np.abs(KP - KP.T).max() > 1e-8:
                fail('kernel_detailed_balance')
        r = np.sort(-np.linalg.eigvalsh((g.S + g.S.T) / 2))[1:]
        rh = np.sort(np.real(rho))
        for j in range(n - N):
            if not (r[j] - 1e-8 <= rh[j] <= r[j + N - 1] + 1e-8):
                fail('interlacing')
                break
        if not np.allclose(g.M + g.K_integral(), g.hummer_szabo(), atol=1e-7):
            fail('hummer_szabo')
        w, V = np.linalg.eigh((g.S + g.S.T) / 2)
        slow, _ = np.linalg.qr(V[:, np.argsort(-w)[:N]])
        cos2 = np.min(np.linalg.svd(g.U.T @ slow, compute_uv=False)) ** 2
        if rh[0] < r[N - 1] * cos2 - 1e-8:
            fail('angle_bound')
        ratios.append(rh[0] / (r[N - 1] * cos2))
        K0 = np.linalg.norm(g.Ktilde(0), 2)
        for t in [0.5, 1.5, 4.0]:
            if np.linalg.norm(g.Ktilde(t), 2) > K0 * np.exp(-rh[0] * t) + 1e-10:
                fail('tail_bound')
    return dict(networks=count, failures=failures, min_weak_angle_ratio=float(min(ratios)))


def driven_identities(count=300):
    """Laplace-space GME identity and Hummer-Szabo identity on random driven networks."""
    rng = np.random.default_rng(300)
    worst_schur = worst_hs = 0.
    for _ in range(count):
        n = int(rng.integers(4, 10))
        R = np.exp(rng.normal(0, 1.5, (n, n))) * (rng.random((n, n)) < 0.6)
        np.fill_diagonal(R, 0)
        for i in range(n):
            R[(i + 1) % n, i] = R[(i + 1) % n, i] or np.exp(rng.normal(0, 1.5))
        L = R - np.diag(R.sum(0))
        N = int(rng.integers(2, min(4, n - 1) + 1))
        perm = rng.permutation(n)
        cuts = np.sort(rng.choice(np.arange(1, n), N - 1, replace=False))
        g = LumpedGME(L, [list(x) for x in np.split(perm, cuts)])
        for s in [0.05, 0.7, 3.0]:
            That = g.A.T @ np.linalg.solve(s * np.eye(n) - g.L, np.diag(g.pi) @ g.A @ np.diag(1 / g.Pi))
            worst_schur = max(worst_schur, float(np.abs(That - np.linalg.inv(s * np.eye(N) - g.M - g.K_laplace(s))).max()))
        worst_hs = max(worst_hs, float(np.abs(g.M + g.K_integral() - g.hummer_szabo()).max()))
    return dict(networks=count, max_laplace_identity_error=worst_schur, max_hummer_szabo_error=worst_hs)


def four_state_conventions():
    """Chain 1-2-3-4 with end rates k and central rate h, lumped {1,2} | {3,4}: kernel from direct
    projection versus the closed forms for continuous time, for t = I + L and for t = exp(L)."""
    rows = []
    for k, h in [(.5, .1), (.1, .1), (.1, .5)]:
        L = np.array([[-k, k, 0, 0], [k, -k - h, h, 0], [0, h, -h - k, k], [0, 0, k, -k]])
        g = project(L, [[0, 1], [2, 3]], np.ones(4) / 4)
        S, U, V = g['S'], g['U'], g['V']
        err_ct = max(abs(float((g['C'] @ sl.expm(g['G'] * t) @ g['B'])[0, 0]) - h * h / 2 * np.exp(-(2 * k + h) * t))
                     for t in [0, .1, 1, 3])
        T = np.eye(4) + S
        gd = 1 - 2 * k - h
        err_euler = max(abs(float((U.T @ T @ V @ np.linalg.matrix_power(V.T @ T @ V, m - 1) @ V.T @ T @ U)[0, 0])
                            - h * h / 2 * gd ** (m - 1)) for m in range(1, 8))
        E = sl.expm(S)
        d = np.sqrt(k * k + h * h)
        ge = np.exp(-(k + h)) * (np.cosh(d) - k / d * np.sinh(d))
        be = np.exp(-(k + h)) * h / d * np.sinh(d)
        err_exact = max(abs(float((U.T @ E @ V @ np.linalg.matrix_power(V.T @ E @ V, m - 1) @ V.T @ E @ U)[0, 0])
                            - be * be / 2 * ge ** (m - 1)) for m in range(1, 8))
        rows.append(dict(k=k, h=h, continuous_error=err_ct, euler_error=err_euler, exact_sampling_error=err_exact,
                         euler_g=gd, euler_tau=float(-1 / np.log(abs(gd)))))
    return rows


if __name__ == '__main__':
    rng = np.random.default_rng(2026101551)
    eq, hs_example = reversible_checks(rng)
    ne = driven_ring_checks(rng)
    toy = toy_model()
    lmi = embedding_lmis(rng)
    assert eq['max_interlacing_violation'] < 1e-9 and eq['max_stronger_angle_violation'] < 1e-9
    assert ne['max_sector_compression_violation'] < 1e-8 and ne['max_sector_eigenvalue_violation'] < 1e-8
    second = second_reversible_set()
    driven = driven_identities()
    conventions = four_state_conventions()
    assert not second['failures'] and driven['max_hummer_szabo_error'] < 1e-8
    assert max(max(r['continuous_error'], r['euler_error'], r['exact_sampling_error']) for r in conventions) < 1e-14
    result = dict(reversible=eq, reversible_second_set=second, driven_identities=driven, driven_rings=ne,
                  toy_model=toy, four_state_conventions=conventions, embedding_lmis=lmi,
                  sharp_interface=sharp_interface(), truncation_pole_shift=truncation_pole_shift(),
                  hummer_szabo_negative_offdiagonal_example=hs_example)
    json.dump(result, open(output('equilibrium_checks.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'hummer_szabo_negative_offdiagonal_example'}, indent=2))
