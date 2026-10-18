"""Projection of a Markov generator onto lumped macrostates (matrix Mori blocks)."""
import numpy as np
import scipy.linalg as sl


def stationary(L):
    a = L.copy()
    a[-1, :] = 1.
    b = np.zeros(len(L))
    b[-1] = 1
    p = np.linalg.solve(a, b)
    if p.min() <= 0:
        raise ValueError('stationary distribution is not positive')
    return p


def project(L, groups, pi=None):
    """Blocks of S = D^{-1/2} L D^{1/2} for the resolved space spanned by the macrostate
    indicators (U) and its orthogonal complement (V)."""
    pi = stationary(L) if pi is None else pi
    A = np.zeros((len(L), len(groups)))
    for j, g in enumerate(groups):
        A[g, j] = 1
    Pi = A.T @ pi
    U = np.sqrt(pi)[:, None] * A / np.sqrt(Pi)
    _, _, vh = np.linalg.svd(U.T, full_matrices=True)
    V = vh[len(groups):].T
    S = L * np.sqrt(pi)[None, :] / np.sqrt(pi)[:, None]
    return dict(S=S, U=U, V=V, M=U.T @ S @ U, G=V.T @ S @ V, B=V.T @ S @ U, C=U.T @ S @ V, pi=pi, Pi=Pi)


def ring(forward, backward):
    """Unicyclic generator with rates forward[i]: i -> i+1 and backward[i]: i+1 -> i."""
    n = len(forward)
    L = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        L[j, i] += forward[i]
        L[i, i] -= forward[i]
        L[i, j] += backward[i]
        L[j, j] -= backward[i]
    return L


def _stationary_eig(L):
    w, v = np.linalg.eig(L)
    i = np.argmin(np.abs(w))
    p = np.real(v[:, i])
    p = np.abs(p) if np.all(p.real * np.sign(p.real.sum()) >= -1e-12) else p
    return p / p.sum()


class LumpedGME:
    """Exact generalized master equation for macrostate populations starting from local equilibrium.

    dP/dt = M P(t) + int_0^t K(s) P(t - s) ds with M = A^T L D A D_N^{-1} and
    K(t) = D_N^{1/2} Ktilde(t) D_N^{-1/2}, Ktilde(t) = C exp(G t) B in the symmetrized frame.
    """

    def __init__(self, L, groups, pi=None):
        self.L = np.asarray(L, float)
        n = self.L.shape[0]
        self.n, self.N = n, len(groups)
        self.pi = _stationary_eig(self.L) if pi is None else np.asarray(pi, float)
        self.A = np.zeros((n, len(groups)))
        for J, g in enumerate(groups):
            self.A[list(g), J] = 1.0
        self.Pi = self.A.T @ self.pi
        Dh = np.diag(np.sqrt(self.pi))
        Dhi = np.diag(1 / np.sqrt(self.pi))
        self.S = Dhi @ self.L @ Dh
        self.U = Dh @ self.A @ np.diag(1 / np.sqrt(self.Pi))
        self.Vq = sl.null_space(self.U.T)
        self.G = self.Vq.T @ self.S @ self.Vq
        self.B = self.Vq.T @ self.S @ self.U
        self.C = self.U.T @ self.S @ self.Vq
        self.Mt = self.U.T @ self.S @ self.U
        self.DNh = np.diag(np.sqrt(self.Pi))
        self.DNhi = np.diag(1 / np.sqrt(self.Pi))
        self.M = self.DNh @ self.Mt @ self.DNhi

    def Ktilde(self, t):
        return self.C @ sl.expm(self.G * t) @ self.B

    def K(self, t):
        return self.DNh @ self.Ktilde(t) @ self.DNhi

    def kernel_modes(self):
        """Rates rho and rank-one weights W_k with Ktilde(t) = sum_k W_k exp(-rho_k t)."""
        w, V = np.linalg.eig(self.G)
        Vi = np.linalg.inv(V)
        return -w, [np.outer(self.C @ V[:, k], Vi[k, :] @ self.B) for k in range(len(w))]

    def K_integral(self):
        return self.DNh @ (-self.C @ np.linalg.solve(self.G, self.B)) @ self.DNhi

    def K_laplace(self, s):
        m = self.G.shape[0]
        return self.DNh @ (self.C @ np.linalg.solve(s * np.eye(m) - self.G, self.B)) @ self.DNhi

    def hummer_szabo(self):
        """Hummer-Szabo rate matrix, from the fundamental matrix (pi 1^T - L)^{-1}."""
        one = np.ones(self.n)
        Z = np.linalg.inv(np.outer(self.pi, one) - self.L) - np.outer(self.pi, one)
        R = self.A.T @ Z @ np.diag(self.pi) @ self.A @ np.diag(1 / self.Pi)
        Pi1 = np.outer(self.Pi, np.ones(self.N))
        return -np.linalg.inv(Pi1 + R) + Pi1


def random_reversible(n, rng, density=0.6, eps=1.5, bar=1.0):
    """Random detailed-balance generator: rate j -> i is exp(-(B_ij - E_j)) on a random connected graph."""
    W = (rng.random((n, n)) < density).astype(float)
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0)
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1
    E = rng.normal(0, eps, n)
    Bm = rng.normal(0, bar, (n, n))
    Bm = (Bm + Bm.T) / 2
    R = W * np.exp(-(Bm - E[None, :]))
    np.fill_diagonal(R, 0)
    return R - np.diag(R.sum(0))
