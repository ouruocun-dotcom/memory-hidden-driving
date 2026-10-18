"""Mori memory kernel of a scalar observable of a finite Markov jump process.

With S = D^{-1/2} L D^{1/2} and u the normalized, centered observable,
    c(t) = u^T exp(S t) u,
    chat(s) = 1 / (s - m - khat(s)),   khat(s) = C (s - G)^{-1} B,
where G, B, C are the blocks of S on the hidden space orthogonal to sqrt(pi) and u.
The active poles of khat are the zeros of chat.
"""
import numpy as np
import scipy.linalg as sl


def stationary(L):
    w, v = np.linalg.eig(L)
    i = np.argmin(np.abs(w))
    p = np.real(v[:, i])
    return p / p.sum()


class MoriScalar:
    def __init__(self, L, f, pi=None):
        self.L = np.asarray(L, float)
        n = L.shape[0]
        self.n = n
        self.pi = stationary(self.L) if pi is None else pi
        Dh, Dhi = np.diag(np.sqrt(self.pi)), np.diag(1 / np.sqrt(self.pi))
        self.S = Dhi @ self.L @ Dh
        g = np.asarray(f, float) - self.pi @ f
        u = np.sqrt(self.pi) * g
        self.var = float(u @ u)
        self.u = u / np.sqrt(self.var)
        P = np.column_stack([np.sqrt(self.pi), self.u])
        self.V = sl.null_space(P.T)
        self.G = self.V.T @ self.S @ self.V
        self.B = self.V.T @ self.S @ self.u
        self.C = self.u @ self.S @ self.V
        self.m = float(self.u @ self.S @ self.u)

    def kernel_modes(self):
        """Decay rates rho and residues r of the kernel, k(t) = sum r exp(-rho t)."""
        w, Q = np.linalg.eig(self.G)
        Qi = np.linalg.inv(Q)
        res = np.array([(self.C @ Q[:, j]) * (Qi[j, :] @ self.B) for j in range(len(w))])
        return -w, res

    def corr_modes(self):
        """Decay rates lam and amplitudes a of the correlation, c(t) = sum a exp(-lam t)."""
        w, Q = np.linalg.eig(self.S)
        Qi = np.linalg.inv(Q)
        amp = np.array([(self.u @ Q[:, j]) * (Qi[j, :] @ self.u) for j in range(len(w))])
        keep = np.abs(w) > 1e-10
        return -w[keep], amp[keep]

    def chat_zeros(self, tol=1e-9):
        """Zeros of chat(s) = sum_j a_j / (s + lam_j), from the numerator polynomial."""
        lam, a = self.corr_modes()
        keep = np.abs(a) > tol * np.abs(a).sum()
        return zeros_from_modes(lam[keep], a[keep])


def zeros_from_modes(lam, a):
    num = np.zeros(1, complex)
    for j in range(len(lam)):
        p = np.array([1.0 + 0j])
        for k in range(len(lam)):
            if k != j:
                p = np.polymul(p, [1.0, lam[k]])
        num = np.polyadd(num, a[j] * p)
    return np.roots(num)


def phase(z):
    """Largest oscillation-to-decay ratio |Im z| / (-Re z) among zeros in the left half-plane."""
    z = np.atleast_1d(z)
    z = z[np.real(z) < -1e-12]
    return float(np.max(np.abs(z.imag) / np.abs(z.real))) if len(z) else 0.0


def gamma_cycle(n, A):
    return np.tanh(abs(A) / (2 * n)) / np.tan(np.pi / n)
