import numpy as np


def matrix_pencil(y, dt, order):
    """Fit y_k = sum_j a_j z_j^k, k = 0..K-1. Returns rates lam (y ~ sum a exp(-lam t)) and a."""
    K = len(y)
    Lp = K // 2
    Y = np.array([y[i:i + Lp + 1] for i in range(K - Lp)])
    U, s, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:order].conj().T
    V1, V2 = V[:-1], V[1:]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    z = z[np.abs(z) < 1 - 1e-6]
    Z = np.vander(z, K, increasing=True).T
    a = np.linalg.lstsq(Z, y.astype(complex), rcond=None)[0]
    lam = -np.log(z) / dt
    return lam, a
