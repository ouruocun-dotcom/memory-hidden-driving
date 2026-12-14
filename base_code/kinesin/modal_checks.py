"""Modal correlations versus matrix exponentials, and the exposure factor versus direct quadrature."""
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from core.kinesin import generator
from core.mori import MoriScalar, stationary

L, _ = generator(316.23)
f = np.array([1, 1, 0, 0, 0, 0.])
M = MoriScalar(L, f)
lam, a = M.corr_modes()
pi = stationary(L)
g = f - pi @ f
modal = max(abs(np.real(np.sum(a * np.exp(-lam * t))) - (g @ expm(L * t) @ (pi * g)) / M.var)
            for t in [0, .0001, .00734, .03])
exposure = []
for D in [.000367, .003, .012]:
    t = max(1, round(.00734 / D)) * D
    x = lam * D
    forward = np.real(np.sum(a * np.exp(-lam * (t - D)) * (-np.expm1(-x)) ** 2 / x ** 2))

    def integrand(h):
        return (D - abs(h)) / D ** 2 * np.real(np.sum(a * np.exp(-lam * (t + h))))

    direct = quad(integrand, -D, 0, epsabs=1e-11)[0] + quad(integrand, 0, D, epsabs=1e-11)[0]
    exposure.append(abs(direct - forward))
assert modal < 1e-10 and max(exposure) < 1e-9
print(f'modal vs matrix exponential: {modal:.2e}; exposure factor vs quadrature: {max(exposure):.2e}')
