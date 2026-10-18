"""Uniform driven three-state ring observed through the indicator of one state.

Rates are exp(A/6) clockwise and exp(-A/6) counterclockwise. The correlation is
c(t) = exp(-alpha t) cos(beta t) and the memory kernel is -beta^2 exp(-alpha t), so the only
memory pole is real while the variation excess is positive for every A > 0.
"""
import json
import math
import numpy as np
from core.paths import output


def benchmark(affinity):
    p, r = math.exp(affinity / 6), math.exp(-affinity / 6)
    alpha, beta = 1.5 * (p + r), math.sqrt(3) * (p - r) / 2
    L = np.zeros((3, 3))
    for i in range(3):
        L[(i + 1) % 3, i] = p
        L[(i - 1) % 3, i] = r
        L[i, i] = -p - r
    u = np.array([2., -1., -1.]) / math.sqrt(6)
    hidden = np.array([0., 1., -1.]) / math.sqrt(2)
    memory_pole = float(hidden @ L @ hidden)
    memory_residue = float((u @ L @ hidden) * (hidden @ L @ u))
    eigenvalues, vectors = np.linalg.eig(L)
    inverse = np.linalg.inv(vectors)
    errors = []
    for t in np.linspace(0, 10 / alpha, 101):
        exact = math.exp(-alpha * t) * math.cos(beta * t)
        projected = (u @ vectors @ np.diag(np.exp(eigenvalues * t)) @ inverse @ u).real
        errors.append(abs(projected - exact))
    q = beta / alpha
    first_extremum = (math.pi - math.atan(1 / q)) / beta
    first_depth = math.exp(-alpha * first_extremum) * q / math.sqrt(1 + q * q)
    # Successive extrema alternate in sign and shrink by exp(-pi/q).
    excess = 2 * first_depth / (-math.expm1(-math.pi / q))
    inferred = 2 * math.pi * math.sqrt(excess * (excess + 2))
    # With the maximum cycle length known to be three: A >= 6 artanh(sqrt(3) sqrt(nu (nu + 2))).
    refined = 6 * math.atanh(math.sqrt(3) * math.sqrt(excess * (excess + 2)))
    return dict(affinity=affinity, alpha=alpha, beta=beta, q=q,
                memory_pole=memory_pole, expected_memory_pole=-alpha,
                memory_residue=memory_residue, expected_memory_residue=-beta * beta,
                correlation_max_abs_error=max(errors),
                first_extremum=first_extremum, variation_excess=excess,
                universal_affinity_lower=inferred, three_cycle_affinity_lower=refined,
                sector_variation_envelope=math.sqrt(1 + q * q) - 1)


if __name__ == '__main__':
    results = [benchmark(A) for A in [.5, 1., 3., 6., 12.]]
    for result in results:
        assert result['correlation_max_abs_error'] < 1e-12
        assert abs(result['memory_pole'] - result['expected_memory_pole']) < 1e-12
        assert abs(result['memory_residue'] - result['expected_memory_residue']) < 1e-12
        assert result['variation_excess'] <= result['sector_variation_envelope']
    json.dump(results, open(output('three_state_ring.json'), 'w'), indent=2)
    print(' A        nu          A* lower bound   with cycle length 3')
    for r in results:
        print(f"{r['affinity']:4g}  {r['variation_excess']:.4e}  {r['universal_affinity_lower']:.4e}       "
              f"{r['three_cycle_affinity_lower']:.4e}")
