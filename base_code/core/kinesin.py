"""Six-state chemomechanical kinesin network of Liepelt and Lipowsky, PRL 98, 258102 (2007).

States 1-6 form the chemical ring 1-2-3-4-5-6-1 with the mechanical chord 2-5.
Rates w[(i, j)] are for i -> j; the generator L uses columns as source states.
Rate constants are from Table I of that paper. By default kappa_16 = 0.02 is kept and
kappa_65 is fixed by the balance condition with K_eq = 4.9e11 uM; the alternative
'derive_k16' fixes kappa_16 instead, and 'table_rounded' uses the tabulated values.
Concentrations are in uM.
"""
import itertools
import math
import numpy as np

ROWS = {
    '15': dict(k25=3e5, k52=.24, k12=2., k21=100., k56=100., k61=100., k65=.02, k16=.02,
               theta=.65, e12=.25, e56=.15, e61=.15),
    '9': dict(k25=3e5, k52=.24, k12=1.8, k21=100., k56=200., k61=200., k65=.09, k16=.02,
              theta=.3, e12=.25, e56=.05, e61=.05),
    '12': dict(k25=3e5, k52=.24, k12=4., k21=100., k56=225., k61=225., k65=.25, k16=.02,
               theta=None, e12=None, e56=None, e61=None),
}
KEQ = 4.9e11


def parameters(row='15', policy='derive_k65'):
    p = ROWS[str(row)].copy()
    if policy == 'derive_k65':
        p['k65'] = p['k25'] * p['k12'] * p['k56'] * p['k61'] / (KEQ * p['k52'] * p['k21'] * p['k16'])
    elif policy == 'derive_k16':
        p['k16'] = p['k25'] * p['k12'] * p['k56'] * p['k61'] / (KEQ * p['k52'] * p['k21'] * p['k65'])
    elif policy != 'table_rounded':
        raise ValueError('unknown balance policy')
    p['k54'] = p['k21'] * (p['k52'] / p['k25']) ** 2
    return p


def generator(ATP, ADP=100., P=100., load=0., row='15', policy='derive_k65'):
    if min(ATP, ADP, P) <= 0:
        raise ValueError('concentrations must be positive (uM)')
    p = parameters(row, policy)
    if load and p['theta'] is None:
        raise ValueError('load-distribution factors are not available for this parameter row')

    def chi(e):
        return 1. if load == 0 else 2 / (1 + math.exp(e * load))

    theta = p['theta'] or 0
    w = {(1, 2): p['k12'] * ATP * chi(p['e12']), (2, 1): p['k21'] * chi(p['e12']),
         (2, 5): p['k25'] * math.exp(-theta * load), (5, 2): p['k52'] * math.exp((1 - theta) * load),
         (5, 6): p['k56'] * chi(p['e56']), (6, 5): p['k65'] * ADP * chi(p['e56']),
         (6, 1): p['k61'] * chi(p['e61']), (1, 6): p['k16'] * P * chi(p['e61']),
         (4, 5): p['k12'] * ATP * chi(p['e12']), (5, 4): p['k54'] * chi(p['e12']),
         (2, 3): p['k56'] * chi(p['e56']), (3, 2): p['k65'] * ADP * chi(p['e56']),
         (3, 4): p['k61'] * chi(p['e61']), (4, 3): p['k16'] * P * chi(p['e61'])}
    L = np.zeros((6, 6))
    for (i, j), r in w.items():
        L[j - 1, i - 1] += r
        L[i - 1, i - 1] -= r
    return L, w


def affinity(w, cycle):
    n = len(cycle)
    return sum(math.log(w[(i, cycle[(k + 1) % n])] / w[(cycle[(k + 1) % n], i)]) for k, i in enumerate(cycle))


def chemical_potential(ATP, ADP=100., P=100.):
    """Delta mu in units of kT."""
    return math.log(KEQ * ATP / (ADP * P))


def dmu_lower(q):
    """Lower bound on Delta mu from a certified ratio q, using Gamma = sqrt(3) tanh(Delta mu / 6)."""
    x = q / math.sqrt(3)
    return math.inf if x >= 1 else 6 * math.atanh(x)


# The 31 binary readouts: indicator of a subset of states containing state 1
# (a subset and its complement give the same normalized correlation).
READOUTS = [s for r in range(1, 6) for s in itertools.combinations(range(6), r) if 0 in s]
