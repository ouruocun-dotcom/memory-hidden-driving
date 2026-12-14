"""Five-state ring, lumped into macrostates {1,2} and {3,4,5}: every microscopic eigenvalue is real,
but the hidden block has a complex pair and the macrostate kernel has complex residues."""
import json
import numpy as np
from core.lumping import ring, project
from core.paths import output

FORWARD = [0.1759234416263189, 0.5475246367344195, 1.417145273121315, 1.5557066265159554, 1.3402385107837302]
BACKWARD = [0.8259904333630822, 0.5155028520754485, 0.16894207927456387, 0.39977865193569007, 1.5987280631426173]

L = ring(np.array(FORWARD), np.array(BACKWARD))
g = project(L, [[0, 1], [2, 3, 4]])
r, Q = np.linalg.eig(g['G'])
Qi = np.linalg.inv(Q)
residues = np.array([(g['C'] @ Q[:, j])[0] * (Qi[j, :] @ g['B'])[0] for j in range(len(r))])
micro = np.linalg.eigvals(L)
affinity = float(np.log(np.array(FORWARD) / np.array(BACKWARD)).sum())
ratio = float(max(abs(r.imag) / (-r.real)))
bound = float(np.tanh(abs(affinity) / 10) / np.tan(np.pi / 5))
assert max(abs(micro.imag)) < 1e-10 and max(abs(r.imag)) > .1
assert max(abs(residues.imag)) > .18 and ratio <= bound + 1e-12
out = dict(microscopic_eigenvalues=sorted(micro.real.tolist()),
           hidden_eigenvalues=[[float(z.real), float(z.imag)] for z in r],
           kernel_residues_11=[[float(z.real), float(z.imag)] for z in residues],
           affinity=affinity, oscillation_to_decay_ratio=ratio, sector_bound=bound,
           eigenpair_residual=float(np.max(abs(g['G'] @ Q - Q * r))))
json.dump(out, open(output('five_state_example.json'), 'w'), indent=2)
print('largest imaginary part, microscopic spectrum:', f'{max(abs(micro.imag)):.1e}')
print('hidden eigenvalues:', np.round(r, 10))
print('kernel residues (1,1):', np.round(residues, 10))
print(f'oscillation-to-decay ratio {ratio:.6f} <= sector bound {bound:.6f}')
