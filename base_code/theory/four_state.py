"""Four-state network with a real microscopic spectrum and complex memory poles (Fig. 1a)."""
import json
import numpy as np
from core.mori import MoriScalar
from core.paths import output

L = np.array([[-18, 19, 9, 12], [2, -41, 8, 10], [12, 14, -34, 5], [4, 8, 17, -27]], float)
M = MoriScalar(L, np.array([1, 0, 0, 0.]))
lam, a = M.corr_modes()
zeros = M.chat_zeros()
rho, res = M.kernel_modes()
t = np.linspace(0, 0.15, 400)
c = np.real([np.sum(a * np.exp(-lam * tt)) for tt in t])
k = np.real([np.sum(res * np.exp(-rho * tt)) for tt in t])
micro = (-np.linalg.eigvals(L)).real
result = dict(micro=micro.tolist(), zeros=[[float(x.real), float(x.imag)] for x in zeros],
              t=t.tolist(), c=c.tolist(), k=k.tolist())
json.dump(result, open(output('four_state.json'), 'w'), indent=1)
print('microscopic rates:', np.round(np.sort(micro[micro > 1e-9]), 5))
print('memory poles:', np.round(zeros, 5))
