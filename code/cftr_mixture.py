"""Illustrative positive mixture for the archived clipped FRET grid. Rates in 1/s."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import linprog
root=Path(__file__).resolve().parents[1]
y=np.array(json.loads((root/'base_code/output/cftr_analysis.json').read_text())['results']['clipped_50']['correlation'])
rates=np.geomspace(1e-5,1e3,180)
A=np.exp(-np.outer(np.arange(len(y))*.1,rates))
fit=linprog(np.r_[np.zeros(180),1],np.c_[np.vstack([A,-A]),-np.ones(42)],np.r_[y,-y],np.r_[np.ones(180),0][None], [1],options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
assert fit.success
w=fit.x[:-1]
print(json.dumps(dict(max_error=float(max(abs(A@w-y))),components=[[r,x] for r,x in zip(rates,w) if x>0]),indent=2))
