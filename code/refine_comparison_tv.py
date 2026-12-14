"""Re-evaluate all TV grids with high-precision modes and an exactly centered stationary distribution.
Values at the numerical floor are marked unresolved.
"""
from pathlib import Path
import sys,json,time
import numpy as np
import mpmath as mp
from certify_spectrum import exact_generator
ROOT=Path(__file__).resolve().parents[1]
mp.mp.dps=80
rows=json.loads((ROOT/'results/comparison_scan.json').read_text())
for row in rows:
 L=exact_generator(format(row['ATP'],'.17g'));p=L.nullspace()[0];p=p/sum(p)
 cv=lambda q:mp.mpf(str(q.p))/mp.mpf(str(q.q))
 A=mp.matrix([[cv(L[i,j]) for j in range(6)] for i in range(6)])
 pi=mp.matrix([cv(z) for z in p]);ev,Q=mp.eig(A,left=False,right=True);Qi=Q**-1
 keep=[j for j in range(6) if abs(ev[j])>mp.mpf('1e-40')]
 lam=np.array([complex(-ev[j]) for j in keep]);ts=np.r_[0,np.geomspace(1e-3/max(abs(lam)),40/min(lam.real),5000)]
 E=np.exp(-np.outer(ts,lam));maxc0=0.;mxnu=0.
 for r in row['all']:
  f=mp.matrix([int(i+1 in r['states']) for i in range(6)]);mu=sum(pi[i]*f[i] for i in range(6));g=f-mp.ones(6,1)*mu;v=sum(pi[i]*g[i]**2 for i in range(6));b=mp.matrix([pi[i]*g[i] for i in range(6)])
  amp=np.array([complex((g.T*Q[:,j])[0]*(Qi[j,:]*b)[0]/v) for j in keep]);c=(E@amp).real;maxc0=max(maxc0,abs(c[0]-1));c[0]=1.
  raw=max(0.,float(abs(np.diff(c)).sum()+abs(c[-1])-1));nu=raw if raw>1e-11 else 0.
  val=6*np.arctanh(np.sqrt(nu*(nu+2))/np.sqrt(3));old=r['tv'];r.update(tv_raw_grid_excess=raw,tv_numerically_resolved=bool(raw>1e-11),tv=float(val),tv_original_double=float(old));mxnu=max(mxnu,raw)
 row['fixed']=dict(next(r for r in row['all'] if r['states']==[1,2]))
 print(row['ATP'],mxnu,flush=True)
 (ROOT/'results/comparison_scan_refined.json').write_text(json.dumps(rows,indent=2))
