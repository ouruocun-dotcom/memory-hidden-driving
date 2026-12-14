import sys,json,math
from pathlib import Path
import numpy as np
b=Path(__file__).resolve().parents[1];sys.path.insert(0,str(b/'base_code'))
from core.kinesin import generator,dmu_lower,chemical_potential,READOUTS
from core.mori import MoriScalar,phase
from kinesin.scan import grid_variation
out=[]
for atp in 10**np.linspace(-1,4,21):
 L,_=generator(atp);full=np.linalg.eigvals(L);r=[]
 for ss in READOUTS:
  f=np.zeros(6);f[list(ss)]=1;M=MoriScalar(L,f);lam,a=M.corr_modes();keep=np.abs(a)>1e-9*np.abs(a).sum();pole=phase(-lam[keep]);zero=phase(M.chat_zeros());nu=max(0,grid_variation(M)[0]);tv=math.sqrt(nu*(nu+2));r.append(dict(states=[i+1 for i in ss],pole=dmu_lower(pole),zero=dmu_lower(zero),tv=dmu_lower(tv)))
 fixed=next(x for x in r if x['states']==[1,2]);out.append(dict(ATP=float(atp),dmu=chemical_potential(atp),real_spectrum=bool(np.max(np.abs(full.imag))<1e-8*np.max(np.abs(full))),fixed=fixed,all=r))
p=b/'results';(p/'comparison_scan.json').write_text(json.dumps(out,indent=2));
for x in out:
 if x['ATP']>=1000: print(x['ATP'],x['real_spectrum'],x['fixed'])
print('fixed maxfrac',max(max(x['fixed']['zero'],x['fixed']['tv'])/x['dmu'] for x in out))
