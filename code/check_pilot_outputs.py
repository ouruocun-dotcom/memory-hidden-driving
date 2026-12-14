from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pilot_test import models,DT,MoriScalar,stationary,NLAGS
summary=json.loads((ROOT/'results/production_pilot_summary.json').read_text());modeldict={n:(L,f) for n,L,f in models()};report=[]
for rec in summary:
 z=np.load(ROOT/'results'/f"production_{rec['name']}_noise{rec['noise']}.npz");v=z['statistics'];rad=z['box_radii'];g=v[:,:,5:7];target=z['target_nu'];bad=z['method_failure'];den=g[:,:,0]+rad[:,:,0];box=np.where(bad,0,2*np.maximum(0,-(g[:,:,1]+rad[:,:,1]))/den);assert np.max(abs(box-v[:,:,3]))<1e-12;assert v.shape==(2000,3,7)
 L,f=modeldict[rec['name']];p=stationary(L);M=MoriScalar(L,f);lam,a=M.corr_modes()
 if np.max(abs(M.S-M.S.T))<1e-10:
  w,V=np.linalg.eigh((M.S+M.S.T)/2);keep=w < -1e-8;lam=-w[keep];a=(M.u@V[:,keep])**2
 gj=M.var*np.real(np.exp(-np.outer(DT*np.arange(1,NLAGS+1),lam))@a);jl=np.column_stack([z['selected_lag'],np.full(2000,int(z['oracle_lag'])),np.full(2000,int(z['oracle_lag']))]);truth=np.stack([np.full_like(jl,M.var+rec['noise']**2,dtype=float),gj[jl-1]],axis=-1);tc=np.maximum(0,-2*truth[:,:,1]/truth[:,:,0]);assert np.max(abs(tc-target))<1e-12
 covers=np.all(abs(g-truth)<=rad,axis=-1);assert np.array_equal(covers,v[:,:,4]>.5)
 for i in range(3):
  assert (box[:,i]<=target[:,i]+1e-12).sum()==rec['summaries'][i]['box_target_coverage']['count'];assert (box[:,i]>1e-12).sum()==rec['summaries'][i]['box_positive']['count']
 # Recover pilot argmin independently, including all-positive rule.
 assert np.array_equal(np.argmin(z['pilot_covariances'],axis=1)+1,z['selected_lag']);assert np.array_equal(np.min(z['pilot_covariances'],axis=1)>=0,z['pilot_all_nonnegative'])
 report.append(dict(name=rec['name'],noise=rec['noise'],repeats=2000,failures=int(bad.sum()),max_box_reconstruction_abs_error=float(np.max(abs(box-v[:,:,3])))))
print('PASS',len(report),'designs')
