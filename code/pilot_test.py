"""Pilot/test TV calibration. Engineering seeds are separate; production requires --production."""
from pathlib import Path
import sys,json,time,argparse
import numpy as np
from scipy.linalg import expm
ROOT=Path(__file__).resolve().parents[1]
PUBLIC=ROOT/'base_code'
sys.path.insert(0,str(PUBLIC))
from core.kinesin import generator
from core.mori import stationary, MoriScalar
from core.stats import two_point_bounds,proportion,covstat
DT=.000367;NLAGS=80;N=100;NPILOT=25;NTEST=75;STEPS=int(1/DT)

def models():
 L,_=generator(316.23);p=stationary(L);flow=L*p[None,:];rev=(flow+flow.T)/2/p[None,:]
 L2,_=generator(1000)
 return [('driven316',L,np.array([1,1,0,0,0,0.])),('driven1000',L2,np.array([1,1,0,0,0,0.])),('reversible',rev,np.array([1,1,0,0,0,0.])),('boundary',np.array([[-2000.,2000.],[2000.,-2000.]]),np.array([0.,1.]))]

def simulate(L,f,noise,rng,repeats):
 p=stationary(L);P=expm(L*DT);assert P.min()>-1e-12;P=np.maximum(P,0);P/=P.sum(0);cdf=P.cumsum(0);s=rng.choice(len(p),repeats*N,p=p);X=np.empty((repeats*N,STEPS))
 for k in range(STEPS):
  X[:,k]=f[s];s=np.minimum((rng.random(len(s))[:,None]>cdf[:,s].T).sum(1),len(p)-1)
 if noise:X+=noise*rng.normal(size=X.shape)
 return X.reshape(repeats,N,STEPS),p

def sufficient(x,j):
 return np.column_stack([x.mean(1),(x*x).mean(1),(x[:,:-j]*x[:,j:]).mean(1),(x[:,:-j]+x[:,j:]).mean(1)])

def select(pilot):
 mu=pilot.mean();v=[]
 for j in range(1,NLAGS+1):v.append(np.mean((pilot[:,:-j]-mu)*(pilot[:,j:]-mu)))
 return int(np.argmin(v))+1,bool(min(v)>=0),v

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--production',action='store_true');ap.add_argument('--repeats',type=int);a=ap.parse_args();R=a.repeats or (2000 if a.production else 4);B=999 if a.production else 99;mode='production' if a.production else 'engineering';batch=20;seed=2026120703000 if a.production else 2026120709000
 out=[]
 for mi,(name,L,f) in enumerate(models()):
  pi=stationary(L);g=f-pi@f;var=pi@(g*g);M=MoriScalar(L,f)
  if np.max(abs(M.S-M.S.T))<1e-10:
   ev,V=np.linalg.eigh((M.S+M.S.T)/2);keep=ev < -1e-8;lam=-ev[keep];amp=(M.u@V[:,keep])**2
  else:lam,amp=M.corr_modes()
  gj=var*np.real(np.exp(-np.outer(DT*np.arange(1,NLAGS+1),lam))@amp);oracle=int(np.argmin(gj))+1
  for si,noise in enumerate([0.,.3]):
   t0=time.perf_counter();records=[];lags=[];flags=[];targets=[];boxes=[];failures=[];pilot_cov=[]
   for start in range(0,R,batch):
    rng=np.random.default_rng(seed+100000*mi+10000*si+start);X,_=simulate(L,f,noise,rng,min(batch,R-start))
    for k,x in enumerate(X):
     j,nonneg,pc=select(x[:NPILOT]);wseed=seed+20000000+100000*mi+10000*si+start+k;rngb=np.random.default_rng(wseed);vals=[];truths=[];radii=[];failed=[]
     for data,lag in [(x[NPILOT:],j),(x[NPILOT:],oracle),(x,oracle)]:
      v=sufficient(data,lag);W=rngb.multinomial(len(data),np.full(len(data),1/len(data)),B)/len(data);truth=np.array([var+noise**2,gj[lag-1]]);nu=max(0.,-2*truth[1]/truth[0]);
      with np.errstate(divide='ignore',invalid='ignore'):
       z=two_point_bounds(v,truth,W);est=covstat(v,np.full((1,len(v)),1/len(v)))[0];gb=covstat(v,W);sc=np.maximum(np.std(gb,axis=0,ddof=1),1e-15);rad=np.quantile(np.max(np.abs((gb-est)/sc),axis=1),.95)*sc
      bad=not np.isfinite(z).all() or est[0]<=0 or est[0]+rad[0]<=0
      if bad:z=np.array([0.,0.,0.,0.,0.,est[0],est[1]])
      assert np.isfinite(z).all();vals.append(z);truths.append(nu);radii.append(rad);failed.append(bad)
     records.append(vals);lags.append(j);flags.append(nonneg);targets.append(truths);boxes.append(radii);failures.append(failed);pilot_cov.append(pc)
   z=np.array(records);truth=np.array(targets);path=ROOT/'results'/f'{mode}_{name}_noise{noise}.npz';np.savez_compressed(path,statistics=z,selected_lag=lags,pilot_all_nonnegative=flags,target_nu=truth,box_radii=boxes,method_failure=failures,pilot_covariances=pilot_cov,oracle_lag=oracle,mean=pi@f,latent_variance=var)
   rec=dict(mode=mode,name=name,noise=noise,repeats=R,bootstrap=B,elapsed_s=time.perf_counter()-t0,oracle_lag=oracle,all_nonnegative_pilot_count=sum(flags),method_failure_count=np.sum(failures,axis=0).tolist(),actual_samples=STEPS,actual_grid_span_s=(STEPS-1)*DT,nominal_record_s=1.,protocols=['pilot25_test75','oracle_test75','oracle_test100'],summaries=[])
   for q in range(3):rec['summaries'].append(dict(box_target_coverage=proportion(z[:,q,3]<=truth[:,q]+1e-12),box_positive=proportion(z[:,q,3]>1e-12),covariance_box_coverage=proportion(z[:,q,4]>.5)))
   out.append(rec);(ROOT/'results'/f'{mode}_pilot_summary.json').write_text(json.dumps(out,indent=2));print(mode,name,noise,'seconds',round(rec['elapsed_s'],3),'oracle',oracle,'nonneg',rec['all_nonnegative_pilot_count'],flush=True)
