"""Known 0/1 latent levels; exact CTMC exposure integration, independent pilot/test, joint mean/covariance box."""
from pathlib import Path
import sys,json,time,ctypes,subprocess,argparse,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'base_code'))
from core.kinesin import generator,dmu_lower
from core.mori import MoriScalar,stationary
from core.stats import proportion
L,_=generator(316.23);F=np.array([1.,1,0,0,0,0]);PI=stationary(L);MU=float(PI@F);M=MoriScalar(L,F);LAM,AMP=M.corr_modes();VAR=M.var
RATES=np.ascontiguousarray(-L.diagonal());J=L.copy();np.fill_diagonal(J,0);J/=RATES;JCDF=np.ascontiguousarray(J.cumsum(0).T);PCDF=np.ascontiguousarray(PI.cumsum())
SRC=ROOT/'code/exposure_sampler.c'
_build=tempfile.TemporaryDirectory()
LIBPATH=Path(_build.name)/('exposure.dylib' if sys.platform=='darwin' else 'exposure.so')
cmd=['cc','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared']
def compile_sampler():
    flags=[[]]
    if sys.platform=='darwin':
        sdk=Path(subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip())
        flags.extend(['-isysroot',str(p)] for p in sorted(sdk.parent.glob('MacOSX[0-9]*.sdk'),reverse=True))
    for extra in flags:
        result=subprocess.run(cmd+extra+[str(SRC),'-o',str(LIBPATH),'-lm'],capture_output=True,text=True)
        if result.returncode==0:
            return
    raise RuntimeError(result.stderr)
compile_sampler()
lib=ctypes.CDLL(str(LIBPATH));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');lib.sample.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_uint64,ptr,ptr,ptr,ptr,ptr];lib.sample.restype=None

def sample(count,dt,average,seed,T=1.,start_index=0):
 steps=int(round(T/dt));out=np.empty((count,steps));lib.sample(count,start_index,steps,dt,int(average),seed,PCDF,RATES,JCDF,F,out);return out

def truth(dt,average,lags):
 t=dt*np.asarray(lags)
 if not average:cv=VAR*np.real(np.exp(-np.outer(t,LAM))@AMP);vb=VAR
 else:
  x=LAM*dt;factor=(-np.expm1(-x))**2/x**2;cv=VAR*np.real(np.exp(-np.outer(t-dt,LAM))@(AMP*factor));vb=VAR*np.real(np.sum(AMP*2*(np.expm1(-x)+x)/x**2))
 return cv,float(vb)

def sufficient(x,j):return np.column_stack([x.mean(1),(x[:,:-j]*x[:,j:]).mean(1),(x[:,:-j]+x[:,j:]).mean(1)])
def parameter(v,w):
 a=w@v;mu=a[...,0];return np.column_stack([mu,a[...,1]-mu*a[...,2]+mu*mu])
def lower_from_box(est,rad):
 low=max(0.,est[0]-rad[0]);high=min(1.,est[0]+rad[0]);upper_cov=est[1]+rad[1]
 if low>high or not np.isfinite(est).all() or not np.isfinite(rad).all():return 0.,float('nan'),True
 m=np.clip(.5,low,high);vmax=m*(1-m)
 if vmax<=0:return 0.,vmax,True
 return float(2*max(0.,-upper_cov)/vmax),float(vmax),False

def interval(v,W):
 est=parameter(v,np.full((1,len(v)),1/len(v)))[0];boot=parameter(v,W);sc=np.maximum(boot.std(0,ddof=1),1e-15);crit=np.quantile(np.max(abs((boot-est)/sc),axis=1),.95);rad=crit*sc;nu,vmax,failed=lower_from_box(est,rad);return nu,est,rad,vmax,failed

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--production',action='store_true');ap.add_argument('--repeats',type=int);a=ap.parse_args();R=a.repeats or (1000 if a.production else 4);B=999 if a.production else 99;mode='production' if a.production else 'engineering';base_seed=2026120801000 if a.production else 2026120809000;summary=[]
 for di,dt in enumerate([.001,.01,.1]):
  lags=np.arange(1,min(int(np.floor(.1/dt+1e-10)),int(round(1/dt))-1)+1)
  for average in [False,True]:
   cvs,vb=truth(dt,average,lags)
   for si,noise in enumerate([0.,.3]):
    start=time.perf_counter();seed=base_seed+10000000*di+1000000*int(average)+100000*si;rows=[];selected=[];pilot_positive=[];pilotcov=[];targets=[];nuc=[];means=[]
    for batch_start in range(0,R,20):
     nr=min(20,R-batch_start);Y=sample(nr*100,dt,average,seed,start_index=batch_start*100).reshape(nr,100,-1);rng=np.random.default_rng(seed+50000000+batch_start)
     if noise:Y+=noise*rng.normal(size=Y.shape)
     for k,y in enumerate(Y):
      pilot=y[:25];mu=pilot.mean();pc=np.array([np.mean((pilot[:,:-j]-mu)*(pilot[:,j:]-mu)) for j in lags]);ix=int(np.argmin(pc));j=int(lags[ix]);v=sufficient(y[25:],j);brng=np.random.default_rng(seed+100000000+batch_start+k);W=brng.multinomial(75,np.full(75,1/75),B)/75
      nu,est,rad,vmax,failed=interval(v,W);target=2*max(0.,-cvs[ix])/VAR;covered=bool(np.all(abs(est-np.array([MU,cvs[ix]]))<=rad));rows.append([nu,*est,*rad,vmax,float(covered),float(failed)]);selected.append(j);pilot_positive.append(bool(np.min(pc)>=0));pilotcov.append(pc);targets.append(target);nuc.append(cvs[ix]);means.append(v)
    arr=np.array(rows);prefix=f'{mode}_measurement_dt{dt}_avg{int(average)}_noise{noise}';np.savez_compressed(ROOT/'results'/f'{prefix}.npz',statistics=arr,selected_lag=selected,pilot_all_nonnegative=pilot_positive,pilot_covariances=pilotcov,target_proxy_nu=targets,true_covariance=nuc,latent_mean=MU,latent_variance=VAR,test_sufficient=np.array(means),seed=seed)
    vals=arr[:,0];bounds=np.array([dmu_lower(np.sqrt(x*(x+2))) for x in vals]);rec=dict(mode=mode,dt=dt,exposure=dt if average else 0.,noise=noise,repeats=R,bootstrap=B,seed=seed,elapsed_s=time.perf_counter()-start,mean=MU,latent_variance=VAR,binned_variance=vb,nominal_total_molecule_s=100.,pilot_molecules=25,test_molecules=75,lag_candidates=lags.tolist(),positive=proportion(vals>1e-12),proxy_target_coverage=proportion(vals<=np.array(targets)+1e-12),joint_box_coverage=proportion(arr[:,6]>.5),method_failures=int(arr[:,7].sum()),dmu_quantiles=np.quantile(bounds,[.1,.5,.9]).tolist(),oracle_population_proxy_nu=float(2*max(0.,-min(cvs))/VAR),npz=prefix+'.npz');summary.append(rec);(ROOT/'results'/f'{mode}_measurement_summary.json').write_text(json.dumps(summary,indent=2));print(mode,dt,average,noise,'seconds',round(rec['elapsed_s'],2),'positive',rec['positive']['rate'],'coverage',rec['proxy_target_coverage']['rate'],flush=True)
