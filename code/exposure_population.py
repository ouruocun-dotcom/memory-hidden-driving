"""Population targets for calibrated binary exposure measurements; noise affects uncertainty, not positive-lag means."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'base_code'))
from core.kinesin import generator,dmu_lower
from core.mori import MoriScalar
L,_=generator(316.23);M=MoriScalar(L,np.array([1.,1,0,0,0,0]));lam,a=M.corr_modes();out=[]
for dt in [.000367,.001,.003,.01,.03,.1]:
 lags=dt*np.arange(1,int(np.floor(.1/dt+1e-10))+1)
 for w in [0.,dt]:
  if w==0:r=np.real(np.exp(-np.outer(lags,lam))@a)
  else:
   x=lam*w;factor=(-np.expm1(-x))**2/x**2;r=np.real(np.exp(-np.outer(lags-w,lam))@(a*factor))
  j=int(np.argmin(r));nu=max(0.,-2*r[j]);q=np.sqrt(nu*(nu+2))
  for noise in [0.,.15,.3]:out.append(dict(dt_s=dt,exposure_s=w,noise_sd=noise,latent_mean=float(M.pi@np.array([1.,1,0,0,0,0])),latent_variance=float(M.var),model_selected_lag_s=float(lags[j]),minimum_binned_covariance_over_latent_variance=float(r[j]),population_proxy_nu=nu,population_proxy_dmu=dmu_lower(q),candidate_lags=lags.tolist(),positive_lag_noise_effect='zero in population under specified independent zero-mean noise'))
(ROOT/'results/exposure_population.json').write_text(json.dumps(out,indent=2));print('Saved 36 population targets; no finite-data coverage claimed')
