"""Independent Python event integration and exact moment checks for the C exposure sampler."""
from pathlib import Path
import sys,json,math,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from exposure_calibration import sample,truth,RATES,PCDF,JCDF,F,MU,VAR,lower_from_box
MASK=(1<<64)-1

def mix(z):
 z=((z^(z>>30))*0xbf58476d1ce4e5b9)&MASK;z=((z^(z>>27))*0x94d049bb133111eb)&MASK;return z^(z>>31)
def reference(i,dt,average,seed,T):
 state=mix(seed^mix((i+0xa0761d6478bd642f)&MASK))
 def u():
  nonlocal state
  state=(state+0x9e3779b97f4a7c15)&MASK;return ((mix(state)>>11)+.5)*2**-53
 s=int(np.searchsorted(PCDF,u()));clock=0.;nxt=-math.log(u())/RATES[s];out=[]
 for k in range(round(T/dt)):
  edge=(k+1)*dt if average else k*dt;area=0.
  while nxt<edge:
   area+=F[s]*(nxt-clock);clock=nxt;s=min(int(np.searchsorted(JCDF[s],u())),5);nxt=clock-math.log(u())/RATES[s]
  area+=F[s]*(edge-clock);clock=edge;out.append(area/dt if average else F[s])
 return np.array(out)
errors=[]
for dt in [.001,.01,.1]:
 for avg in [False,True]:
  c=sample(4,dt,avg,2026120808001,T=.2)
  for i in range(4):errors.append(float(np.max(abs(c[i]-reference(i,dt,avg,2026120808001,.2)))))
assert max(errors)<1e-11
fine=sample(10,.001,True,2026120808002);coarse=sample(10,.01,True,2026120808002);agg=fine.reshape(10,100,10).mean(2);aggerr=float(np.max(abs(agg-coarse)));assert aggerr<1e-11
checks=[]
for dt,avg,j in [(.001,True,7),(.01,True,2),(.1,True,1),(.001,False,7)]:
 y=sample(10000,dt,avg,2026120808003+len(checks));assert y.min()>-1e-12 and y.max()<1+1e-12;mu=y.mean(1);prod=((y[:,:-j]-MU)*(y[:,j:]-MU)).mean(1);cv,vb=truth(dt,avg,[j]);empvar=((y-MU)**2).mean(1);zs=[]
 for stat,target in [(mu,MU),(prod,cv[0]),(empvar,vb)]:zs.append(float((stat.mean()-target)/(stat.std(ddof=1)/np.sqrt(len(stat)))))
 assert max(abs(np.array(zs)))<5
 checks.append(dict(dt=dt,exposure=dt if avg else 0.,j=j,molecules=10000,z_mean=zs[0],z_covariance=zs[1],z_variance=zs[2]))
# Numerator/denominator bound checked on a parameter rectangle including the true point.
est=np.array([.7,-.02]);rad=np.array([.1,.005]);lo,vmax,fail=lower_from_box(est,rad);assert not fail
for m in np.linspace(.6,.8,100):
 for cv in np.linspace(-.025,-.015,100):assert lo<=2*max(0.,-cv)/(m*(1-m))+1e-12
print('PASS: Python/C event integration, bin aggregation, exact population moments, conservative rectangle formula')
