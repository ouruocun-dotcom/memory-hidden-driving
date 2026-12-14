"""Exploratory one-lag null controls for SM C6. Run with NumPy."""
import numpy as np
import json, math

def run(p,rate,n,seed,rng=None):
    if rng is None: rng=np.random.default_rng(seed)
    rho=math.exp(-rate*.1) if rate else 0.
    # Independent evaluation molecules, exact transition probabilities.
    # With one eligible lag the pilot cannot change the test.
    pos=joint=0
    for i in range(n):
        u=rng.random((75,10))
        x=(u<p).astype(float)
        if rate:
            for j in range(1,10):
                x[:,j]=u[:,j]<p+(x[:,j-1]-p)*rho
        v=np.stack((x.mean(1),(x[:,1:]*x[:,:-1]).mean(1),
                    (x[:,1:]+x[:,:-1]).mean(1)),axis=1)
        w=rng.multinomial(75,np.full(75,1/75),size=999)/75
        def params(a):
            m,b,e=a.T
            return np.stack((m,b-m*e+m*m),axis=-1)
        est=params(v.mean(0))
        boot=params(w@v)
        sd=np.maximum(boot.std(axis=0,ddof=1),1e-15)
        rad=sd*np.quantile(np.max(abs(boot-est)/sd,axis=1),.95)
        pos+=int(est[1]+rad[1]<0 and est[0]+rad[0]>0 and est[0]-rad[0]<1)
        joint+=int(np.all(abs(est-[p,p*(1-p)*rho])<=rad))
    return dict(p=p,rate=rate,n=n,seed=seed,positive=pos,joint=joint)

def combine(a,b):
    n=a['n']+b['n']
    pos=a['positive']+b['positive']
    joint=a['joint']+b['joint']
    z=1.95996398454
    f=pos/n
    ci=[(f+z*z/(2*n)+sign*z*math.sqrt(f*(1-f)/n+z*z/(4*n*n)))/(1+z*z/n) for sign in (-1,1)]
    return dict(n=n,positive=pos,joint=joint,wilson=ci,runs=[a,b])

if __name__=='__main__':
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'results/production_measurement_dt0.1_avg0_noise0.0.npz'
    p=float(np.load(path)['latent_mean'])
    # In the second series the two independent-frame designs share one sequential stream.
    rng=np.random.default_rng(417236)
    out=[combine(run(p,400,10000,470801),run(p,400,10000,417237)),
         combine(run(p,0,2000,470802),run(p,0,2000,417236,rng)),
         combine(run(.5,0,2000,470803),run(.5,0,2000,417236,rng))]
    print(json.dumps(out,indent=2,allow_nan=False))
