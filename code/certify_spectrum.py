"""Exact rational Sturm counts at the original 21 ATP grid points; optional high-precision roots."""
from pathlib import Path
import sys,json,time
import numpy as np
import sympy as sp
import mpmath as mp
ROOT=Path(__file__).resolve().parents[1]
s=sp.Symbol('s')

def exact_generator(atp):
 R=sp.Rational; a=R(str(atp));k25=R(300000);k52=R('0.24');k12=R(2);k21=R(100);k56=k61=R(100);k16=R('0.02');keq=R('4.9e11');k65=k25*k12*k56*k61/(keq*k52*k21*k16);k54=k21*(k52/k25)**2
 w={(1,2):k12*a,(2,1):k21,(2,5):k25,(5,2):k52,(5,6):k56,(6,5):100*k65,(6,1):k61,(1,6):100*k16,(4,5):k12*a,(5,4):k54,(2,3):k56,(3,2):100*k65,(3,4):k61,(4,3):100*k16}
 L=sp.zeros(6)
 for (i,j),r in w.items():L[j-1,i-1]+=r;L[i-1,i-1]-=r
 return L

def certify(atp,obs=None):
 L=exact_generator(atp);full=L.charpoly(s).as_poly();p=sp.div(full,sp.Poly(s,s))[0];deg=p.degree();sqfree=sp.gcd(p,p.diff()).degree()==0
 nreal=int(p.count_roots(-sp.oo,sp.oo));nneg=int(p.count_roots(-sp.oo,0));rec=dict(ATP_decimal=str(atp),polynomial_coefficients=[str(c) for c in p.all_coeffs()],degree=deg,simple=bool(sqfree),real_roots=nreal,negative_real_roots=nneg,all_nonstationary_real=(nreal==deg and sqfree))
 roots={}
 for prec in [80,120]:
  with mp.workdps(prec):
   # mpmath non-symmetric QR eigensolver, independent of exact Sturm counts.
   mm=mp.matrix([[mp.mpf(str(L[i,j].p))/mp.mpf(str(L[i,j].q)) for j in range(6)] for i in range(6)]);vals=mp.eig(mm,left=False,right=False);roots[str(prec)]=[[mp.nstr(mp.re(x),35),mp.nstr(mp.im(x),35)] for x in sorted(vals,key=lambda z:float(mp.re(z)))]
 rec['mp_eigenvalues']=roots
 if obs is not None:
  pi=L.nullspace()[0];pi=pi/sum(pi);f=sp.Matrix([int(i+1 in obs) for i in range(6)]);mu=(f.T*pi)[0];g=f-sp.ones(6,1)*mu;b=sp.diag(*pi)*g;v=(g.T*b)[0];A=s*sp.eye(6)-L;border=A.row_join(b).col_join(g.T.row_join(sp.zeros(1,1)));n=sp.Poly(-border.det(method='domain-ge')/v,s);common=sp.gcd(n,full);num=n.exquo(common);den=full.exquo(common);rec['observable']=obs;rec['active_numerator_coefficients']=[str(x) for x in num.all_coeffs()];rec['active_numerator_degree']=num.degree();rec['active_numerator_real_roots']=int(num.count_roots(-sp.oo,sp.oo));rec['active_denominator_degree']=den.degree();rec['complex_active_zeros_certified']=rec['active_numerator_real_roots']<num.degree();rec['active_zero_approximations']=[str(x) for x in sp.nroots(num,maxsteps=300,n=65)];coef=num.all_coeffs();deg=num.degree();hh=sp.Matrix(deg,deg,lambda i,j:coef[2*j-i+1] if 0<=2*j-i+1<=deg else 0);dets=[hh[:k,:k].det() for k in range(1,deg+1)];rec['numerator_hurwitz_determinants']=[str(x) for x in dets];rec['all_active_zeros_left_half_plane']=bool(all(x>0 for x in dets))
 return rec

if __name__=='__main__':
 out=[];scan=json.loads((ROOT/'base_code/output/kinesin_scan.json').read_text())['main']
 for old in scan:
  atp=format(old['ATP_uM'],'.17g');obs=old['phi_obs'] if old['ATP_uM']>=1000 and old['dmu_low_phase']>.01 else None
  r=certify(atp,obs);out.append(r);print(atp,r['real_roots'],r.get('complex_active_zeros_certified'),flush=True);(ROOT/'results/spectrum_exact.json').write_text(json.dumps(out,indent=2))
