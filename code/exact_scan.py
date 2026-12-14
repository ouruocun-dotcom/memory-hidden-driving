"""Exact mode counts and numerical ratios from unpruned rational functions."""
import json
from pathlib import Path
import numpy as np
import sympy as sp
from certify_spectrum import exact_generator,s
root=Path(__file__).resolve().parents[1]
def analyse(atp,observations):
    L=exact_generator(atp)
    pi=L.nullspace()[0]
    pi=pi/sum(pi)
    den=sp.Poly(L.charpoly(s).as_expr()/s,s)
    co=den.all_coeffs()
    assert den.degree()==5 and den.is_sqf
    def ratio(poly):
        n=poly.count_roots(-sp.oo,sp.oo)
        if n==poly.degree():return 0.
        roots=sp.nroots(poly,n=35,maxsteps=400)
        assert sum(bool(sp.im(z)) for z in roots)==poly.degree()-n
        return max(float(abs(sp.im(z)/sp.re(z))) for z in roots)
    pole=ratio(den)
    def bound(q):return float(6*np.arctanh(q/np.sqrt(3)))
    rows=[]
    for states in observations:
        f=sp.Matrix([int(j+1 in states) for j in range(6)])
        g=f-sp.ones(6,1)*f.dot(pi)
        b=sp.diag(*pi)*g
        v=g.dot(b)
        m=[];p=[]
        for k in range(5):
            m.append(g.dot(b)/v)
            b=L*b
            p.append(sum(a*x for a,x in zip(co,reversed(m))))
        num=sp.Poly.from_list(p,s)
        assert sp.gcd(num,den).degree()==0 and num.degree()==4
        rows.append(dict(states=states,pole=bound(pole),zero=bound(ratio(num)),degree=5))
    return rows
if __name__=='__main__':
    out=[]
    for row in json.loads((root/'results/comparison_scan_refined.json').read_text()):
        a=format(row['ATP'],'.17g')
        values=analyse(a,[r['states'] for r in row['all']])
        for x,y in zip(values,row['all']):x['tv']=y['tv']
        out.append(dict(ATP=a,dmu=row['dmu'],all=values))
    fits=[analyse(a,[obs]) for a,obs in [('31.62',[1,4,5,6]),('316.23',[1,2])]]
    (root/'results/exact_scan.json').write_text(json.dumps(dict(scan=out,fits=fits),indent=2,allow_nan=False))
