"""SM A1.1 and C2: exact rational root isolation and residue enclosures.
Run python -B code/readout_check.py. No simulated trajectories are used.
"""
import json
from pathlib import Path
import sympy as sp
from certify_spectrum import exact_generator, s

def correlation(L, states):
    n = L.rows
    pi = L.nullspace()[0]
    pi /= sum(pi)
    f = sp.Matrix([int(j+1 in states) for j in range(n)])
    u = f - sp.ones(n,1)*f.dot(pi)
    b = sp.diag(*pi)*u
    A = sp.eye(n)*s-L
    border = A.row_join(b).col_join(u.T.row_join(sp.zeros(1)))
    ratio = sp.cancel(-border.det(method='domain-ge')/(u.dot(b)*A.det(method='domain-ge')))
    return [sp.Poly(t,s) for t in ratio.as_numer_denom()]

def mul(a,b):
    v = [x*y for x in a for y in b]
    return min(v),max(v)

def horner(p,x):
    y = (0,0)
    for c in p.all_coeffs():
        y = tuple(t+c for t in mul(y,x))
    return y

def check(L, states, complex_pair):
    P,Q = correlation(L,states)
    poles = Q.intervals(eps=sp.Rational(1,10**28))
    assert len(poles)==Q.degree()==L.rows-1
    assert all(mult==1 and h<0 for (l,h),mult in poles)
    real = len(P.intervals(eps=sp.Rational(1,10**18)))
    assert sp.gcd(P,P.diff()).degree()==0
    assert P.degree()-real == (2 if complex_pair else 0)
    data = dict(states=states,real_poles=len(poles),real_zeros=real,
                zeros=[str(x) for x in sp.nroots(P,n=40,maxsteps=500)])
    if complex_pair:
        acc=(0,0)
        data['prefix_intervals']=[]
        for x,_ in reversed(poles):
            d=horner(Q.diff(),x)
            assert d[0]*d[1]>0
            term=mul(mul((-x[1],-x[0]),horner(P,x)),(1/d[1],1/d[0]))
            acc=tuple(a+b for a,b in zip(acc,term))
            assert acc[0]>0
            # Outward decimal rounding of rational endpoints
            data['prefix_intervals'].append([str(sp.floor(acc[0]*10**8))+'/100000000',
                                             str(sp.ceiling(acc[1]*10**8))+'/100000000'])
    return data

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    atp='3162.2776601683795'
    L=exact_generator(atp)
    four=sp.Matrix([[-18,19,9,12],[2,-41,8,10],[12,14,-34,5],[4,8,17,-27]])
    result={'four':check(four,[1],True),'ATP_uM':atp,
            'fixed':check(L,[1,2],False),'contrast':check(L,[1,2,3],True)}
    row=next(r for r in json.loads((root/'results/comparison_scan_refined.json').read_text())
             if float(atp)==r['ATP'])
    for label in ['fixed','contrast']:
        item=result[label]
        a=next(t for t in row['all'] if t['states']==item['states'])
        item['archived_grid_TV_bound']=a['tv']
        q=max(abs(sp.im(z)/sp.re(z)) for z in map(sp.sympify,item['zeros']))
        item['zero_bound_kBT']=float(6*sp.atanh(q/sp.sqrt(3)))
        assert abs(item['zero_bound_kBT']-a['zero'])<1e-8
    print(json.dumps(result,indent=2))
