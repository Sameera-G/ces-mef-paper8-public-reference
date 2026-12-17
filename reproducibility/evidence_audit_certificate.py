"""Reproduce the exact CES-MEF factor-resolved evidence audit certificate.

This evaluates written equations on synthetic metadata only. It does NOT
measure error causes, clinical adequacy, treatment effectiveness, or benefits
from new clinical data. Missing inputs use neutral unavailable-metadata
factors for attribution; they do not influence fusion.

Run: python evidence_audit_certificate.py
"""
from pathlib import Path
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss

OUT = Path(__file__).parent / 'results'
FACTORS = ('missingness','quality','reliability','distribution_shift','staleness')
EPS=1e-10

def audit(c, a, q, r, o, age, p, *, alpha_o=1.0, age_rate=1.0, delta=1.0, eps=EPS):
    """Return exact, nonnegative factor and disagreement deficits."""
    c,a,q,r,o,age,p = map(lambda z: np.asarray(z,dtype=float), (c,a,q,r,o,age,p))
    assert np.all((c>=0)&(c<=1)) and np.sum(c)>0
    assert np.all((a>=0)&(a<=1)) and np.all((q>=0)&(q<=1))
    assert np.all((r>=0)&(r<=1)) and np.all((o>=0)&(o<=1))
    assert np.all(age>=0) and np.all((p>=0)&(p<=1))
    # Neutral audit factors on missing sources avoid attributing unknown quality
    # to an observation that was never acquired. Multiplication by a=0 already
    # removes the absent source from the evidence budget.
    q=np.where(a>0,q,1.0);r=np.where(a>0,r,1.0)
    o=np.where(a>0,o,0.0);age=np.where(a>0,age,0.0)
    f=np.stack((a,q,r,np.exp(-alpha_o*o),np.exp(-age_rate*age)),axis=1)
    C=np.sum(c)
    wgt=a*c*q*r*np.exp(-alpha_o*o-age_rate*age)
    ec=np.sum(wgt)/(C+eps)
    if np.sum(wgt)>eps:
        w=wgt/(np.sum(wgt)+eps)
    else:
        w=np.zeros_like(wgt)
    def H(v):
        v=np.clip(v,1e-12,1-1e-12)
        return -v*np.log(v)-(1-v)*np.log1p(-v)
    num=0.0;den=0.0
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            if a[i] and a[j] and c[i] and c[j]:
                wij=w[i]*w[j]
                js=(H((p[i]+p[j])/2)-(H(p[i])+H(p[j]))/2)/np.log(2)
                num+=wij*js;den+=wij
    conflict=num/(den+eps) if den>eps else 0.0
    ses=ec*(1-conflict)**delta
    # 3-point Gauss-Legendre on [0,1] integrates degree-four polynomials
    # exactly: each factor term uses the other four affine factors.
    roots, ws=leggauss(3); ts=(roots+1)/2; ws=ws/2
    attribution=np.zeros(f.shape[1])
    for i in range(f.shape[0]):
        for j in range(f.shape[1]):
            v=1-f[i,j]
            if v==0: continue
            other=np.delete(f[i],j)
            integral=sum(float(weight)*float(np.prod(1-t*(1-other))) for t,weight in zip(ts,ws))
            attribution[j]+=c[i]*v*integral/(C+eps)
    conflict_deficit=ec*(1-(1-conflict)**delta)
    stabilization=eps/(C+eps)
    budget=sum(attribution)+conflict_deficit+stabilization+ses
    return {'EC':ec,'K':conflict,'SES':ses,
            **{name:attribution[j] for j,name in enumerate(FACTORS)},
            'conflict_deficit':conflict_deficit,'epsilon_deficit':stabilization,
            'audit_budget':budget,
            'relative_weights':w.tolist()}

def main():
    c=[1,1,1]
    a=[1,1,1]
    q=[.92,.88,.95]
    r=[.86,.80,.90]
    o=[.05,.08,.03]
    age=[0,0,0]
    p=[.72,.68,.75]
    scenes=[('ordinary',a,q,r,o,age,p),
            ('MRI missing',[1,1,0],q,r,o,age,p),
            ('retinal degraded',a,[.92,.25,.95],r,o,age,p),
            ('conflicting retina',a,q,r,o,age,[.72,.06,.75]),
            ('shared wrong output',a,q,r,o,age,[.95,.95,.95])]
    rows=[]
    for name,aa,qq,rr,oo,tt,pp in scenes:
        d=audit(c,aa,qq,rr,oo,tt,pp)
        row={'case':name, **{k:v for k,v in d.items() if k!='relative_weights'}}
        rows.append(row)
    rng=np.random.default_rng(20261217)
    worst=0.0
    for k in range(20000):
        cc=rng.uniform(.05,1,3)
        aa=rng.integers(0,2,3)
        qq=rng.uniform(0,1,3)
        rr=rng.uniform(0,1,3)
        oo=rng.uniform(0,1,3)
        age2=rng.uniform(0,4,3)
        pp=rng.uniform(0,1,3)
        d=audit(cc,aa,qq,rr,oo,age2,pp,delta=float([0,.5,1,2][k%4]))
        worst=max(worst,abs(d['audit_budget']-1))
        assert min(d[name] for name in FACTORS)>=-1e-12
        assert 0<=d['SES']<=d['EC']<=1
    OUT.mkdir(exist_ok=True)
    with (OUT/'audit_certificate_cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Exact audit certificate checks: 20,000 / 20,000 passed')
    print('Maximum absolute budget residual:',format(worst,'.3g'))
    for row in rows:
        print('%-21s EC=%.4f SES=%.4f missing=%.4f quality=%.4f reliability=%.4f shift=%.4f age=%.4f conflict=%.4f' %
            tuple([row['case']]+[row[k] for k in ('EC','SES','missingness','quality','reliability','distribution_shift','staleness','conflict_deficit')]))

if __name__=='__main__':main()
