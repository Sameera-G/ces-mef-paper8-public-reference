"""Deterministic small, NumPy-only logistic baseline for the Paper 8 benchmark.

This is deliberately *not* the CES-MEF predictor and does not change frozen
Neurofusion code. It replaces a scikit-learn dependency that may be blocked
by an enforced Windows App Control policy. Training labels are used only in
the benchmark's permitted train / validation partitions.

Optimizer: damped Newton updates for standardized weighted binary logistic
loss with an L2 coefficient penalty (never penalize the intercept). No SciPy,
scikit-learn, network access, or dynamically loaded extension of its own.
"""
from __future__ import annotations
import numpy as np


def _sigmoid(z):
    z=np.clip(np.asarray(z,dtype=float),-40.0,40.0)
    return 1.0/(1.0+np.exp(-z))


class StandardizedLogistic:
    def __init__(self,C=1.0,class_weight=None,max_iter=150,tol=1e-8):
        if C<=0:raise ValueError('C must be positive')
        if class_weight not in (None,'balanced'):
            raise ValueError('only class_weight=None or balanced supported')
        self.C=float(C); self.class_weight=class_weight
        self.max_iter=int(max_iter);self.tol=float(tol)

    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=int)
        if X.ndim!=2 or len(y)!=len(X) or len(X)<4:
            raise ValueError('Expected 2D X and at least 4 labeled rows')
        if not np.all(np.isfinite(X)) or not set(np.unique(y)).issubset({0,1}):
            raise ValueError('Nonfinite features or non-binary target')
        if len(np.unique(y))<2:
            raise ValueError('Cannot fit logistic regression on a single target class')
        self.mu_=X.mean(axis=0)
        self.scale_=X.std(axis=0)
        self.scale_[self.scale_<1e-10]=1.0
        Z=(X-self.mu_)/self.scale_
        Z=np.column_stack([np.ones(len(Z)),Z])
        weights=np.ones(len(y),dtype=float)
        if self.class_weight=='balanced':
            for cls in (0,1):
                weights[y==cls]=len(y)/(2*int(np.sum(y==cls)))
        wt_sum=float(weights.sum())
        n,p=Z.shape
        penalty=1.0/(self.C*max(1,n))
        penalty_diag=np.r_[0.0,np.repeat(penalty,p-1)]
        b=np.zeros(p,dtype=float)
        prior=np.clip(np.average(y,weights=weights),1e-6,1-1e-6)
        b[0]=float(np.log(prior/(1-prior)))
        def objective(beta):
            t=Z@beta
            return float(np.sum(weights*(np.logaddexp(0,t)-y*t))/wt_sum
                         +0.5*np.sum(penalty_diag*beta*beta))
        prev=objective(b)
        for step in range(self.max_iter):
            pred=_sigmoid(Z@b)
            grad=Z.T@(weights*(pred-y))/wt_sum + penalty_diag*b
            curvature=weights*pred*(1-pred)/wt_sum
            hess=Z.T@(curvature[:,None]*Z)+np.diag(penalty_diag)
            hess+=np.eye(p)*1e-9
            try:update=np.linalg.solve(hess,grad)
            except np.linalg.LinAlgError:update=np.linalg.lstsq(hess,grad,rcond=None)[0]
            rate=1.0
            while rate>1e-7:
                cand=b-rate*update
                loss=objective(cand)
                if loss<=prev+1e-11:break
                rate*=0.5
            if rate<=1e-7:break
            b=cand
            if np.linalg.norm(rate*update)<self.tol:
                prev=loss;break
            prev=loss
        self.coef_=b
        self.training_objective_=float(prev)
        self.training_rows_=int(n)
        return self

    def predict_proba(self,X):
        if not hasattr(self,'coef_'):
            raise RuntimeError('Model has not been fitted')
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=len(self.mu_):
            raise ValueError('Invalid feature array shape')
        if not np.all(np.isfinite(X)):
            raise ValueError('Nonfinite prediction features')
        Z=np.column_stack([np.ones(len(X)),(X-self.mu_)/self.scale_])
        p=_sigmoid(Z@self.coef_)
        return np.column_stack([1-p,p])
