import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, digamma
from sklearn.metrics import roc_auc_score, brier_score_loss
rng=np.random.default_rng(20261217)
def generate(n):
 y=rng.integers(0,2,n); regime=rng.integers(0,4,n)
 a=np.ones((n,3)); q=np.ones((n,3)); a[regime==1,1:]=0; q[regime==2,1:]=.2
 p=expit((2*y[:,None]-1)*1.5+rng.normal(0,1.3,(n,3)))
 p[regime==3]=1-p[regime==3] # shared error, invisible to metadata
 w=a*q; mean=(w*p).sum(1)/w.sum(1); ec=w.mean(1)
 def H(x): return -x*np.log(x)-(1-x)*np.log1p(-x)
 num=np.zeros(n); den=np.zeros(n)
 for i,j in [(0,1),(0,2),(1,2)]:
  v=w[:,i]*w[:,j]; num+=v*(H((p[:,i]+p[:,j])/2)-(H(p[:,i])+H(p[:,j]))/2)/np.log(2); den+=v
 k=np.divide(num,den,out=np.zeros(n),where=den>0); ses=ec*(1-k)
 return y,regime,a.mean(1),mean,ec,ses
train=generate(12000); test=generate(12000)
def head(t,d,discount):
 y,g,av,p,ec,s=d; x=np.log(p/(1-p)); z=np.column_stack([np.ones(len(p)),x]); raw=np.logaddexp(0,z@t.reshape(2,2)); e=raw*(s[:,None] if discount else 1); return 1+e[:,0],1+e[:,1]
def fit(discount):
 def loss(t):
  a,b=head(t,train,discount); y=train[0]; return np.mean(digamma(a+b)-y*digamma(a)-(1-y)*digamma(b))+.001*np.sum(t*t)
 opt=minimize(loss,np.zeros(4),method='BFGS'); assert opt.success,opt.message
 return opt.x
Y,G,AV,P,EC,S=test; inadequate=np.isin(G,[1,2]); conf=np.abs(P-.5)*2
for name,v in [('confidence',conf),('availability',AV),('EC',EC),('SES',S)]: print(name,'adequacy AUC',roc_auc_score(inadequate,-v))
for name,disc in [('unscaled',False),('SES-scaled',True)]:
 t=fit(disc); a,b=head(t,test,disc); p=a/(a+b); u=2/(a+b); gate=(u<=.8)&(EC>=.6)&(AV==1); print(name,'params',t,'Brier',brier_score_loss(Y,p),'gate coverage',gate.mean(),'gate error',np.mean((p[gate]>=.5)!=Y[gate])); print('regime uncertainty',[round(u[G==i].mean(),4) for i in range(4)])
print('counts',np.bincount(G)); print('versions',np.__version__)
