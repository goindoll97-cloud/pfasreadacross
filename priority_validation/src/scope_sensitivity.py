"""Scope sensitivity: retrain on motif-positive subset only; original split assignment retained."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from publication_benchmark import Inputs
from pfas_v06 import nbr
from pfas_v09 import splits
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/'results';I=Inputs(ROOT/'data/s1_model_input.csv');D=I.D;y,r=D.y,D.r;H=(~r)&(y<=-1);K=~(r&(y<-1));X=np.delete(D.rich,np.arange(16,29),axis=1);ids=D.d.row_id.to_numpy();_,g=connected_components((I.M>=.5)|(D.identity[:,None]==D.identity[None,:]),directed=False);scope=pd.read_csv(O/'scope_screen.csv').set_index('row_id').loc[ids].motif_present.to_numpy();rows=[];choices=[];cache={}
def pred(t,v,rep,alpha,w):
 key=(tuple(t),tuple(v),rep)
 if key not in cache:
  ref=t[~r[t]];S=D.P if rep=='pfas' else I.S
  def f(i,p):return X[i] if rep=='none' else np.r_[X[i],nbr(i,p,S,y)[1] if len(p) else np.zeros(8)]
  a=np.array([f(i,ref[g[ref]!=g[i]]) for i in ref]);b=np.array([f(i,ref) for i in v]);sc=StandardScaler().fit(a);cache[key]=sc.transform(a),sc.transform(b),ref
 a,b,ref=cache[key];ww=np.where(H[ref],w,1.);ww/=ww.mean();return Ridge(alpha=alpha).fit(a,y[ref],sample_weight=ww).predict(b)
for seed in (0,19,43):
 for fold,(tr0,te0) in enumerate(splits(g,seed),1):
  tr=tr0[scope[tr0]];te=te0[scope[te0]];cache.clear();inner=list(GroupKFold(3).split(X[tr],groups=g[tr]));assert not set(g[tr])&set(g[te]);assert scope[tr].all() and scope[te].all()
  for name,rep,weighted in [('qRA_PFAS_control','pfas',False),('Weighted_qRA_PFAS','pfas',True),('Weighted_qRA_fingerprint','fp',True),('Weighted_structure_only','none',True)]:
   cand=[]
   for w in ((1,2,4,8) if weighted else (1,)):
    for alpha in (1,10,40,100):
     z=np.zeros(len(tr))
     for a,b in inner:z[b]=pred(tr[a],tr[b],rep,alpha,w)
     e=np.mean((z[~r[tr]]-y[tr][~r[tr]])**2);h=np.mean((z[H[tr]]-y[tr][H[tr]])**2);cand.append((e+.5*h*weighted,alpha,w))
   j=np.argmin([c[0] for c in cand]);_,alpha,w=cand[j];p=pred(tr,te,rep,alpha,w)
   for k,(s,aa,ww) in enumerate(cand):choices.append(dict(seed=seed,fold=fold,model=name,alpha=aa,weight=ww,objective=s,selected=k==j))
   for i,pp in zip(te,p):rows.append(dict(seed=seed,fold=fold,row_id=ids[i],model=name,pred_log=pp,observed_log=y[i],right=r[i]))
p=pd.DataFrame(rows);p.to_csv(O/'scope_retrained_predictions.csv',index=False);pd.DataFrame(choices).to_csv(O/'scope_selection.csv',index=False);m=[]
for (seed,name),b in p.groupby(['seed','model']):
 assert len(b)==187 and b.row_id.nunique()==187; high=(~b.right)&(b.observed_log<=-1);known=~(b.right&(b.observed_log<-1));neg=known&~high;flag=b.pred_log<=-1;err=b.loc[~b.right,'pred_log']-b.loc[~b.right,'observed_log'];he=b.loc[high,'pred_log']-b.loc[high,'observed_log'];top=b.sort_values(['pred_log','row_id']).head(20);m.append(dict(seed=seed,model=name,rmse=np.sqrt(np.mean(err**2)),high_mae=abs(he).mean(),recall=(flag&high).sum()/high.sum(),fpr=(flag&neg).sum()/neg.sum(),ap=average_precision_score(high[known],-b.pred_log[known]),top20=((~top.right)&(top.observed_log<=-1)).sum()))
m=pd.DataFrame(m);m.to_csv(O/'scope_metrics_by_repeat.csv',index=False);m.groupby('model').mean(numeric_only=True).to_csv(O/'scope_metrics_mean.csv');print(m.groupby('model').mean(numeric_only=True).round(3))
