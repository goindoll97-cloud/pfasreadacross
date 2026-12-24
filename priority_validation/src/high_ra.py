"""Exploratory cost-sensitive regression and distinct risk ranking. No synthetic observations.
Frozen baseline is v1.2; all new fit/selection/reference operations nested inside outer training.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import average_precision_score
from publication_benchmark import Inputs,metrics
from pfas_v06 import nbr
from pfas_v09 import splits
import json
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
I=Inputs(ROOT/'data/s1_model_input.csv');D=I.D;y,r=D.y,D.r;H=(~r)&(y<=-1);known=~(r&(y<-1));X=np.delete(D.rich,np.arange(16,29),axis=1);ids=D.d.row_id.to_numpy();_,cl=connected_components((I.M>=.5)|(D.identity[:,None]==D.identity[None,:]),directed=False)
old=pd.read_csv(ROOT/'data/baseline_predictions.csv');oi=pd.read_csv(ROOT/'data/pointblend_inner.csv');rows=[];choices=[];audit=[];risks=[];details=[]
for split,g in [('identity',D.identity),('structure50',cl)]:
 for seed in (0,19,43):
  for fold,(tr,te) in enumerate(splits(g,seed),1):
   assert not set(g[tr])&set(g[te]);assert not set(D.identity[tr])&set(D.identity[te]);assert split!='structure50' or I.M[np.ix_(tr,te)].max()<.5
   inner=list(GroupKFold(3).split(X[tr],groups=g[tr]));cache={}
   audit.append(dict(split=split,seed=seed,fold=fold,train_high=int(H[tr].sum()),test_high=int(H[te].sum()),train_high_groups=len(set(g[tr][H[tr]])),test_high_groups=len(set(g[te][H[te]])),train_n=len(tr),test_n=len(te),max_cross_morgan=I.M[np.ix_(tr,te)].max()))
   def matrices(t,v,rep,cls=False):
    key=(tuple(t),tuple(v),rep,cls)
    if key in cache:return cache[key]
    ref=t[~r[t]];a=t[known[t]] if cls else ref;S=I.S if rep=='fp' else D.P
    def f(i,pool):
     z=nbr(i,pool,S,y)[1] if len(pool) else np.zeros(8)
     if rep!='risk':return np.r_[X[i],z] if rep!='none' else X[i]
     # Independent comparisons to high and ordinary exact references. Empty set encoded with zero similarity.
     q=[]
     for mask in [H[pool],~H[pool]]:
      p=pool[mask];s=np.sort(S[i,p])[::-1][:3];q.extend([s[0],s.mean()] if len(s) else [0.,0.])
     ix=pool[np.argsort(-S[i,pool],kind='stable')[:5]];w=np.maximum(S[i,ix],1e-8);frac=np.average(H[ix],weights=w) if len(w) else 0.
     return np.r_[X[i],z,q,q[0]-q[2],frac]
    a0=np.array([f(i,ref[g[ref]!=g[i]]) for i in a]);b=np.array([f(i,ref) for i in v]);sc=StandardScaler().fit(a0);res=(sc.transform(a0),sc.transform(b),a);cache[key]=res;return res
   def pred(t,v,rep,alpha,w):
    a,b,ref=matrices(t,v,rep);ww=np.where(H[ref],w,1.);ww/=ww.mean();return Ridge(alpha=alpha).fit(a,y[ref],sample_weight=ww).predict(b)
   def cls_pred(t,v,rep,C):
    a,b,ref=matrices(t,v,rep,True);assert len(np.unique(H[ref]))==2
    return -LogisticRegression(C=C,class_weight='balanced',max_iter=2000).fit(a,H[ref]).decision_function(b)
   def errors(z):
    mse=np.mean((z[~r[tr]]-y[tr][~r[tr]])**2);hmse=np.mean((z[H[tr]]-y[tr][H[tr]])**2);return mse,hmse
   def record(name,z,p):
    cut=np.quantile(z[H[tr]],.8,method='higher');width=np.quantile(abs(z[~r[tr]]-y[tr][~r[tr]]),.95,method='higher')
    for k,i in enumerate(te):rows.append(dict(split=split,seed=seed,fold=fold,row_id=ids[i],right=r[i],observed_log=y[i],features='high_ra',mode='exact',model=name,pred_log=p[k],cut=cut,flag=p[k]<=cut,lower_log=p[k]-width,upper_log=p[k]+width))
   def train(name,rep,ws,trade):
    cand=[]
    for w in ws:
     for alpha in (1,10,40,100):
      z=np.zeros(len(tr))
      for a,b in inner:z[b]=pred(tr[a],tr[b],rep,alpha,w)
      e,h=errors(z);cand.append((e+trade*h,alpha,w,z,e,h))
    j=int(np.argmin([c[0] for c in cand]));_,alpha,w,z,e,h=cand[j];p=pred(tr,te,rep,alpha,w)
    for k,(s,aa,ww,zz,ee,hh) in enumerate(cand):choices.append(dict(split=split,seed=seed,fold=fold,model=name,alpha=aa,weight=ww,inner_mse=ee,inner_high_mse=hh,objective=s,selected=k==j))
    record(name,z,p);return z,p
   z0,p0=train('qRA_PFAS_control','pfas',[1],0)
   base=old[(old.split==split)&(old.seed==seed)&(old.fold==fold)&(old.model=='NoMoA')].set_index('row_id').loc[ids[te]]
   assert np.allclose(p0,base.pred_log,atol=1e-10,rtol=0)
   train('Weighted_structure_only','none',[1,2,4,8],.5)
   train('Weighted_qRA_fingerprint','fp',[1,2,4,8],.5)
   train('Weighted_qRA_PFAS','pfas',[1,2,4,8],.5)
   train('RiskRA_unweighted','risk',[1],0)
   z1,p1=train('RiskRA_weighted','risk',[1,2,4,8],.5)
   # Frozen PointBlend internal selected predictions: selection only on outer train.
   ob=old[(old.split==split)&(old.seed==seed)&(old.fold==fold)&(old.model=='NoMoA_PointBlend')].set_index('row_id').loc[ids[te]];ib=oi[(oi.split==split)&(oi.seed==seed)&(oi.fold==fold)].set_index('row_id').loc[ids[tr]];zb=ib.pred_log.to_numpy();pb=ob.pred_log.to_numpy();assert np.allclose(ib.observed_log,y[tr]);assert np.allclose(ob.observed_log,y[te]);base_mse,_=errors(zb)
   # Inner RMSE noninferiority tolerance 5%, not guarantee on external fold.
   cs=[]
   for a in (0,.25,.5,.75,1):
    z=(1-a)*zb+a*z1;e,h=errors(z);cs.append((e+.5*h,a,e,h,e<=1.05**2*base_mse+1e-12))
   s,a,e,h,ok=min((c for c in cs if c[-1]),key=lambda c:c[0]);record('PointBlend_RiskRA', (1-a)*zb+a*z1,(1-a)*pb+a*p1)
   for c in cs:choices.append(dict(split=split,seed=seed,fold=fold,model='PointBlend_RiskRA',alpha=np.nan,weight=c[1],inner_mse=c[2],inner_high_mse=c[3],objective=c[0],selected=c[1]==a,eligible=c[-1]))
   # Classification is a distinct output, not an EC50 estimate. Confirmed-negative censored samples included.
   for rep in ('none','risk'):
    cs=[]
    for C in (.01,.1,1,10):
     z=np.zeros(len(tr))
     for a,b in inner:z[b]=cls_pred(tr[a],tr[b],rep,C)
     ap=average_precision_score(H[tr][known[tr]],-z[known[tr]]);cs.append((ap,C,z))
    j=int(np.argmax([c[0] for c in cs]));ap,C,z=cs[j];p=cls_pred(tr,te,rep,C);cut=np.quantile(z[H[tr]],.8,method='higher');name='RiskClassifier_'+rep
    for k,(score,c,zz) in enumerate(cs):choices.append(dict(split=split,seed=seed,fold=fold,model=name,alpha=c,weight=np.nan,objective=score,selected=k==j))
    for k,i in enumerate(te):risks.append(dict(split=split,seed=seed,fold=fold,row_id=ids[i],model=name,known=known[i],high=H[i],score=-p[k],flag=p[k]<=cut))
   print(split,seed,fold,'done',flush=True)
new=pd.DataFrame(rows);allp=pd.concat([new,old[old.model!='NoMoA']],ignore_index=True);m=metrics(allp);p=allp.copy();extra=[]
for key,b in p.groupby(['split','seed','model']):
 k=b[~(b.right&(b.observed_log<-1))];h=k[(~k.right)&(k.observed_log<=-1)];n=k.drop(h.index);a=b[~b.right];extra.append(dict(zip(['split','seed','model'],key),high_rmse=np.sqrt(np.mean((h.pred_log-h.observed_log)**2)),high_bias=(h.pred_log-h.observed_log).mean(),literal_recall=(h.pred_log<=-1).mean(),literal_fpr=(n.pred_log<=-1).mean(),nonhigh_point_mae=abs(a[a.observed_log>-1].pred_log-a[a.observed_log>-1].observed_log).mean()))
m=m.merge(pd.DataFrame(extra),on=['split','seed','model']);m.to_csv(OUT/'metrics_by_repeat.csv',index=False);m.groupby(['split','model']).mean(numeric_only=True).to_csv(OUT/'metrics_mean.csv');allp.to_csv(OUT/'predictions.csv',index=False);pd.DataFrame(choices).to_csv(OUT/'selection.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'fold_audit.csv',index=False)
rr=pd.DataFrame(risks);rr.to_csv(OUT/'risk_predictions.csv',index=False);rc=[]
for key,b in rr.groupby(['split','seed','model']):
 k=b[b.known];h=k[k.high];n=k[~k.high];rc.append(dict(zip(['split','seed','model'],key),ap=average_precision_score(k.high,k.score),recall=h.flag.mean(),fpr=n.flag.mean(),top20=int(b.sort_values(['score','row_id'],ascending=[False,True]).head(20).high.sum())))
rc=pd.DataFrame(rc);rc.to_csv(OUT/'risk_metrics_by_repeat.csv',index=False);rc.groupby(['split','model']).mean(numeric_only=True).to_csv(OUT/'risk_metrics_mean.csv')
# Structural distribution of rare examples; no outcomes used in splitting.
pd.DataFrame(dict(row_id=ids,group=cl,high=H,right=r,observed_log=y)).to_csv(OUT/'group_inventory.csv',index=False)
print(m.groupby(['split','model'])[['rmse','high_mae','high_bias','recall','fpr','literal_recall','ap','top20']].mean().round(3).to_string());print(rc.groupby(['split','model']).mean(numeric_only=True).round(3).to_string());print('high groups',len(set(cl[H])),pd.Series(cl[H]).value_counts().to_dict())
