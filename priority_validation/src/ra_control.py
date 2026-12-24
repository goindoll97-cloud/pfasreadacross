"""Retrospective controlled similarity comparison, fixed k=5, identical folds and exact-only references."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from publication_benchmark import Inputs,predict,metrics
from pfas_v06 import nbr
from pfas_v09 import splits

def run(data,archive,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);I=Inputs(data);D=I.D;y,r=D.y,D.r;X=np.delete(D.rich,np.arange(16,29),axis=1)
 _,groups=connected_components((I.M>=.5)|(D.identity[:,None]==D.identity[None,:]),directed=False)
 archived=pd.read_csv(archive);archived=archived[(archived.split=='structure50')&(archived.model=='NoMoA')]
 rows=[];choices=[]
 for seed in (0,19,43):
  for fold,(tr,te) in enumerate(splits(groups,seed),1):
   old=archived[(archived.seed==seed)&(archived.fold==fold)].set_index('row_id').loc[D.d.row_id.iloc[te]]
   assert len(te)==len(old) and np.allclose(y[te],old.observed_log) and np.array_equal(r[te],old.right)
   assert not set(groups[tr])&set(groups[te]);assert I.M[np.ix_(tr,te)].max()<.5
   inner=list(GroupKFold(3).split(X[tr],groups=groups[tr]));
   for label,S in [('Fingerprint',I.S),('PFAS',D.P)]:
    def calc(t,v):
     ref=t[~r[t]];return np.array([nbr(i,ref,S,y)[1][0] for i in v])
    def mat(t,v):
     ref=t[~r[t]];a=np.c_[X[ref],np.array([nbr(i,ref[groups[ref]!=groups[i]],S,y)[1] for i in ref])];b=np.c_[X[v],np.array([nbr(i,ref,S,y)[1] for i in v])];return a,b,ref
    def fit(t,v,alpha):
     a,b,ref=mat(t,v);return predict('Ridge',{'alpha':alpha},a,b,y[ref],r[ref])
    for typ in ('RA','qRA'):
     cand=[None] if typ=='RA' else [1,10,40,100];zs=[];errs=[]
     for alpha in cand:
      z=np.empty(len(tr))
      for a,b in inner:z[b]=calc(tr[a],tr[b]) if alpha is None else fit(tr[a],tr[b],alpha)
      zs.append(z);errs.append(np.mean((z[~r[tr]]-y[tr][~r[tr]])**2))
     j=int(np.argmin(errs));alpha=cand[j];z=zs[j];p=calc(tr,te) if alpha is None else fit(tr,te,alpha)
     if label=='PFAS' and typ=='qRA':assert np.allclose(p,old.pred_log,rtol=0,atol=1e-10)
     cut=np.quantile(z[(~r[tr])&(y[tr]<=-1)],.8,method='higher');width=np.quantile(abs(z[~r[tr]]-y[tr][~r[tr]]),.95,method='higher')
     name=typ+'_'+label
     choices.extend(dict(seed=seed,fold=fold,model=name,alpha=a,inner_mse=e,selected=k==j) for k,(a,e) in enumerate(zip(cand,errs)))
     for k,i in enumerate(te):rows.append(dict(split='structure50',seed=seed,fold=fold,row_id=D.d.row_id.iloc[i],right=r[i],observed_log=y[i],features='ra_control',mode='exact',model=name,pred_log=p[k],cut=cut,flag=p[k]<=cut,lower_log=p[k]-width,upper_log=p[k]+width))
 p=pd.DataFrame(rows);m=metrics(p);p.to_csv(out/'predictions.csv',index=False);m.to_csv(out/'metrics_by_repeat.csv',index=False);pd.DataFrame(choices).to_csv(out/'selection.csv',index=False);s=m.groupby('model')[['rmse','mae','r2','high_mae','recall','fpr']].mean();s.to_csv(out/'metrics_mean.csv');print(s.to_string());print(m[['seed','model','rmse']].to_string(index=False))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--archive',required=True);a.add_argument('--out',required=True);v=a.parse_args();run(v.data,v.archive,v.out)
