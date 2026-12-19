"""Post hoc diagnostic: separate representation and analogue descriptors in qExact."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from pfas_v06 import nbr
from pfas_v09 import splits
from publication_benchmark import Inputs,predict,metrics
VARIANTS=['native_rich_RA','native_rich_only','native_rich_commonRA','native_rich_RA_noMoA','native_rich_FP_RA']
def run(data,out):
 I=Inputs(data);D=I.D;y,r=I.y,I.r;rows=[];sel=[]
 for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
  for seed in [0,19,43]:
   for fold,(tr,te) in enumerate(splits(groups,seed),1):
    inner=list(GroupKFold(3).split(D.ml[tr],groups=groups[tr]));cache={}
    def mat(t,v,variant):
     key=(tuple(t),tuple(v),variant)
     if key in cache:return cache[key]
     ref=t[~r[t]];assert not set(groups[t])&set(groups[v]);assert not set(D.identity[t])&set(D.identity[v])
     def design(ix,leave):
      a=D.rich[ix]
      if variant=='native_rich_RA_noMoA':a=np.delete(a,np.arange(16,29),axis=1)
      if variant=='native_rich_FP_RA':a=np.c_[a,I.blocks['fp'][ix]]
      if variant!='native_rich_only':
       S=I.S if variant=='native_rich_commonRA' else D.P
       a=np.c_[a,np.array([nbr(i,ref[groups[ref]!=groups[i]] if leave else ref,S,y)[1] for i in ix])]
      return a
     a,b=design(ref,True),design(v,False);keep=np.ptp(a,axis=0)>0;cache[key]=(a[:,keep],b[:,keep],ref);return cache[key]
    for variant in VARIANTS:
     z=[];mse=[]
     for alpha in [1,10,40,100]:
      o=np.zeros(len(tr))
      for a,b in inner:
       x,xt,ref=mat(tr[a],tr[b],variant);o[b]=predict('Ridge',{'alpha':alpha},x,xt,y[ref],r[ref])
      z.append(o);mse.append(np.mean((o[~r[tr]]-y[tr][~r[tr]])**2))
     j=int(np.argmin(mse));alpha=[1,10,40,100][j];x,xt,ref=mat(tr,te,variant);p=predict('Ridge',{'alpha':alpha},x,xt,y[ref],r[ref]);o=z[j];hi=(~r[tr])&(y[tr]<=-1);cut=np.quantile(o[hi],.8,method='higher');width=np.quantile(abs(o[~r[tr]]-y[tr][~r[tr]]),.95,method='higher')
     sel.append(dict(split=split,seed=seed,fold=fold,variant=variant,alpha=alpha,inner_mse=json.dumps(mse)))
     for k,i in enumerate(te):rows.append(dict(split=split,seed=seed,fold=fold,row_id=D.d.row_id[i],right=r[i],observed_log=y[i],features='native_ablation',mode='exact',model=variant,pred_log=p[k],cut=cut,flag=p[k]<=cut,lower_log=p[k]-width,upper_log=p[k]+width))
   print(split,seed,'done',flush=True)
 out=Path(out);p=pd.DataFrame(rows);p.to_csv(out/'native_ablation_predictions.csv',index=False);pd.DataFrame(sel).to_csv(out/'native_ablation_selection.csv',index=False);metrics(p).to_csv(out/'native_ablation_metrics.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
