"""PointBlend six-expert architecture with shared feature blocks, frozen component parameters."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from pfas_v07 import fit_weights
from pfas_v09 import splits
from publication_benchmark import Inputs,predict,metrics
EXPERTS=[('Ridge','boundary',{'alpha':10}),('XGB','boundary',{'n_estimators':64,'max_depth':3,'learning_rate':.05}),('Ridge','boundary',{'alpha':1}),('Ridge','boundary',{'alpha':40}),('Ridge','exact',{'alpha':10}),('XGB','exact',{'n_estimators':64,'max_depth':3,'learning_rate':.05})]
def run(data,out):
 I=Inputs(data);D=I.D;y,r=I.y,I.r;rows=[];ws=[]
 for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
  for seed in [0,19,43]:
   for fold,(tr,te) in enumerate(splits(groups,seed),1):
    I.cache.clear();inner=list(GroupKFold(3).split(D.ml[tr],groups=groups[tr]));a=np.zeros((len(tr),6));b=np.zeros((len(te),6))
    def pr(t,v,mode,name,params):
     x,z,ref=I.matrix(t,v,groups,'full',mode);return predict(name,params,x,z,y[ref],r[ref])
    for j,(name,mode,params) in enumerate(EXPERTS):
     for t,v in inner:a[v,j]=pr(tr[t],tr[v],mode,name,params)
     b[:,j]=pr(tr,te,mode,name,params)
    w=fit_weights(a,y[tr],r[tr],penalty=.5);z=a@w;p=b@w;hi=(~r[tr])&(y[tr]<=-1);cut=np.quantile(z[hi],.8,method='higher');width=np.quantile(abs(z[~r[tr]]-y[tr][~r[tr]]),.95,method='higher')
    ws.append(dict(split=split,seed=seed,fold=fold,weights=json.dumps(w.tolist())))
    for j,i in enumerate(te):rows.append(dict(split=split,seed=seed,fold=fold,row_id=D.d.row_id[i],right=r[i],observed_log=y[i],features='full',mode='mixed',model='CommonPointBlend',pred_log=p[j],cut=cut,flag=p[j]<=cut,lower_log=p[j]-width,upper_log=p[j]+width))
   print(split,seed,'done',flush=True)
 out=Path(out);out.mkdir(parents=True,exist_ok=True);p=pd.DataFrame(rows);p.to_csv(out/'common_pointblend_predictions.csv',index=False);pd.DataFrame(ws).to_csv(out/'common_pointblend_weights.csv',index=False);metrics(p).to_csv(out/'common_pointblend_metrics.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
