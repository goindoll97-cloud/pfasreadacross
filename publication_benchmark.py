"""Controlled grouped nested comparison. Requires v1.0 sources on PYTHONPATH."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from rdkit import Chem,DataStructs
from rdkit.Chem import Descriptors,rdMolDescriptors
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import average_precision_score,r2_score
import xgboost as xgb
from pfas_v02 import features
from pfas_v07 import Data,fit_weights
from pfas_v06 import nbr
from pfas_v09 import splits
GRID={'Ridge':[dict(alpha=a) for a in [1,10,40,100]],'RF':[dict(n_estimators=64,max_depth=d,min_samples_leaf=l,max_features=f) for d,l,f in [(5,2,.2),(None,1,.2),(None,3,.5),(8,1,.5)]],'SVR':[dict(C=c,gamma=g,epsilon=.1) for c,g in [(1,'scale'),(5,'scale'),(20,'scale'),(5,.001)]],'XGB':[dict(n_estimators=n,max_depth=d,learning_rate=.05) for n,d in [(64,2),(64,3),(128,2),(128,3)]],'AFT':[dict(n_estimators=n,max_depth=d,learning_rate=.05,scale=s) for n,d,s in [(64,2,1.),(64,3,1.),(128,2,.5),(128,2,2.)]]}
SETS={'full':('fp','phys','pfas','moa','ra'),'fp_only':('fp',),'no_phys':('fp','pfas','moa','ra'),'no_pfas':('fp','phys','moa','ra'),'no_moa':('fp','phys','pfas','ra'),'no_ra':('fp','phys','pfas','moa')}
class Inputs:
 def __init__(self,path):
  D=self.D=Data(path);self.y=D.y;self.r=D.r;f=[features(s) for s in D.d.smiles];ms=[Chem.MolFromSmiles(s) for s in D.d.smiles]
  self.M=np.array([DataStructs.BulkTanimotoSimilarity(a[1],[b[1] for b in f]) for a in f]);self.K=np.array([DataStructs.BulkTanimotoSimilarity(a[2],[b[2] for b in f]) for a in f]);self.S=(self.M+self.K)/2
  self.blocks={'fp':np.array([list(a[1])+list(a[2]) for a in f],float),'phys':np.array([[Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m),Descriptors.NumRotatableBonds(m),Chem.GetFormalCharge(m),len(Chem.GetMolFrags(m))] for m in ms]),'pfas':np.c_[D.A[:,1:3],D.A[:,7:17],D.A[:,-3:]],'moa':D.A[:,17:-3]};self.cache={}
 def matrix(self,tr,te,groups,fs,mode):
  ref=tr[~self.r[tr]] if mode=='exact' else tr
  assert not set(groups[tr])&set(groups[te]) and not set(self.D.identity[tr])&set(self.D.identity[te]);key=(tuple(ref),tuple(te),fs)
  if key in self.cache:return self.cache[key]
  def mat(rows,leave):
   vals=[self.blocks[k][rows] for k in SETS[fs] if k!='ra']
   if 'ra' in SETS[fs]:vals.append(np.array([nbr(i,ref[groups[ref]!=groups[i]] if leave else ref,self.S,self.y,5)[1] for i in rows]))
   return np.column_stack(vals)
  a,b=mat(ref,True),mat(te,False);keep=np.ptp(a,axis=0)>0;result=(a[:,keep],b[:,keep],ref);self.cache[key]=result;return result

def predict(name,params,a,b,y,r):
 if name=='Ridge':model=make_pipeline(StandardScaler(),Ridge(**params))
 elif name=='SVR':model=make_pipeline(StandardScaler(),SVR(**params))
 elif name=='RF':model=RandomForestRegressor(**params,n_jobs=1,random_state=42)
 else:
  p=dict(params);n=p.pop('n_estimators');scale=p.pop('scale',1.);p.update(subsample=.85,colsample_bytree=.7,reg_lambda=2,seed=42,nthread=1,tree_method='hist');d=xgb.DMatrix(a,label=y,nthread=1);t=xgb.DMatrix(b,nthread=1)
  if name=='AFT':
   d.set_float_info('label_lower_bound',10**y);d.set_float_info('label_upper_bound',np.where(r,np.inf,10**y));p.update(objective='survival:aft',aft_loss_distribution='normal',aft_loss_distribution_scale=scale*np.log(10));return xgb.train(p,d,num_boost_round=n).predict(t,output_margin=True)/np.log(10)
  p['objective']='reg:squarederror';return xgb.train(p,d,num_boost_round=n).predict(t)
 return model.fit(a,y).predict(b)
def tune(I,tr,te,groups,inner,fs,mode,name):
 y,r=I.y,I.r;pred=[];errors=[]
 for params in GRID[name]:
  z=np.zeros(len(tr))
  for a,b in inner:
   x,xt,ref=I.matrix(tr[a],tr[b],groups,fs,mode);z[b]=predict(name,params,x,xt,y[ref],r[ref])
  assert np.isfinite(z).all();pred.append(z);errors.append(np.mean((z[~r[tr]]-y[tr][~r[tr]])**2))
 j=int(np.argmin(errors));x,xt,ref=I.matrix(tr,te,groups,fs,mode);p=predict(name,GRID[name][j],x,xt,y[ref],r[ref]);return pred[j],p,GRID[name][j],errors

def ra(I,tr,te,inner,mode,name):
 S=I.M if name=='Morgan' else I.K if name=='MACCS' else I.S
 def calc(a,b,k,power):
  ref=a[~I.r[a]] if mode=='exact' else a;res=[]
  for i in b:
   ix=ref[np.argsort(-S[i,ref],kind='stable')[:k]];res.append(np.average(I.y[ix],weights=np.maximum(S[i,ix],1e-8)**power))
  return np.array(res)
 candidates=[(k,p) for k in (3,10) for p in ((0,2) if name!='GenRA_like' else (1,2))];vals=[];err=[]
 for k,p in candidates:
  z=np.zeros(len(tr))
  for a,b in inner:z[b]=calc(tr[a],tr[b],k,p)
  vals.append(z);err.append(np.mean((z[~I.r[tr]]-I.y[tr][~I.r[tr]])**2))
 j=int(np.argmin(err));return vals[j],calc(tr,te,*candidates[j]),candidates[j],err

def run(data,out,split,seed,ablation=True):
 I=Inputs(data);D=I.D;y,r=I.y,I.r;groups=D.identity if split=='identity' else D.mech;rows=[];choices=[];audit=[];out=Path(out);out.mkdir(parents=True,exist_ok=True)
 for fold,(tr,te) in enumerate(splits(groups,seed),1):
  inner=list(GroupKFold(3).split(D.ml[tr],groups=groups[tr]));assert not set(groups[tr])&set(groups[te]);assert not set(D.identity[tr])&set(D.identity[te]);I.cache.clear();audit.append(dict(split=split,seed=seed,fold=fold,train_n=len(tr),test_n=len(te),train_exact=int((~r[tr]).sum()),test_exact=int((~r[te]).sum()),group_overlap=0,identity_overlap=0))
  def record(fs,mode,name,z,p,params,errors):
   high=(~r[tr])&(y[tr]<=-1);cut=np.quantile(z[high],.8,method='higher');width=np.quantile(abs(z[~r[tr]]-y[tr][~r[tr]]),.95,method='higher')
   for j,i in enumerate(te):rows.append(dict(split=split,seed=seed,fold=fold,row_id=D.d.row_id[i],right=r[i],observed_log=y[i],features=fs,mode=mode,model=name,pred_log=p[j],cut=cut,flag=p[j]<=cut,lower_log=p[j]-width,upper_log=p[j]+width))
   choices.append(dict(split=split,seed=seed,fold=fold,features=fs,mode=mode,model=name,params=json.dumps(params),inner_mse=json.dumps(errors)))
  for mode in ['exact','boundary']:
   preds={}
   for name in ['Ridge','RF','SVR','XGB']+(['AFT'] if mode=='boundary' else []):
    z,p,j,e=tune(I,tr,te,groups,inner,'full',mode,name);record('full','censored' if name=='AFT' else mode,name,z,p,j,e);preds[name]=(z,p)
   a=np.column_stack([preds[n][0] for n in ('Ridge','XGB')]);b=np.column_stack([preds[n][1] for n in ('Ridge','XGB')]);w=fit_weights(a,y[tr],r[tr],penalty=.5);record('full',mode,'CommonBlend',a@w,b@w,{'Ridge':float(w[0]),'XGB':float(w[1])},[])
   for name in ['Morgan','MACCS','GenRA_like']:
    z,p,j,e=ra(I,tr,te,inner,mode,name);record('native_similarity',mode,name,z,p,j,e)
  if ablation:
   for fs in SETS:
    if fs=='full':continue
    for name in ['Ridge','XGB','SVR']:
     z,p,j,e=tune(I,tr,te,groups,inner,fs,'exact',name);record(fs,'exact',name,z,p,j,e)
  print(split,seed,fold,'done',flush=True)
  for n,v in [('predictions',rows),('selection',choices),('audit',audit)]:pd.DataFrame(v).to_csv(out/(n+'.csv'),index=False)
def metrics(p):
 m=[]
 for key,a in p.groupby(['split','seed','features','mode','model']):
  assert len(a)==204 and a.row_id.nunique()==204,key
  e=a[~a.right];h=e[e.observed_log<=-1];err=e.pred_log-e.observed_log;k=a[~(a.right&(a.observed_log<-1))];pos=(~k.right)&(k.observed_log<=-1);rank=a.sort_values(['pred_log','row_id']).head(20)
  m.append(dict(zip(['split','seed','features','mode','model'],key),n=len(a),exact_n=len(e),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),r2=r2_score(e.observed_log,e.pred_log),high_mae=abs(h.pred_log-h.observed_log).mean(),high_underestimate=(h.pred_log>h.observed_log).mean(),right_violation=(a[a.right].pred_log<a[a.right].observed_log).mean(),ap=average_precision_score(pos,-k.pred_log),recall=k.loc[pos,'flag'].mean(),fpr=k.loc[~pos,'flag'].mean(),top20=int(((~rank.right)&(rank.observed_log<=-1)).sum()),top20_unknown=int((rank.right&(rank.observed_log<-1)).sum()),interval_coverage=((e.observed_log>=e.lower_log)&(e.observed_log<=e.upper_log)).mean() if e.lower_log.notna().all() else np.nan))
 return pd.DataFrame(m)
def aggregate(root,prior=None):
 root=Path(root);dirs=[d for d in sorted(root.iterdir()) if d.is_dir() and (d/'audit.csv').is_file() and len(pd.read_csv(d/'audit.csv'))==3]
 def load(n):return pd.concat([pd.read_csv(d/(n+'.csv')) for d in dirs],ignore_index=True)
 p=load('predictions');a=load('audit');s=load('selection');assert (a[['group_overlap','identity_overlap']]==0).all().all()
 if prior:
  old=pd.read_csv(prior);old=old[old.model.isin(['PointBlend','qExact'])].copy();old=old.merge(a[['split','seed','fold']],on=['split','seed','fold']);old['features']='native_v09';old['mode']=np.where(old.model=='qExact','exact','mixed');old['model']='Frozen_'+old.model;keys=['split','seed','fold','row_id'];check=p[keys+['observed_log','right']].drop_duplicates().merge(old[keys+['observed_log','right']].drop_duplicates(),on=keys,suffixes=('_new','_old'),how='outer',indicator=True);assert (check._merge=='both').all() and np.allclose(check.observed_log_new,check.observed_log_old) and (check.right_new==check.right_old).all();p=pd.concat([p,old[p.columns.intersection(old.columns)]],ignore_index=True)
 if (root/'common_pointblend_predictions.csv').is_file():
  c=pd.read_csv(root/'common_pointblend_predictions.csv');keys=['split','seed','fold','row_id'];check=p[keys+['observed_log','right']].drop_duplicates().merge(c[keys+['observed_log','right']].drop_duplicates(),on=keys,suffixes=('_new','_old'),how='outer',indicator=True);assert (check._merge=='both').all() and np.allclose(check.observed_log_new,check.observed_log_old) and (check.right_new==check.right_old).all();p=pd.concat([p,c],ignore_index=True)
 m=metrics(p);p.to_csv(root/'predictions_all.csv',index=False);a.to_csv(root/'audit_all.csv',index=False);s.to_csv(root/'selection_all.csv',index=False);m.to_csv(root/'metrics_by_repeat.csv',index=False);v=['mae','rmse','r2','high_mae','high_underestimate','right_violation','ap','recall','fpr','top20','top20_unknown','interval_coverage'];m.groupby(['split','features','mode','model'])[v].agg(['mean','std','min','max']).to_csv(root/'metrics_summary.csv');print(m.groupby(['split','features','mode','model'])[['rmse','high_mae','recall','fpr','top20']].mean().round(3).to_string())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--out',required=True);p.add_argument('--split',choices=['identity','mechanism']);p.add_argument('--seed',type=int,default=0);p.add_argument('--no-ablation',action='store_true');p.add_argument('--aggregate',action='store_true');p.add_argument('--prior');a=p.parse_args();aggregate(a.out,a.prior) if a.aggregate else run(a.data,a.out,a.split,a.seed,not a.no_ablation)
