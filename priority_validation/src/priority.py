"""Retrospective exploratory decision analysis; no new assay or invented labels."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from rdkit import Chem
from publication_benchmark import Inputs
from pfas_v06 import nbr
from pfas_v09 import splits
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/'results';O.mkdir(exist_ok=True)
I=Inputs(ROOT/'data/s1_model_input.csv');D=I.D;y,r=D.y,D.r;H=(~r)&(y<=-1);K=~(r&(y<-1));X=np.delete(D.rich,np.arange(16,29),axis=1);ids=D.d.row_id.to_numpy();_,g=connected_components((I.M>=.5)|(D.identity[:,None]==D.identity[None,:]),directed=False)
old=pd.read_csv(ROOT/'data/predictions.csv');old=old[old.split=='structure50']; risk=pd.read_csv(ROOT/'data/risk_predictions.csv');risk=risk[risk.split=='structure50']; cache={};out=[];sel=[];refs=[]
# Exploratory structural scope check: saturated carbon with 2/3 fluorines, no attached H/Cl/Br/I. Not definitive OECD classification.
def motif(s):
 m=Chem.MolFromSmiles(s)
 return any(a.GetAtomicNum()==6 and a.GetHybridization()==Chem.HybridizationType.SP3 and a.GetTotalNumHs()==0 and sum(n.GetAtomicNum()==9 for n in a.GetNeighbors()) in (2,3) and not any(n.GetAtomicNum() in (1,17,35,53) for n in a.GetNeighbors()) for a in m.GetAtoms())
sc=pd.DataFrame({'row_id':ids,'cas':D.d.cas,'name':D.d.compound_name,'reported':D.d.ec50,'motif_present':[motif(s) for s in D.d.smiles],'high':H,'right':r});sc.to_csv(O/'scope_screen.csv',index=False)
def mat(t,v,include):
 key=(tuple(t),tuple(v),include)
 if key in cache:return cache[key]
 ref=t[~r[t]];a=t if include else ref
 def f(i,p):return np.r_[X[i],nbr(i,p,D.P,y)[1] if len(p) else np.zeros(8)]
 A=np.array([f(i,ref[g[ref]!=g[i]]) for i in a]);B=np.array([f(i,ref) for i in v]);s=StandardScaler().fit(A);A=np.c_[np.ones(len(A)),s.transform(A)];B=np.c_[np.ones(len(B)),s.transform(B)];cache[key]=A,B,a;return A,B,a
# cost ratio fixed before this run, not an estimate of real social costs. Tolerance scenario not a confidence interval.
def fit(t,v,alpha,cost,include,tol):
 A,B,a=mat(t,v,include);lo=y[a]-np.where(r[a],0,tol);hi=y[a]+tol;rr=r[a];
 def obj(w):
  p=A@w;low=np.minimum(p-lo,0);up=np.where(rr,0,np.maximum(p-hi,0));# cost applies to underestimated toxicity (predicted log EC50 too high)
  val=(low@low+cost*(up@up))+alpha*(w[1:]@w[1:]); grad=2*A.T@(low+cost*up)+2*alpha*np.r_[0,w[1:]];return val,grad
 z=minimize(obj,np.r_[np.median(y[a]),np.zeros(A.shape[1]-1)],jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-11,'gtol':1e-7});assert z.success,z.message
 return B@z.x
models={'Symmetric_exact':(1,False,0),'Asymmetric_exact':(4,False,0),'Asymmetric_censor':(4,True,0),'Asymmetric_censor_tolerance':(4,True,.5)}
for seed in (0,19,43):
 for fold,(tr,te) in enumerate(splits(g,seed),1):
  assert not set(g[tr])&set(g[te]); assert I.M[np.ix_(tr,te)].max()<.5;cache.clear();inner=list(GroupKFold(3).split(X[tr],groups=g[tr]));
  for name,(cost,include,tol) in models.items():
   cand=[]
   for alpha in (1,10,40,100):
    z=np.zeros(len(tr))
    for a,b in inner:z[b]=fit(tr[a],tr[b],alpha,cost,include,tol)
    e=z[~r[tr]]-y[tr][~r[tr]];score=np.mean(np.where(e>0,cost,1)*e**2);cand.append((score,alpha,z))
   j=np.argmin([c[0] for c in cand]);_,alpha,z=cand[j];p=fit(tr,te,alpha,cost,include,tol)
   for k,(score,aa,_) in enumerate(cand):sel.append(dict(seed=seed,fold=fold,model=name,alpha=aa,inner_loss=score,selected=k==j))
   for i,pp in zip(te,p):out.append(dict(seed=seed,fold=fold,row_id=ids[i],model=name,observed_log=y[i],right=r[i],pred_log=pp))
  ref=tr[~r[tr]]
  for i in te:
   b=old[(old.seed==seed)&(old.fold==fold)&(old.row_id==ids[i])&(old.model=='Weighted_qRA_PFAS')].iloc[0];assert np.isclose(b.observed_log,y[i]);
   ix,_=nbr(i,ref,D.P,y);hp=ref[H[ref]];h=hp[np.argmax(D.P[i,hp])];n=ref[~H[ref]];n=n[np.argmax(D.P[i,n])];
   refs.append(dict(seed=seed,fold=fold,row_id=ids[i],pred_log=b.pred_log,observed_log=y[i],right=r[i],high=H[i],known=K[i],max_morgan=I.M[i,tr].max(),nearest_high=ids[h],nearest_high_cas=D.d.cas.iloc[h],nearest_high_name=D.d.compound_name.iloc[h],high_similarity=D.P[i,h],nearest_nonhigh=ids[n],nonhigh_similarity=D.P[i,n],top5_high=int(H[ix].sum()),top5_ids=';'.join(ids[ix])))
  print(seed,fold,flush=True)
p=pd.DataFrame(out);p.to_csv(O/'new_predictions.csv',index=False);pd.DataFrame(sel).to_csv(O/'selection.csv',index=False);a=pd.DataFrame(refs);a.to_csv(O/'reference_audit.csv',index=False)
base=old[old.model=='qRA_PFAS_control'].merge(p[p.model=='Symmetric_exact'],on=['seed','fold','row_id']);assert np.allclose(base.pred_log_x,base.pred_log_y,atol=1e-5),np.max(abs(base.pred_log_x-base.pred_log_y))
allp=pd.concat([p,old[p.columns]],ignore_index=True);allp.to_csv(O/'all_predictions.csv',index=False); rows=[];budget=[];costs=[]
for (seed,name),b in allp.groupby(['seed','model']):
 high=(~b.right)&(b.observed_log<=-1);known=~(b.right&(b.observed_log<-1));neg=known&~high;flag=b.pred_log<=-1;e=b[~b.right];err=e.pred_log-e.observed_log;he=b.loc[high,'pred_log']-b.loc[high,'observed_log'];tp=(high&flag).sum();fp=(neg&flag).sum();fn=(high&~flag).sum();rows.append(dict(seed=seed,model=name,rmse=np.sqrt(np.mean(err**2)),high_mae=abs(he).mean(),high_underestimate_log=np.maximum(he,0).mean(),recall=tp/high.sum(),fpr=fp/neg.sum(),precision=tp/max(tp+fp,1),flags=flag.sum(),unknown_flags=(~known&flag).sum(),ap=average_precision_score(high[known],-b.pred_log[known]),right_violation=(b[b.right].pred_log<b[b.right].observed_log).mean()))
 for c in (1,2,5,10,20):costs.append(dict(seed=seed,model=name,miss_cost=c,tp=tp,fp=fp,fn=fn,loss=c*fn+fp))
 for k in (10,20,40,60):
  z=b.sort_values(['pred_log','row_id']).head(k);budget.append(dict(seed=seed,model=name,budget=k,high_found=((~z.right)&(z.observed_log<=-1)).sum(),unknown=(z.right&(z.observed_log<-1)).sum()))
for (seed,name),b in risk.groupby(['seed','model']):
 for k in (10,20,40,60):
  z=b.sort_values(['score','row_id'],ascending=[False,True]).head(k);budget.append(dict(seed=seed,model=name,budget=k,high_found=z.high.sum(),unknown=(~z.known).sum()))
for name,ls,group in [('metrics',rows,['model']),('budget',budget,['model','budget']),('decision_cost',costs,['model','miss_cost'])]:
 t=pd.DataFrame(ls);t.to_csv(O/(name+'_by_repeat.csv'),index=False);t.groupby(group).mean(numeric_only=True).to_csv(O/(name+'_mean.csv'))
# Retest audit: outcomes used solely after predictions, never to train or rank novel chemicals.
f=a[(a.known)&(~a.high)&(a.pred_log<=-1)].copy();d=D.d[['row_id','cas','compound_name','ec50','data_source','study_id']];f=f.merge(d,on='row_id');f.to_csv(O/'discordant_flags_by_repeat.csv',index=False);s=f.groupby('row_id').agg(repeats=('seed','size'),pred_min_log=('pred_log','min'),pred_max_log=('pred_log','max'),max_morgan=('max_morgan','max'),mean_high_similarity=('high_similarity','mean'),mean_nonhigh_similarity=('nonhigh_similarity','mean'),max_top5_high=('top5_high','max')).reset_index().merge(d,on='row_id').merge(sc[['row_id','motif_present']],on='row_id');s['high_sim_exceeds_nonhigh']=s.mean_high_similarity>s.mean_nonhigh_similarity;s.sort_values(['repeats','mean_high_similarity'],ascending=False).to_csv(O/'discordant_compounds.csv',index=False)
# Same-CAS registered literature only, not independent unless original study provenance known. Preserve endpoint and qualifiers.
l=pd.read_csv(ROOT/'data/daphnia_acute_observations.csv');s[['row_id','cas','ec50','repeats']].merge(l,on='cas').to_csv(O/'discordant_literature_links.csv',index=False)
print(pd.DataFrame(rows).groupby('model').mean(numeric_only=True).round(3).to_string());print('discordant',len(s),'all3',sum(s.repeats==3),'scope',sc.motif_present.value_counts().to_dict(),'linked CAS',s.cas.isin(l.cas).sum());print(pd.DataFrame(budget).groupby(['model','budget']).high_found.mean().unstack().round(2).to_string())
