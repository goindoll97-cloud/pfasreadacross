"""Fixed-configuration grouped benchmark, experimental S1 only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score
from xgboost import XGBRegressor
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from pfas_v02 import features, sim, norm
from pfas_v03 import design, fit_cond
from pfas_v04 import label, GROUPS
from pfas_v05 import likelihood, update, summary
G=np.linspace(-8,8,1601); SIG=.5

def gauss(mu,sd):return norm(np.exp(-.5*((G-mu)/sd)**2))
def nbr(i,tr,S,y,k=5):
    ix=tr[np.argsort(-S[i,tr],kind='stable')[:k]];s=S[i,ix];w=norm(np.maximum(s,1e-8));v=y[ix];mu=w@v
    return ix,np.array([mu,np.sqrt(w@((v-mu)**2)),s[0],s.mean(),s[-1],v[0],v.min(),v.max()])
def run(data,out):
    d=pd.read_csv(data,dtype=str,keep_default_na=False)
    for c,v in [('source_type','experimental'),('unit','mg/L'),('species','Daphnia magna'),('duration_h','48'),('endpoint','EC50')]:
        assert set(d[c])=={v},c
    assert not d.row_id.duplicated().any() and d.ec50.str.fullmatch(r'>=?\s*[0-9.eE+\-]+|[0-9.eE+\-]+').all()
    y=np.log10([float(v.lstrip('>= ')) for v in d.ec50]);right=d.ec50.str.startswith('>').to_numpy();assert np.isfinite(y).all()
    f=[features(s) for s in d.smiles];assert len(set(a[0] for a in f))==len(d)
    mols=[Chem.MolFromSmiles(s) for s in d.smiles];identity=np.array([Chem.MolToSmiles(m,isomericSmiles=False) for m in mols]);ds=[design(s,a) for s,a in zip(d.smiles,f)];X=np.array([a[2] for a in ds]);moa=np.array([label(n,c) for n,c in zip(d.compound_name,d.cas)])
    Z=np.column_stack([moa!='unknown',np.char.startswith(moa,'IRAC')]+[moa==k for k in sorted(GROUPS)])*1.
    A=np.column_stack([X[:,:-3],Z,X[:,-3:]])
    desc=np.array([[Descriptors.MolLogP(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m),Descriptors.NumRotatableBonds(m)] for m in mols]);bits=np.array([list(a[1])+list(a[2]) for a in f],float)
    rich=np.column_stack([A[:,1:],desc]);ml=np.column_stack([rich,bits]);ml0=np.column_stack([X[:,1:],desc,bits])
    S=np.array([[sim(a,b) for b in f] for a in f]);M=S[:,:,0];P=S[:,:,1];K=np.array([DataStructs.BulkTanimotoSimilarity(a[2],[b[2] for b in f]) for a in f])
    mech=np.array([m if m!='unknown' else (a[0] if a[0]!='other' else 'other_'+str(sorted(b[3]))) for m,a,b in zip(moa,ds,f)],dtype=object)
    for k in set(identity):
        ix=np.flatnonzero(identity==k);mech[ix]=mech[ix[0]]
    L=np.array([likelihood(G,v,r,SIG) for v,r in zip(y,right)]);rows=[];stress=[];folds=[];analogues=[]
    for split,groups in [('identity',identity),('mechanism',mech)]:
        for fold,(tr0,te0) in enumerate(GroupKFold(3).split(ml,groups=groups),1):
            assert not set(groups[tr0])&set(groups[te0]) and not set(identity[tr0])&set(identity[te0])
            for i in te0:folds.append(dict(split=split,fold=fold,row_id=d.row_id[i],group=groups[i],right=right[i],observed_log=y[i]))
            for exp in ['A_exact','B_all']:
                tr=tr0[~right[tr0]] if exp=='A_exact' else tr0;te=te0[~right[te0]] if exp=='A_exact' else te0
                preds={}
                for name,model in [('RF',RandomForestRegressor(n_estimators=64,min_samples_leaf=2,max_features=.15,random_state=42,n_jobs=2)),('XGB',XGBRegressor(n_estimators=64,max_depth=3,learning_rate=.05,subsample=.85,colsample_bytree=.7,reg_lambda=2,random_state=42,n_jobs=2,verbosity=0)),('SVR',make_pipeline(StandardScaler(),SVR(C=5,epsilon=.15))),('RF_structure_only',RandomForestRegressor(n_estimators=64,min_samples_leaf=2,max_features=.15,random_state=42,n_jobs=2))]:
                    x=ml0 if name.endswith('only') else ml;model.fit(x[tr],y[tr]);preds[name]=model.predict(x[te])
                # Training target-derived descriptors exclude the entire query group.
                rtr=np.array([nbr(i,tr[groups[tr]!=groups[i]],P,y)[1] for i in tr]);rte=np.array([nbr(i,tr,P,y)[1] for i in te]);rr=make_pipeline(StandardScaler(),Ridge(alpha=10));rr.fit(np.column_stack([rich[tr],rtr]),y[tr]);preds['qRASAR_like']=rr.predict(np.column_stack([rich[te],rte]))
                b0,sd0=fit_cond(A[tr],y[tr],right[tr],SIG,False);b,sd=fit_cond(A[tr],y[tr],right[tr],SIG,True);mus=A@b
                for j,i in enumerate(te):
                    ps={name:gauss(v[j],1.) for name,v in preds.items()}
                    for name,S0 in [('Morgan',M),('MACCS',K),('GenRA_like',P)]:
                        ix,z=nbr(i,tr,S0,y,10 if name=='GenRA_like' else 5);ps[name]=gauss(z[0] if name=='GenRA_like' else np.median(y[ix]),1.)
                    ps['Censored_regression']=gauss(A[i]@b0,sd0);ps['Knowledge_direct']=gauss(mus[i],sd)
                    ix=tr[np.argsort(-P[i,tr],kind='stable')];top=P[i,ix[0]];ix=ix[P[i,ix]>=max(.45,top-.12)][:8];w=norm(np.maximum(P[i,ix],1e-8)**4) if len(ix) else np.array([]);eff=1/(w@w) if len(w) else 0;support=eff>=2-1e-8
                    if support:
                        parts=[]
                        for k in ix:
                            pj=norm(gauss(mus[k],sd)*L[k]);pj=norm(np.interp(G-(mus[i]-mus[k]),G,pj,left=0,right=0));parts.append(norm(gaussian_filter1d(pj,(.25+.9*(1-P[i,k]))/.01,mode='constant',cval=0)))
                        ps['Adaptive']=norm(w@np.array(parts))
                    else:ps['Adaptive']=None
                    for k,a in zip(ix,w):analogues.append(dict(split=split,experiment=exp,fold=fold,row_id=d.row_id[i],analogue=d.row_id[k],similarity=P[i,k],weight=a,supported=support))
                    for name,p in ps.items():
                        meta=dict(split=split,experiment=exp,fold=fold,row_id=d.row_id[i],cas=d.cas[i],moa=moa[i],model=name,right=right[i],observed_log=y[i],adaptive_supported=support,supported=p is not None,train_n=len(tr),train_censored=int(right[tr].sum()))
                        if p is None:rows.append(meta);continue
                        rows.append(dict(**meta,**summary(G,p),negative_log_predictive=-np.log(max(p@L[i],1e-300))))
                        if exp=='B_all' and not right[i] and support:
                            for sc,v,r in [('clean',y[i],False),('plus1',y[i]+1,False),('minus1',y[i]-1,False),('plus2',y[i]+2,False),('minus2',y[i]-2,False),('valid_right',y[i]-.5,True),('conflicting_right',y[i]+2,True)]:
                                l=likelihood(G,v,r,SIG)
                                for rule,q in [('standard',norm(p*l)),('fixed_temper',norm(p*l**.25)),('conflict_e10',update(p,l,.10)[0])]:stress.append(dict(**meta,scenario=sc,rule=rule,report_log=v,report_right=r,**summary(G,q)))
            print(split,fold,'done',flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred=pd.DataFrame(rows);st=pd.DataFrame(stress);pred.to_csv(out/'predictions.csv',index=False);st.to_csv(out/'stress_predictions.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(analogues).to_csv(out/'analogues.csv',index=False)
    metrics=[];screen=[]
    for (split,exp,model),a in pred.groupby(['split','experiment','model']):
        for scope,b in [('all',a),('common',a[a.adaptive_supported])]:
            z=b[b.supported];e=z[~z.right];hi=e[e.observed_log<=-1];err=e.log_median-e.observed_log;known=z[~(z.right&(z.observed_log<-1))].copy();known['pos']=(~known.right)&(known.observed_log<=-1);pos=known.pos;rank=known.sort_values(['log_median','row_id']);allrank=z.sort_values(['log_median','row_id']).head(20)
            metrics.append(dict(split=split,experiment=exp,model=model,scope=scope,n=len(z),denominator=len(b),coverage=len(z)/len(b),exact_n=len(e),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),r2=r2_score(e.observed_log,e.log_median) if len(e)>1 else np.nan,high_n=len(hi),high_mae=(hi.log_median-hi.observed_log).abs().mean(),high_underestimate=(hi.log_median>hi.observed_log).mean(),right_violation=(z[z.right].log_median<z[z.right].observed_log).mean(),censored_nll=z[z.right].negative_log_predictive.mean()))
            screen.append(dict(split=split,experiment=exp,model=model,scope=scope,known_n=len(known),positive_n=int(pos.sum()),ap=average_precision_score(pos,-known.log_median) if 0<pos.sum()<len(pos) else np.nan,auc=roc_auc_score(pos,-known.log_median) if 0<pos.sum()<len(pos) else np.nan,top20_known_tp=int(rank.head(20).pos.sum()),top20_all_tp=int(((~allrank.right)&(allrank.observed_log<=-1)).sum()),top20_all_unknown=int((allrank.right&(allrank.observed_log<-1)).sum()),recall=((known.log_median<=-1)&pos).sum()/pos.sum() if pos.sum() else np.nan,fpr=((known.log_median<=-1)&~pos).sum()/(~pos).sum() if (~pos).sum() else np.nan))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pd.DataFrame(screen).to_csv(out/'screening.csv',index=False)
    sm=[]
    for key,z in st.groupby(['split','scenario','model','rule']):
        e=z.log_median-z.observed_log;sm.append(dict(zip(['split','scenario','model','rule'],key),n=len(z),mae=e.abs().mean(),rmse=np.sqrt((e**2).mean()),proxy_coverage=((10**z.observed_log>=z.lower)&(10**z.observed_log<=z.upper)).mean()))
    pd.DataFrame(sm).to_csv(out/'stress_metrics.csv',index=False);pred[pred.cas=='511540-64-0'].to_csv(out/'s12_case.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
