"""Nested grouped benchmark of censor-aware ensembles; experimental S1 only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score,r2_score
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors
from pfas_v02 import features,sim,norm,fit_population
from pfas_v03 import design,fit_cond
from pfas_v04 import label,GROUPS
from pfas_v05 import likelihood
from pfas_v06 import nbr
G=np.linspace(-8,8,1601);SIG=.5
NAMES=['qRASAR','XGB','qCensor','AFT','Adaptive'];EX=[2,3,4]
def gauss(mu,sd):return norm(np.exp(-.5*((G-mu)/sd)**2))
def median(p):return np.interp(.5,np.cumsum(p),G)
def cridge(x,y,r,xt):
    sc=StandardScaler().fit(x);a=np.c_[np.ones(len(x)),sc.transform(x)];at=np.c_[np.ones(len(xt)),sc.transform(xt)]
    def obj(p):
        b=p[:-1];sd=np.exp(p[-1]);z=(y-a@b)/sd;t=log_ndtr(-z);m=np.exp(-.5*z*z-.5*np.log(2*np.pi)-t)
        ll=np.where(r,t,-.5*z*z-np.log(sd*np.sqrt(2*np.pi)));gm=np.where(r,m,z)/sd;gs=np.where(r,m*z,z*z-1)
        return -ll.sum()+5*(b[1:]@b[1:]),np.r_[-a.T@gm+np.r_[0,10*b[1:]],-gs.sum()]
    p=np.zeros(a.shape[1]+1);p[0]=np.median(y);p[-1]=np.log(1.5)
    o=minimize(obj,p,jac=True,method='L-BFGS-B',bounds=[(None,None)]*a.shape[1]+[(np.log(.3),np.log(5))],options={'maxiter':400})
    if not o.success:raise RuntimeError(o.message)
    return at@o.x[:-1]
class Data:
    def __init__(self,path):
        d=self.d=pd.read_csv(path,dtype=str,keep_default_na=False)
        for c,v in [('source_type','experimental'),('unit','mg/L'),('species','Daphnia magna'),('duration_h','48'),('endpoint','EC50')]:
            if set(d[c])!={v}:raise ValueError(c)
        if d.row_id.duplicated().any() or not d.ec50.str.fullmatch(r'>=?\s*[0-9.eE+\-]+|[0-9.eE+\-]+').all():raise ValueError('Invalid S1 records')
        self.y=np.log10([float(v.lstrip('>= ')) for v in d.ec50]);self.r=d.ec50.str.startswith('>').to_numpy()
        f=[features(s) for s in d.smiles];mols=[Chem.MolFromSmiles(s) for s in d.smiles]
        if len(set(a[0] for a in f))!=len(d) or not np.isfinite(self.y).all():raise ValueError('Invalid structures or values')
        self.identity=np.array([Chem.MolToSmiles(m,isomericSmiles=False) for m in mols]);ds=[design(s,a) for s,a in zip(d.smiles,f)];X=np.array([a[2] for a in ds]);self.moa=np.array([label(n,c) for n,c in zip(d.compound_name,d.cas)])
        Z=np.column_stack([self.moa!='unknown',np.char.startswith(self.moa,'IRAC')]+[self.moa==k for k in sorted(GROUPS)])*1.
        self.A=np.column_stack([X[:,:-3],Z,X[:,-3:]])
        desc=np.array([[Descriptors.MolLogP(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m),Descriptors.NumRotatableBonds(m)] for m in mols]);bits=np.array([list(a[1])+list(a[2]) for a in f],float)
        self.rich=np.column_stack([self.A[:,1:],desc]);self.ml=np.column_stack([self.rich,bits]);self.P=np.array([[sim(a,b)[1] for b in f] for a in f]);self.L=np.array([likelihood(G,v,r,SIG) for v,r in zip(self.y,self.r)])
        self.mech=np.array([m if m!='unknown' else (a[0] if a[0]!='other' else 'other_'+str(sorted(b[3]))) for m,a,b in zip(self.moa,ds,f)],dtype=object)
        for k in set(self.identity):
            ix=np.flatnonzero(self.identity==k);self.mech[ix]=self.mech[ix[0]]
    def fit_predict(self,tr,te,groups):
        y,r,P=self.y,self.r,self.P
        assert not set(groups[tr])&set(groups[te]) and not set(self.identity[tr])&set(self.identity[te])
        cache={}
        def ras(i,ref):
            key=tuple(ref)
            if key not in cache:
                mu,sd=fit_population(y[ref],r[ref],SIG);base=gauss(mu,sd);vals=y.copy();vals[ref]=[median(norm(base*self.L[j])) if r[j] else y[j] for j in ref];cache[key]=vals
            return nbr(i,ref,P,y)[1],nbr(i,ref,P,cache[key])[1]
        train=np.array([ras(i,tr[groups[tr]!=groups[i]]) for i in tr]);test=np.array([ras(i,tr) for i in te]);out=np.full((len(te),5),np.nan)
        rr=make_pipeline(StandardScaler(),Ridge(alpha=10));rr.fit(np.c_[self.rich[tr],train[:,0,:]],y[tr]);out[:,0]=rr.predict(np.c_[self.rich[te],test[:,0,:]])
        out[:,2]=cridge(np.c_[self.rich[tr],train[:,1,:]],y[tr],r[tr],np.c_[self.rich[te],test[:,1,:]])
        params=dict(max_depth=3,eta=.05,subsample=.85,colsample_bytree=.7,reg_lambda=2,seed=42,nthread=2,tree_method='hist')
        dm=xgb.DMatrix(self.ml[tr],label=y[tr],nthread=2);dt=xgb.DMatrix(self.ml[te],nthread=2)
        out[:,1]=xgb.train(dict(params,objective='reg:squarederror'),dm,num_boost_round=64).predict(dt)
        dm.set_float_info('label_lower_bound',10**y[tr]);dm.set_float_info('label_upper_bound',np.where(r[tr],np.inf,10**y[tr]))
        aft=xgb.train(dict(params,objective='survival:aft',eval_metric='aft-nloglik',aft_loss_distribution='normal',aft_loss_distribution_scale=2.302585093),dm,num_boost_round=64)
        out[:,3]=aft.predict(dt,output_margin=True)/np.log(10)
        b,sd=fit_cond(self.A[tr],y[tr],r[tr],SIG,True);mus=self.A@b;local={j:norm(gauss(mus[j],sd)*self.L[j]) for j in tr};ad=[]
        for t,i in enumerate(te):
            ix=tr[np.argsort(-P[i,tr],kind='stable')];top=P[i,ix[0]];ix=ix[P[i,ix]>=max(.45,top-.12)][:8];w=norm(np.maximum(P[i,ix],1e-8)**4) if len(ix) else np.array([]);eff=1/(w@w) if len(w) else 0.;support=eff>=2-1e-8;ad.append((top,eff,support))
            if support:
                parts=[norm(gaussian_filter1d(norm(np.interp(G-(mus[i]-mus[j]),G,local[j],left=0,right=0)),(.25+.9*(1-P[i,j]))/.01,mode='constant',cval=0)) for j in ix];out[t,4]=median(norm(w@np.array(parts)))
        return out,np.array(ad)
def weighted(p,w):
    a=np.isfinite(p)*w;den=a.sum(axis=1);return np.where(den>0,(np.nan_to_num(p)*a).sum(axis=1)/np.maximum(den,1e-12),np.nan)
def fit_weights(p,y,r,anchor=None,penalty=0.):
    anchor=np.ones(p.shape[1])/p.shape[1] if anchor is None else anchor;exact=~r
    if exact.sum()<6:return anchor
    def obj(w):return np.mean((weighted(p,w)[exact]-y[exact])**2)+penalty*np.sum((w-anchor)**2)
    o=minimize(obj,anchor,method='SLSQP',bounds=[(.02,1)]*len(anchor),constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],options={'maxiter':200,'ftol':1e-9})
    if not o.success:raise RuntimeError(o.message)
    return o.x
def stratum(ad):return np.where(ad[:,2]==0,0,np.where(ad[:,0]>=.65,2,1))
def run(data,out):
    D=Data(data);y,r=D.y,D.r;rows=[];weights=[];inner=[]
    for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
        for fold,(tr,te) in enumerate(GroupKFold(3).split(D.ml,groups=groups),1):
            p0=np.full((len(tr),5),np.nan);ad0=np.zeros((len(tr),3))
            for a,b in GroupKFold(3).split(D.ml[tr],groups=groups[tr]):p0[b],ad0[b]=D.fit_predict(tr[a],tr[b],groups)
            pp=p0[:,EX];w=fit_weights(pp,y[tr],r[tr]);s0=stratum(ad0);ws={s:fit_weights(pp[s0==s],y[tr][s0==s],r[tr][s0==s],w,2.) for s in range(3)};wold=fit_weights(p0[:,:2],y[tr],r[tr])
            wall=fit_weights(p0,y[tr],r[tr],penalty=.5);wsall={s:fit_weights(p0[s0==s],y[tr][s0==s],r[tr][s0==s],wall,2.) for s in range(3)}
            p,ad=D.fit_predict(tr,te,groups);ss=stratum(ad)
            def combine(p,s):
                pt=p[:,EX];m={n:p[:,i] for i,n in enumerate(NAMES)};m.update(Mean=weighted(pt,np.ones(3)),Fixed=weighted(pt,w),Hybrid=np.array([weighted(pt[k:k+1],ws[v])[0] for k,v in enumerate(s)]),ConventionalBlend=weighted(p[:,:2],wold),MeanAll=weighted(p,np.ones(5)),FixedAll=weighted(p,wall),HybridAll=np.array([weighted(p[k:k+1],wsall[v])[0] for k,v in enumerate(s)]));return m
            models=combine(p,ss)
            for name,z in combine(p0,s0).items():
                e=np.abs(z[~r[tr]]-y[tr][~r[tr]]);e=e[np.isfinite(e)];width=float(np.quantile(e,.95,method='higher')) if len(e) else np.nan;inner.append(dict(split=split,fold=fold,model=name,n=len(e),inner_residual_q95=width))
                for j,i in enumerate(te):
                    v=models[name][j];rows.append(dict(split=split,fold=fold,row_id=D.d.row_id[i],cas=D.d.cas[i],model=name,right=r[i],observed_log=y[i],pred_log=v,lower_log=v-width,upper_log=v+width,adaptive_supported=bool(ad[j,2]),top_similarity=ad[j,0],effective_n=ad[j,1],stratum=ss[j],moa=D.moa[i]))
            for s in [-1,0,1,2]:
                z=w if s==-1 else ws[s];weights.append(dict(split=split,fold=fold,stratum=s,n_exact=int((~r[tr]).sum() if s==-1 else ((s0==s)&~r[tr]).sum()),qCensor=z[0],AFT=z[1],Adaptive=z[2]))
            for s in [-1,0,1,2]:
                z=wall if s==-1 else wsall[s];weights.append(dict(split=split,fold=fold,stratum=s,n_exact=int((~r[tr]).sum() if s==-1 else ((s0==s)&~r[tr]).sum()),qRASAR=z[0],XGB=z[1],qCensor=z[2],AFT=z[3],Adaptive=z[4],ensemble='all5'))
            print(split,fold,'done',flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred=pd.DataFrame(rows);pred.to_csv(out/'predictions.csv',index=False);pd.DataFrame(weights).to_csv(out/'weights.csv',index=False);pd.DataFrame(inner).to_csv(out/'inner_residuals.csv',index=False)
    metrics=[]
    for (split,model),a in pred.groupby(['split','model']):
        for scope,b in [('all',a),('common',a[a.adaptive_supported])]:
            z=b.dropna(subset=['pred_log']);e=z[~z.right];hi=e[e.observed_log<=-1];err=e.pred_log-e.observed_log;known=z[~(z.right&(z.observed_log<-1))].copy();pos=(~known.right)&(known.observed_log<=-1);rank=known.sort_values(['pred_log','row_id']).head(20);rankall=z.sort_values(['pred_log','row_id']).head(20)
            metrics.append(dict(split=split,model=model,scope=scope,n=len(z),coverage=len(z)/len(b),exact_n=len(e),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),r2=r2_score(e.observed_log,e.pred_log),high_n=len(hi),high_mae=(hi.pred_log-hi.observed_log).abs().mean(),high_underestimate=(hi.pred_log>hi.observed_log).mean(),right_violation=(z[z.right].pred_log<z[z.right].observed_log).mean(),ap=average_precision_score(pos,-known.pred_log),top20_known=int(((~rank.right)&(rank.observed_log<=-1)).sum()),top20_all=int(((~rankall.right)&(rankall.observed_log<=-1)).sum()),top20_unknown=int((rankall.right&(rankall.observed_log<-1)).sum()),recall=((known.pred_log<=-1)&pos).sum()/pos.sum(),fpr=((known.pred_log<=-1)&~pos).sum()/(~pos).sum(),proxy_interval_coverage=((e.observed_log>=e.lower_log)&(e.observed_log<=e.upper_log)).mean(),median_width=(e.upper_log-e.lower_log).median()))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pred[pred.cas=='511540-64-0'].to_csv(out/'s12_case.csv',index=False);print(pd.DataFrame(metrics).round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
