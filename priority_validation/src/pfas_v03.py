"""v0.3: literature-informed conditional empirical Bayes, S1 pilot."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from pfas_v02 import features, sim, fit_population, norm

FAMILIES={}
for k,tail in [('PFCA','C(=O)'),('FTCA','CC(=O)'),('PFSA','S(=O)(=O)')]:
    for n in range(1,21):
        for acid in ('O','[O-]'):
            m=Chem.MolFromSmiles('FC(F)(F)'+'C(F)(F)'*(n-1)+tail+acid)
            FAMILIES[Chem.MolToSmiles(m)]=(k,n)

def design(s,f):
    m=Chem.MolFromSmiles(s)
    parent=max(Chem.GetMolFrags(m,asMols=True),key=lambda a:sum(x.GetAtomicNum()==6 for x in a.GetAtoms()))
    fam,n=FAMILIES.get(Chem.MolToSmiles(parent),('other',0))
    x=[1, f[4]/5 if fam=='other' else 0, f[5], np.log1p(f[6])/5, rdMolDescriptors.CalcTPSA(m)/100,f[7],float(f[8]>1)]
    x += [float(j in f[3]) for j in range(7)]
    x += [float(fam==k) for k in ('PFCA','FTCA','PFSA')]
    x += [(n-5)/2 if fam==k else 0 for k in ('PFCA','FTCA','PFSA')]
    return fam,n,x

def fit_cond(X,y,right,sigma,informed):
    center=np.zeros(X.shape[1]); scale=np.ones(X.shape[1]);scale[0]=5;scale[-3:]=.7
    # Only the sign is literature-informed. Magnitude is a weak assumed prior.
    if informed:center[-3:-1]=-.5
    def fun(p):
        mu=X@p[:-1]; sd=np.exp(p[-1]); terms=[]; gm=[]; gs=[]
        for w,s in [(.9,sigma),(.1,3*sigma)]:
            v=np.hypot(sd,s);z=(y-mu)/v; tail=log_ndtr(-z)
            ratio=np.exp(-.5*z*z-.5*np.log(2*np.pi)-tail)
            terms.append(np.log(w)+np.where(right,tail,-.5*z*z-np.log(v*np.sqrt(2*np.pi))))
            gm.append(np.where(right,ratio/v,z/v));gs.append(np.where(right,ratio*z,z*z-1)*sd**2/v**2)
        ll=logsumexp(terms,axis=0);mix=np.exp(np.asarray(terms)-ll);delta=(p[:-1]-center)/scale
        val=-ll.sum()+.5*np.sum(delta**2)
        grad=np.r_[-X.T@np.sum(mix*gm,axis=0)+delta/scale,-np.sum(mix*gs)]
        return val,grad
    init=np.r_[center,np.log(1.5)];init[0]=np.median(y)
    opt=minimize(fun,init,method='L-BFGS-B',jac=True,bounds=[(None,None)]*X.shape[1]+[(np.log(.3),np.log(5))],options={'maxiter':500,'ftol':1e-8})
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x[:-1],np.exp(opt.x[-1])

def run(data,out,sigma=.5,grouped=False):
    d=pd.read_csv(data,dtype=str,keep_default_na=False);N=len(d)
    for col,val in [('source_type','experimental'),('unit','mg/L'),('endpoint','EC50'),('species','Daphnia magna'),('duration_h','48')]:
        if set(d[col])!={val}:raise ValueError(col)
    right=d.ec50.str.startswith('>').to_numpy();y=np.log10([float(v.lstrip('>= ')) for v in d.ec50])
    f=[features(s) for s in d.smiles];keys=[a[0] for a in f]
    if len(set(keys))!=N or not np.isfinite(y).all():raise ValueError('Invalid or duplicated S1')
    ds=[design(s,a) for s,a in zip(d.smiles,f)];fam=np.array([a[0] for a in ds]);X=np.array([a[2] for a in ds]);n=[a[1] for a in ds]
    groups=np.array([a if a!='other' else 'other_'+str(sorted(b[3])) for a,b in zip(fam,f)]) if grouped else np.array(keys)
    g=np.linspace(-8,8,1601);step=g[1]-g[0];S=np.array([[sim(a,b)[1] for b in f] for a in f]);L=[]
    for s in [sigma,3*sigma]:
        z=(y[:,None]-g)/s;L.append(np.exp(np.where(right[:,None],log_ndtr(-z),-.5*z*z-np.log(s*np.sqrt(2*np.pi)))))
    L=.9*L[0]+.1*L[1];rows=[];coefs=[];cache={}
    def gauss(mu,sd):return norm(np.exp(-.5*((g-mu)/sd)**2))
    def summary(p):return np.interp([.025,.1,.5,.975],np.cumsum(p),g)
    for i in range(N):
        group=groups[i];tr=np.flatnonzero(groups!=group)
        if group not in cache:
            mu,sd=fit_population(y[tr],right[tr],sigma)
            cache[group]=(mu,sd,fit_cond(X[tr],y[tr],right[tr],sigma,False),fit_cond(X[tr],y[tr],right[tr],sigma,True))
        mu,sd,neutral,knowledge=cache[group];rank=sorted(tr,key=lambda j:(-S[i,j],keys[j]));top=S[i,rank[0]]
        sel=[j for j in rank if S[i,j]>=max(.45,top-.12)][:8];w=norm(np.maximum(S[i,sel],1e-8)**4) if sel else np.array([]);eff=1/(w@w) if len(w) else 0
        supported=eff>=2-1e-8
        for name,pars in [('v02',None),('v03_neutral',neutral),('v03_knowledge',knowledge)]:
            if pars is None:mus=np.full(N,mu);sd0=sd
            else:
                b,sd0=pars;mus=X@b;coefs.append(dict(row_id=d.row_id[i],model=name,pfca_slope_per_C=b[-3]/2,ftca_slope_per_C=b[-2]/2,pfsa_slope_per_C=b[-1]/2,latent_sd=sd0))
            base=gauss(mus[i],sd0);p=None
            if supported:
                parts=[]
                for j in sel:
                    pj=norm(gauss(mus[j],sd0)*L[j]);shift=mus[i]-mus[j]
                    pj=norm(np.interp(g-shift,g,pj,left=0,right=0));parts.append(norm(gaussian_filter1d(pj,(.25+.9*(1-S[i,j]))/step,mode='constant',cval=0)))
                p=norm(w@np.array(parts))
            variants=[(name,p)]
            if name=='v02':variants.append(('v02_uniform_minus_0.5',norm(np.interp(g+.5,g,p,left=0,right=0)) if p is not None else None))
            if name=='v03_knowledge':variants.append(('v03_knowledge_direct',base))
            for label,pred in variants:
                r=dict(row_id=d.row_id[i],cas=d.cas[i],model=label,family=fam[i],chain=n[i],split_group=group,right=right[i],observed_log=y[i],supported=pred is not None,analogue_supported=supported,n_analogues=len(sel),effective_n=eff,conditional_log=mus[i])
                if pred is not None:
                    q=summary(pred);iq=summary(norm(pred*L[i]));r.update(pred_log=q[2],q10_log=q[1],width=q[3]-q[0],p_high=pred[g<=-1+1e-9].sum(),nll=-np.log(max(pred@L[i],1e-300)),integrated_median=10**iq[2],integrated_q10=10**iq[1])
                rows.append(r)
    pred=pd.DataFrame(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True);pred.to_csv(out/'predictions.csv',index=False);pd.DataFrame(coefs).to_csv(out/'coefficients.csv',index=False)
    pd.DataFrame(dict(row_id=d.row_id,family=fam,chain=n,split_group=groups)).to_csv(out/'families.csv',index=False)
    shared=set(pred[(pred.model=='v02')&pred.supported].row_id);met=[];screens=[]
    for model,a in pred.groupby('model'):
        for scope,b in [('all',a),('common',a[a.row_id.isin(shared)])]:
            z=b[b.supported];ex=z[~z.right];hi=ex[ex.observed_log<=-1];err=ex.pred_log-ex.observed_log
            met.append(dict(model=model,scope=scope,n=len(z),coverage=len(z)/len(b),n_exact=len(ex),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),high_n=len(hi),high_mae=(hi.pred_log-hi.observed_log).abs().mean(),high_underestimate=(hi.pred_log>hi.observed_log).mean(),censored_nll=z[z.right].nll.mean(),exact_nll=ex.nll.mean(),median_width=z.width.median()))
            for rule,col in [('median','pred_log'),('q10','q10_log')]:
                pos=z[(~z.right)&(z.observed_log<=-1)];neg=z[((~z.right)&(z.observed_log>-1))|(z.right&(z.observed_log>=-1))];unknown=len(z)-len(pos)-len(neg)
                tp=(pos[col]<=-1).sum();fp=(neg[col]<=-1).sum();screens.append(dict(model=model,scope=scope,rule=rule,tp=tp,positive_n=len(pos),fp=fp,negative_n=len(neg),unknown_n=unknown,recall=tp/len(pos) if len(pos) else np.nan,fpr=fp/len(neg) if len(neg) else np.nan))
    pd.DataFrame(met).to_csv(out/'metrics.csv',index=False);pd.DataFrame(screens).to_csv(out/'screening.csv',index=False);pred[pred.cas=='511540-64-0'].to_csv(out/'s12_case.csv',index=False)
    print(pd.DataFrame(met).round(3).to_string(index=False));print(pd.DataFrame(screens).round(3).to_string(index=False));print(pd.Series(fam).value_counts())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--sigma',type=float,default=.5);p.add_argument('--grouped',action='store_true');a=p.parse_args();run(a.data,a.out,a.sigma,a.grouped)
