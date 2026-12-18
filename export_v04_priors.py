"""Mechanism-informed read-across pilot: compound summaries, not raw trials."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.ndimage import gaussian_filter1d
from rdkit import Chem
from pfas_v02 import features, sim, norm
from pfas_v03 import design, fit_cond

# Public IRAC/FRAC classifications, independent of EC50 values; unknown != inactive.
GROUPS={
 'IRAC3A':'acrinathrin|bifenthrin|gamma-cyhalothrin|lambda-cyhalothrin|tefluthrin',
 'IRAC15':'triflumuron|flufenoxuron|lufenuron',
 'IRAC28':'flubendiamide', 'IRAC30':'broflanilide',
 'IRAC2B':'ethiprole', 'IRAC4D':'flupyradifurone', 'IRAC4E':'triflumezopyrim',
 'IRAC22B':'metaflumizone', 'IRAC25A':'cyflumetofen', 'IRAC29':'flonicamid',
 'FRAC7':'flutolanil|isopyrazam|benzovindiflupyr|fluopyram|sedaxane|fluxapyroxad',
}
MAP={n:g for g,names in GROUPS.items() for n in names.split('|')}

def label(name,cas):
    return 'IRAC30' if cas=='2061933-85-3' else MAP.get(name.strip().lower(),'unknown')

def run(data,out,split='identity',sigma=.5):
    d=pd.read_csv(data,dtype=str,keep_default_na=False);N=len(d)
    for col,val in [('source_type','experimental'),('unit','mg/L'),('endpoint','EC50'),('species','Daphnia magna'),('duration_h','48')]:
        if set(d[col])!={val}:raise ValueError(col)
    right=d.ec50.str.startswith('>').to_numpy();y=np.log10([float(v.lstrip('>= ')) for v in d.ec50])
    f=[features(s) for s in d.smiles];keys=[a[0] for a in f]
    if len(set(keys))!=N or not np.isfinite(y).all():raise ValueError('Invalid S1')
    identity=np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s),isomericSmiles=False) for s in d.smiles]);ds=[design(s,a) for s,a in zip(d.smiles,f)]
    fam=np.array([a[0] for a in ds]);X=np.array([a[2] for a in ds]);moa=np.array([label(n,c) for n,c in zip(d.compound_name,d.cas)])
    # No dose or EC50 values are encoded in the mechanism labels.
    Z=np.column_stack([moa!='unknown',np.char.startswith(moa,'IRAC')]+[moa==k for k in sorted(GROUPS)])*1.
    A=np.column_stack([X[:,:-3],Z,X[:,-3:]])
    groups=identity.copy().astype(object)
    if split=='mechanism':
        groups=np.array([m if m!='unknown' else (a if a!='other' else 'other_'+str(sorted(b[3]))) for m,a,b in zip(moa,fam,f)])
        # Preserve connectivity grouping even if labels differ.
        for k in set(identity):
            ix=np.flatnonzero(identity==k)
            if len(ix)>1:groups[ix]=groups[ix[0]]
    g=np.linspace(-8,8,1601);step=g[1]-g[0];S=np.array([[sim(a,b)[1] for b in f] for a in f]);L=[]
    for s in [sigma,3*sigma]:
        z=(y[:,None]-g)/s;L.append(np.exp(np.where(right[:,None],log_ndtr(-z),-.5*z*z-np.log(s*np.sqrt(2*np.pi)))))
    L=.9*L[0]+.1*L[1];rows=[];cache={};analogues=[];priors=[]
    def gauss(mu,sd):return norm(np.exp(-.5*((g-mu)/sd)**2))
    def summary(p):return np.interp([.025,.1,.5,.975],np.cumsum(p),g)
    for i in range(N):
        tr=np.flatnonzero((groups!=groups[i])&(identity!=identity[i]));group=groups[i]
        if group not in cache:cache[group]=[fit_cond(B[tr],y[tr],right[tr],sigma,True) for B in (X,A)]
        neutral,mech=cache[group]
        for model,B,pars in [('v03',X,neutral),('v04_covariates',A,mech),('v04_local',A,mech)]:
            b,sd=pars;mus=B@b;score=S[i].copy()
            if model=='v04_local' and moa[i]!='unknown':
                score=.8*score+.2*(moa==moa[i])
            rank=sorted(tr,key=lambda j:(-score[j],keys[j]));top=score[rank[0]]
            sel=[j for j in rank if score[j]>=max(.45,top-.12)][:8];w=norm(np.maximum(score[sel],1e-8)**4) if sel else np.array([]);eff=1/(w@w) if len(w) else 0
            p=None
            if eff>=2-1e-8:
                parts=[]
                for j in sel:
                    pj=norm(gauss(mus[j],sd)*L[j]);pj=norm(np.interp(g-(mus[i]-mus[j]),g,pj,left=0,right=0));parts.append(norm(gaussian_filter1d(pj,(.25+.9*(1-S[i,j]))/step,mode='constant',cval=0)))
                p=norm(w@np.array(parts))
            if model=='v04_covariates':
                priors.append(p if p is not None else gauss(mus[i],sd))
            variants=[(model,p)]
            if model=='v03':variants.append(('v03_uniform_shift',norm(np.interp(g+.5,g,p,left=0,right=0)) if p is not None else None))
            if model=='v04_local':variants.append(('v04_direct',gauss(mus[i],sd)))
            for name,pred in variants:
                r=dict(row_id=d.row_id[i],cas=d.cas[i],model=name,moa=moa[i],family=fam[i],split_group=group,right=right[i],observed_log=y[i],supported=pred is not None,n_analogues=len(sel),effective_n=eff,same_moa_n=sum(moa[j]==moa[i] and moa[i]!='unknown' for j in sel))
                if pred is not None:
                    q=summary(pred);iq=summary(norm(pred*L[i]));r.update(pred_log=q[2],q10_log=q[1],width=q[3]-q[0],p_high=pred[g<=-1+1e-9].sum(),nll=-np.log(max(pred@L[i],1e-300)),integrated_median=10**iq[2],integrated_q10=10**iq[1])
                rows.append(r)
            analogues.extend(dict(row_id=d.row_id[i],model=model,analogue=d.row_id[j],similarity=S[i,j],score=score[j],weight=a,moa=moa[i],analogue_moa=moa[j],supported=p is not None) for j,a in zip(sel,w))
    pred=pd.DataFrame(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'heldout_priors.npz',grid=g,row_id=d.row_id.to_numpy(dtype=str),p=np.array(priors));pred.to_csv(out/'predictions.csv',index=False);pd.DataFrame(analogues).to_csv(out/'analogues.csv',index=False)
    pd.DataFrame(dict(row_id=d.row_id,cas=d.cas,compound_name=d.compound_name,moa=moa,family=fam,identity=identity,split_group=groups)).to_csv(out/'annotations.csv',index=False)
    local=['v03','v04_covariates','v04_local'];shared=set.intersection(*(set(pred[(pred.model==m)&pred.supported].row_id) for m in local));met=[];screen=[]
    for model,a in pred.groupby('model'):
        for scope,b in [('all',a),('common',a[a.row_id.isin(shared)]),('annotated',a[(a.moa!='unknown')&a.row_id.isin(shared)])]:
            z=b[b.supported];ex=z[~z.right];hi=ex[ex.observed_log<=-1];err=ex.pred_log-ex.observed_log
            met.append(dict(model=model,scope=scope,n=len(z),denominator=len(b),coverage=len(z)/len(b) if len(b) else np.nan,n_exact=len(ex),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),high_n=len(hi),high_mae=(hi.pred_log-hi.observed_log).abs().mean(),high_underestimate=(hi.pred_log>hi.observed_log).mean(),censored_nll=z[z.right].nll.mean(),exact_nll=ex.nll.mean(),median_width=z.width.median()))
            for rule,col in [('median','pred_log'),('q10','q10_log')]:
                pos=z[(~z.right)&(z.observed_log<=-1)];neg=z[((~z.right)&(z.observed_log>-1))|(z.right&(z.observed_log>=-1))];tp=(pos[col]<=-1).sum();fp=(neg[col]<=-1).sum()
                screen.append(dict(model=model,scope=scope,rule=rule,tp=tp,positive_n=len(pos),fp=fp,negative_n=len(neg),unknown_n=len(z)-len(pos)-len(neg),recall=tp/len(pos) if len(pos) else np.nan,fpr=fp/len(neg) if len(neg) else np.nan))
    pd.DataFrame(met).to_csv(out/'metrics.csv',index=False);pd.DataFrame(screen).to_csv(out/'screening.csv',index=False);pred[pred.cas=='511540-64-0'].to_csv(out/'s12_case.csv',index=False)
    print(pd.DataFrame(met).round(3).to_string(index=False));print(pd.DataFrame(screen).round(3).to_string(index=False));print(pd.Series(moa).value_counts())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--split',choices=['identity','mechanism'],default='identity');p.add_argument('--sigma',type=float,default=.5);a=p.parse_args();run(a.data,a.out,a.split,a.sigma)
