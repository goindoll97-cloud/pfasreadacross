"""v0.2: fold-local censored empirical Bayes versus v0.1 flat prior.
S1 compound summaries, mg/L; does not establish true experimental EC50.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator


def norm(p):
    return p / p.sum()


def features(s):
    m = Chem.MolFromSmiles(s)
    if m is None: raise ValueError(f'Invalid SMILES: {s}')
    atoms = list(m.GetAtoms())
    fc = {a.GetIdx() for a in atoms if a.GetAtomicNum()==6 and not a.GetIsAromatic() and any(b.GetAtomicNum()==9 for b in a.GetNeighbors())}
    largest = 0
    while fc:
        todo=[fc.pop()]; n=0
        while todo:
            a=todo.pop(); n+=1
            for b in m.GetAtomWithIdx(a).GetNeighbors():
                if b.GetIdx() in fc: fc.remove(b.GetIdx()); todo.append(b.GetIdx())
        largest=max(largest,n)
    motifs=['[CX3](=[OX1])[OX2H1,OX1-]','[SX4](=[OX1])(=[OX1])[OX2H1,OX1-]','[SX4](=[OX1])(=[OX1])[NX3]','[#6]-[OX2]-[#6]','[CX4]-[OX2H1]','[PX4](=[OX1])[OX2H1,OX1-]','a']
    return (Chem.MolToSmiles(m),rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048).GetFingerprint(m),MACCSkeys.GenMACCSKeys(m),{i for i,q in enumerate(motifs) if m.HasSubstructMatch(Chem.MolFromSmarts(q))},largest,sum(a.GetAtomicNum()==9 for a in atoms)/len(atoms),Descriptors.MolWt(m),Chem.GetFormalCharge(m),len(Chem.GetMolFrags(m)))


def sim(a,b):
    m=DataStructs.TanimotoSimilarity(a[1],b[1]); k=DataStructs.TanimotoSimilarity(a[2],b[2]); u=a[3]|b[3]
    head=len(a[3]&b[3])/len(u) if u else .5
    desc=(np.exp(-abs(a[6]-b[6])/200)+np.exp(-abs(a[5]-b[5])/.2)+np.exp(-abs(a[7]-b[7]))+float(a[8]==b[8]))/4
    return m,.30*m+.15*k+.25*head+.20*np.exp(-abs(a[4]-b[4])/3)+.10*desc


def fit_population(y,right,sigma):
    # Observational marginal from latent Gaussian and robust Gaussian errors.
    def objective(par):
        mu,sd=par
        def term(s):
            v=np.hypot(sd,s); z=(y-mu)/v
            return np.where(right,ndtr(-z),np.exp(-z*z/2)/(v*np.sqrt(2*np.pi)))
        return -np.log(np.maximum(.9*term(sigma)+.1*term(3*sigma),1e-300)).sum()
    fit=minimize(objective,[np.median(y),2.],bounds=[(-8,8),(.3,5)],method='L-BFGS-B')
    if not fit.success: raise RuntimeError(fit.message)
    return fit.x


def run(data,out,sigma=.5,extent=8):
    d=pd.read_csv(data,dtype=str,keep_default_na=False); n=len(d)
    if len(set(d.row_id))!=n or set(d.source_type)!={'experimental'} or set(d.unit)!={'mg/L'} or set(d.species)!={'Daphnia magna'} or set(d.duration_h)!={'48'} or set(d.endpoint)!={'EC50'}: raise ValueError('Expected unique experimental D. magna 48 h EC50 rows in mg/L')
    # This adapter is specifically for S1: exact and right-censored records only.
    right=d.ec50.str.startswith('>').to_numpy(); y=np.log10(np.array([float(v.lstrip('>= ')) for v in d.ec50]))
    if not np.isfinite(y).all(): raise ValueError('Invalid EC50')
    f=[features(s) for s in d.smiles]; keys=[a[0] for a in f]
    if len(set(keys))!=n: raise ValueError('S1 must have one row per canonical structure')
    groups=d.get('split_group',pd.Series(keys)).replace('',np.nan).fillna(pd.Series(keys)).to_numpy()
    g=np.linspace(-extent,extent,round(200*extent)+1); step=g[1]-g[0]
    def lik(s):
        z=(y[:,None]-g[None,:])/s
        return np.where(right[:,None],ndtr(-z),np.exp(-z*z/2)/(s*np.sqrt(2*np.pi)))
    L=.9*lik(sigma)+.1*lik(3*sigma)
    S=np.array([[sim(a,b) for b in f] for a in f]); rows=[]; analogues=[]
    def summary(p):
        q=np.interp([.025,.5,.975],np.cumsum(p),g)
        return q,float(p[g<=-1+1e-9].sum())
    for i in range(n):
        train=np.flatnonzero(groups!=groups[i]); mu,sd=fit_population(y[train],right[train],sigma)
        pop=norm(np.exp(-.5*((g-mu)/sd)**2)); flat=np.ones(len(g))/len(g)
        for scheme,k in [('morgan',0),('adaptive',1)]:
            ranked=sorted(train,key=lambda j:(-S[i,j,k],keys[j])); top=S[i,ranked[0],k]
            sel=ranked[:5] if k==0 else [j for j in ranked if S[i,j,k]>=max(.45,top-.12)][:8]
            w=norm(np.maximum(S[i,sel,k],1e-8)**4) if sel else np.array([]); eff=1/(w@w) if len(w) else 0
            supported=bool(sel) and (k==0 or eff>=2-1e-8)
            for version,base in [('v01',flat),('v02',pop)]:
                r=dict(row_id=d.row_id[i],cas=d.cas[i],scheme=scheme,version=version,sigma=sigma,extent=extent,right=right[i],observed_log=y[i],supported=supported,n_analogues=len(sel),effective_n=eff,pop_mu=mu,pop_sd=sd)
                ex,eh=summary(norm(base*L[i])); r.update(experiment_median=10**ex[1],experiment_width_log=ex[2]-ex[0])
                if supported:
                    parts=[norm(gaussian_filter1d(norm(base*L[j]),(.25+.9*(1-S[i,j,k]))/step,mode='constant',cval=0)) for j in sel]
                    p=norm(w@np.array(parts)); q,h=summary(p); iq,ih=summary(norm(p*L[i]))
                    r.update(pred_log=q[1],lower=10**q[0],upper=10**q[2],width_log=q[2]-q[0],p_high=h,nll=-np.log(max(p@L[i],1e-300)),integrated_median=10**iq[1],integrated_lower=10**iq[0],integrated_upper=10**iq[2],integrated_p_high=ih)
                    if d.row_id[i]=='S1_174':
                        analogues.extend(dict(version=version,scheme=scheme,neighbor=d.row_id[j],similarity=S[i,j,k],weight=a,reported=d.ec50[j]) for j,a in zip(sel,w))
                rows.append(r)
    pred=pd.DataFrame(rows); metrics=[]
    shared=set(pred.loc[(pred.scheme=='adaptive')&pred.supported,'row_id'])
    for (ver,scheme),a in pred.groupby(['version','scheme']):
        for scope,b in [('all_supported',a),('common_supported',a[a.row_id.isin(shared)])]:
            z=b[b.supported]; e=z[~z.right]; c=z[z.right]; h=e[e.observed_log<=-1]; err=e.pred_log-e.observed_log
            metrics.append(dict(version=ver,scheme=scheme,scope=scope,sigma=sigma,extent=extent,n=len(z),coverage=len(z)/n,n_exact=len(e),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),high_n=len(h),high_mae=(h.pred_log-h.observed_log).abs().mean(),high_underestimate=(h.pred_log>h.observed_log).mean(),censored_nll=c.nll.mean(),exact_nll=e.nll.mean(),median_width_log=z.width_log.median(),censored_width_log=c.width_log.median()))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/'predictions.csv',index=False); pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    pred[pred.row_id=='S1_174'].to_csv(out/'s12_case.csv',index=False);pd.DataFrame(analogues).to_csv(out/'s12_analogues.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--sigma',type=float,default=.5);p.add_argument('--extent',type=float,default=8);a=p.parse_args()
    run(a.data,a.out,a.sigma,a.extent)
