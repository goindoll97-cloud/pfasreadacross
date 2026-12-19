"""TK-HARA v1.0 research prototype; local inference, no external calls."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors
from pfas_v02 import features, sim, norm
from pfas_v03 import design, fit_cond
from pfas_v04 import GROUPS
from pfas_v05 import likelihood, update
from pfas_v06 import nbr
from pfas_v07 import Data, fit_weights, weighted, gauss, median, G

VERSION='1.0.0-research'
EXPERTS=['qRASAR','XGB','qRidge1','qRidge40','qExact','XExact']
MOTIFS=['carboxyl','sulfonic acid','sulfonamide','ether','alcohol','phosphate','aromatic']
DEFAULT_DATA=Path(__file__).with_name('s1_model_input.csv')

def parse_report(s):
    if s is None or not str(s).strip(): return None
    s=str(s).strip();m=re.fullmatch(r'(>=|>)?\s*([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',s)
    if not m: raise ValueError('EC50 must be positive mg/L: number or >number; other qualifiers not supported.')
    v=float(m[2]);
    if not np.isfinite(v) or not 1e-8<=v<=1e8: raise ValueError('EC50 outside supported numeric grid (1e-8 to 1e8 mg/L).')
    return np.log10(v),bool(m[1])

def query_features(smiles,moa):
    m=Chem.MolFromSmiles(smiles)
    if m is None or not m.GetNumAtoms():raise ValueError('Invalid SMILES.')
    # Screening heuristic, not a formal PFAS regulatory identification.
    if not any(a.GetAtomicNum()==6 and a.GetTotalNumHs()==0 and a.GetHybridization()==Chem.HybridizationType.SP3 and sum(b.GetAtomicNum()==9 for b in a.GetNeighbors()) in (2,3) and all(b.GetAtomicNum() not in (1,17,35,53) for b in a.GetNeighbors()) for a in m.GetAtoms()):raise ValueError('Outside supported PFAS structural screen (CF2/CF3).')
    f=features(smiles);fam,n,x=design(smiles,f);z=[moa!='unknown',moa.startswith('IRAC')]+[moa==k for k in sorted(GROUPS)]
    a=np.r_[x[:-3],z,x[-3:]].astype(float)
    rich=np.r_[a[1:],Descriptors.MolLogP(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m),Descriptors.NumRotatableBonds(m)]
    ml=np.r_[rich,list(f[1]),list(f[2])]
    return f,fam,n,a,rich,ml

class Engine:
    def __init__(self,data):
        self.path=Path(data);self.D=Data(data);self.d=self.D.d;self.fs=[features(s) for s in self.d.smiles];self.hash=hashlib.sha256(self.path.read_bytes()).hexdigest();self.cache={}
    def fit_experts(self,tr):
        D=self.D;y=D.y;r=D.r;ex=tr[~r[tr]]
        def matrix(rows,ref):return np.c_[D.rich[rows],np.array([nbr(i,ref[D.identity[ref]!=D.identity[i]],D.P,y)[1] for i in rows])]
        a=matrix(tr,tr);e=matrix(ex,ex)
        rr=[make_pipeline(StandardScaler(),Ridge(alpha=k)).fit(a,y[tr]) for k in (10,1,40)]
        qe=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(e,y[ex])
        params=dict(max_depth=3,eta=.05,subsample=.85,colsample_bytree=.7,reg_lambda=2,seed=42,nthread=1,tree_method='hist',objective='reg:squarederror')
        xx=[xgb.train(params,xgb.DMatrix(D.ml[ix],label=y[ix],nthread=1),num_boost_round=64) for ix in (tr,ex)]
        return rr,qe,xx
    def predict_experts(self,tr,models,rich,ml,P):
        D=self.D;rr,qe,xx=models;ex=tr[~D.r[tr]]
        def row(s,ref):
            ix=ref[np.argsort(-s[ref],kind='stable')[:5]];w=norm(np.maximum(s[ix],1e-8));v=D.y[ix];mu=w@v
            return [mu,np.sqrt(w@((v-mu)**2)),s[ix[0]],s[ix].mean(),s[ix[-1]],v[0],v.min(),v.max()]
        a=np.array([np.r_[x,row(s,tr)] for x,s in zip(rich,P)]);e=np.array([np.r_[x,row(s,ex)] for x,s in zip(rich,P)]);dt=xgb.DMatrix(ml,nthread=1)
        return np.column_stack([rr[0].predict(a),xx[0].predict(dt),rr[1].predict(a),rr[2].predict(a),qe.predict(e),xx[1].predict(dt)])
    def prepare(self,excluded=()):
        key=tuple(excluded)
        if key in self.cache:return self.cache[key]
        D=self.D;tr=np.setdiff1d(np.arange(len(self.d)),key);y=D.y;r=D.r
        oof=np.zeros((len(tr),6))
        for a,b in GroupKFold(3).split(D.ml[tr],groups=D.identity[tr]):
            ia,ib=tr[a],tr[b];oof[b]=self.predict_experts(ia,self.fit_experts(ia),D.rich[ib],D.ml[ib],D.P[ib])
        w=fit_weights(oof,y[tr],r[tr],penalty=.5);v=weighted(oof,w);ex=~r[tr];pos=ex&(y[tr]<=-1)
        residual=v[ex]-y[tr][ex];width=float(np.quantile(abs(residual),.95,method='higher'));sd=max(.35,float(np.sqrt(np.mean(residual**2))));cut=float(np.quantile(v[pos],.8,method='higher'))
        b,s=fit_cond(D.A[tr],y[tr],r[tr],.5,True);mus=D.A@b;local={j:norm(gauss(mus[j],s)*D.L[j]) for j in tr}
        result=(tr,self.fit_experts(tr),w,width,sd,cut,b,mus,local)
        if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
        self.cache[key]=result;return result
    def assess(self,smiles,report='',name='',cas='',moa='',moa_source=''):
        obs=parse_report(report);m=Chem.MolFromSmiles(smiles)
        if m is None or not m.GetNumAtoms():raise ValueError('Invalid SMILES.')
        canonical=Chem.MolToSmiles(m);identity=Chem.MolToSmiles(m,isomericSmiles=False);D=self.D
        exact=[j for j,f in enumerate(self.fs) if f[0]==canonical];excluded=tuple(np.flatnonzero(D.identity==identity));match=exact[0] if exact else None
        if moa and (moa not in GROUPS or not moa_source.strip()):raise ValueError('Manual MoA needs a supported code and a source.')
        if moa:source='user supplied: '+moa_source
        elif match is not None and D.moa[match]!='unknown':moa=D.moa[match];source='S1 curated IRAC/FRAC label; not proof of Daphnia mechanism'
        else:moa='unknown';source='not assigned'
        f,fam,n,a,rich,ml=query_features(smiles,moa)
        tr,models,w,width,sd,cut,b,mus,local=self.prepare(excluded);P=np.array([sim(f,g)[1] for g in self.fs]);p=self.predict_experts(tr,models,rich[None,:],ml[None,:],P[None,:])[0];point=float(p@w)
        rank=tr[np.argsort(-P[tr],kind='stable')];top=float(P[rank[0]]);ix=rank[P[rank]>=max(.45,top-.12)][:8];ww=norm(np.maximum(P[ix],1e-8)**4) if len(ix) else np.array([]);eff=float(1/(ww@ww)) if len(ww) else 0.;support=eff>=2-1e-8
        ap=None
        if support:
            parts=[norm(gaussian_filter1d(norm(np.interp(G-(a@b-mus[j]),G,local[j],left=0,right=0)),(.25+.9*(1-P[j]))/.01,mode='constant',cval=0)) for j in ix];ap=10**median(norm(ww@np.array(parts)))
        refs=[]
        for j in dict.fromkeys([*rank[:5],*ix]):
            k=np.flatnonzero(ix==j);refs.append(dict(name=self.d.compound_name[j],cas=self.d.cas[j],row_id=self.d.row_id[j],similarity=float(P[j]),reported_ec50=self.d.ec50[j],moa=str(D.moa[j]),selected=bool(len(k) and support),weight=float(ww[k[0]]) if len(k) and support else None))
        out=dict(version=VERSION,endpoint='Daphnia magna 48-h EC50 (mg/L)',name=name or (self.d.compound_name[match] if match is not None else ''),cas=cas or (self.d.cas[match] if match is not None else ''),canonical_smiles=canonical,training_sha256=self.hash,training_n=len(tr),excluded_reference_ids=[self.d.row_id[j] for j in excluded],stored_report=self.d.ec50[match] if match is not None else None,input_report=report or None,point_ec50=10**point,qexact_ec50=10**p[4],approx_interval_mg_L=[10**(point-width),10**(point+width)],interval_note='Approximate internal residual interval; not externally calibrated.',screen_cut_mg_L=10**cut,screen_flag=bool(point<=cut),analogue_supported=bool(support),top_similarity=top,effective_n=eff,adaptive_ec50=ap,moa=moa,moa_source=source,pfas_family=fam,fluorinated_component=f[4],motifs=[MOTIFS[j] for j in sorted(f[3])],molecular_weight=f[6],computed_logP=float(rich[-4]),experts={k:dict(ec50=10**float(v),weight=float(we)) for k,v,we in zip(EXPERTS,p,w)},references=refs,domain_note='Analogue support is not validated prediction domain.' if support else 'ML-only estimate; analogue evidence insufficient; manual review required.',status='Research screening only; not regulatory classification or replacement of experimental data.')
        stored=parse_report(out['stored_report']);stored_high=bool(stored is not None and not stored[1] and stored[0]<=-1);out['stored_high']=stored_high
        if obs is not None:
            y,r=obs;pr=gauss(point,sd);l=likelihood(G,y,r,.5);_,conf=update(pr,l,.1);high=bool(not r and y<=-1);out.update(standard_ec50=10**median(norm(pr*l)),sensitivity_ec50=10**median(norm(pr*l**.25)),conflict_score=float(conf),reported_high=high,review_flag=bool(support and conf>=.5 and point<y),priority=bool(stored_high or high or point<=cut or (support and conf>=.5 and point<y)))
        else:out.update(standard_ec50=None,sensitivity_ec50=None,conflict_score=None,reported_high=False,review_flag=False,priority=bool(stored_high or point<=cut))
        return out

def batch(engine,path):
    d=pd.read_csv(path,dtype=str,keep_default_na=False);out=[]
    if 'smiles' not in d:raise ValueError('CSV requires smiles column')
    for i,r in d.iterrows():
        try:out.append(dict(input_row=int(i)+1,**engine.assess(r.smiles,r.get('ec50',''),r.get('name',''),r.get('cas',''),r.get('moa',''),r.get('moa_source',''))))
        except ValueError as e:out.append(dict(input_row=int(i)+1,error=str(e)))
    good=sorted([x for x in out if 'error' not in x],key=lambda x:(x['qexact_ec50'],x['input_row']))
    for i,x in enumerate(good,1):x['qexact_rank']=i;x['top20']=i<=20
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default=str(DEFAULT_DATA));p.add_argument('--smiles');p.add_argument('--ec50',default='');p.add_argument('--name',default='');p.add_argument('--cas',default='');p.add_argument('--moa',default='');p.add_argument('--moa-source',default='');p.add_argument('--batch');p.add_argument('--out');p.add_argument('--serve',action='store_true');p.add_argument('--port',type=int,default=8765);a=p.parse_args();e=Engine(a.data)
    if a.serve:
        from tk_hara_web import serve
        serve(e,a.port);return
    if not a.smiles and not a.batch:p.error('provide --smiles, --batch or --serve')
    v=batch(e,a.batch) if a.batch else e.assess(a.smiles,a.ec50,a.name,a.cas,a.moa,a.moa_source);s=json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)
    if a.out:Path(a.out).write_text(s+'\n',encoding='utf-8')
    else:print(s)
if __name__=='__main__':main()
