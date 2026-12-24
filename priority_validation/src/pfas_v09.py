"""v0.9 frozen candidates; repeated grouped nested CV on S1 only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, r2_score
from pfas_v07 import Data, fit_weights, weighted, gauss, median, G
from pfas_v08 import fit, scenarios, fused
from pfas_v05 import likelihood, update

SEEDS=[0,19,43]
RULES=['structure','standard','temper025','conflict10','conflict20']

def splits(groups,seed):
    if seed==0:
        yield from GroupKFold(3).split(np.zeros(len(groups)),groups=groups);return
    rng=np.random.default_rng(seed);u,c=np.unique(groups,return_counts=True)
    order=np.argsort(-c*rng.uniform(.65,1.35,len(u)));bins=[[],[],[]];sizes=np.zeros(3,int)
    for k in order:
        j=int(rng.choice(np.flatnonzero(sizes==sizes.min())));bins[j].append(u[k]);sizes[j]+=c[k]
    for b in bins:
        test=np.isin(groups,b);yield np.flatnonzero(~test),np.flatnonzero(test)

def models(p0,p,y,r):
    a={n:p0[:,j] for n,j in [('qRASAR',0),('XGB',1),('qExact',7)]};b={n:p[:,j] for n,j in [('qRASAR',0),('XGB',1),('qExact',7)]}
    for name,ix in [('PointBlend',[0,1,5,6,7,9]),('FixedFive',[0,1,2,3,4])]:
        w=fit_weights(p0[:,ix],y,r,penalty=.5);a[name]=weighted(p0[:,ix],w);b[name]=weighted(p[:,ix],w)
    a['MeanFive']=weighted(p0[:,:5],np.ones(5));b['MeanFive']=weighted(p[:,:5],np.ones(5));return a,b

def run(data,out,split,seed):
    D=Data(data);y,r=D.y,D.r;groups=D.identity if split=='identity' else D.mech
    rows=[];audits=[];stress=[];reviews=[];refs=[]
    for fold,(tr,te) in enumerate(splits(groups,seed),1):
        p0=np.full((len(tr),11),np.nan)
        for a,b in GroupKFold(3).split(D.ml[tr],groups=groups[tr]):p0[b],_=fit(D,tr[a],tr[b],groups)
        p,ad=fit(D,tr,te,groups);a,b=models(p0,p,y[tr],r[tr]);ex=~r[tr];pos=ex&(y[tr]<=-1)
        if not pos.any():raise ValueError('No inner positives')
        cuts={n:np.quantile(z[pos],.8,method='higher') for n,z in a.items()}
        res=a['PointBlend'][ex]-y[tr][ex];width=np.quantile(abs(res),.95,method='higher');sd=max(.35,np.sqrt(np.mean(res**2)))
        audits.append(dict(split=split,seed=seed,fold=fold,train_n=len(tr),test_n=len(te),train_high=int(pos.sum()),test_high=int(((~r[te])&(y[te]<=-1)).sum()),overlap_groups=len(set(groups[tr])&set(groups[te])),overlap_identity=len(set(D.identity[tr])&set(D.identity[te])),point_width=width))
        for j,i in enumerate(te):
            meta=dict(split=split,seed=seed,fold=fold,row_id=D.d.row_id[i],cas=D.d.cas[i],group=groups[i],right=r[i],observed_log=y[i],adaptive_supported=bool(ad[j,2]),top_similarity=ad[j,0],effective_n=ad[j,1])
            for n,z in b.items():rows.append(dict(**meta,model=n,pred_log=z[j],cut=cuts[n],flag=z[j]<=cuts[n]))
            point=b['PointBlend'][j];pr=gauss(point,sd);l=likelihood(G,y[i],r[i],.5);_,conf=update(pr,l,.1)
            reviews.append(dict(**meta,point_log=point,risk_log=b['MeanFive'][j],risk_flag=b['MeanFive'][j]<=cuts['MeanFive'],interval_low_log=point-width,interval_high_log=point+width,standard_log=median(fused(pr,l,'standard')),sensitivity_log=median(fused(pr,l,'temper025')),conflict_score=conf,review_flag=bool(ad[j,2] and conf>=.5 and point<y[i]),reported_high=bool(not r[i] and y[i]<=-1)))
            for k in tr[np.argsort(-D.P[i,tr],kind='stable')[:5]]:refs.append(dict(split=split,seed=seed,fold=fold,row_id=D.d.row_id[i],reference=D.d.row_id[k],similarity=D.P[i,k],reference_report=D.d.ec50[k]))
            if not r[i]:
                for scenario,v,c in scenarios(y[i]):
                    ll=likelihood(G,v,c,.5)
                    for rule in RULES:
                        z=point if rule=='structure' else median(fused(pr,ll,rule));stress.append(dict(**meta,scenario=scenario,rule=rule,error=abs(z-y[i])))
        print(split,seed,fold,'done',flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for name,z in [('predictions',rows),('audit',audits),('stress',stress),('review',reviews),('references',refs)]:pd.DataFrame(z).to_csv(out/(name+'.csv'),index=False)

def aggregate(root):
    root=Path(root);dirs=sorted(d for d in root.iterdir() if d.is_dir() and all((d/(n+'.csv')).is_file() and (d/(n+'.csv')).stat().st_size>0 for n in ['predictions','audit','stress','review','references']))
    def load(n):return pd.concat([pd.read_csv(d/(n+'.csv')) for d in dirs],ignore_index=True)
    p=load('predictions');rev=load('review');st=load('stress');audit=load('audit');m=[]
    assert (audit[['overlap_groups','overlap_identity']]==0).all().all()
    for (split,seed,n),a in p.groupby(['split','seed','model']):
        assert len(a)==204 and a.row_id.nunique()==204
        e=a[~a.right];h=e[e.observed_log<=-1];err=e.pred_log-e.observed_log;k=a[~(a.right&(a.observed_log<-1))];pos=(~k.right)&(k.observed_log<=-1);rank=a.sort_values(['pred_log','row_id']).head(20)
        m.append(dict(split=split,seed=seed,model=n,n=len(a),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),r2=r2_score(e.observed_log,e.pred_log),high_mae=abs(h.pred_log-h.observed_log).mean(),right_violation=(a[a.right].pred_log<a[a.right].observed_log).mean(),ap=average_precision_score(pos,-k.pred_log),recall=k.loc[pos,'flag'].mean(),fpr=k.loc[~pos,'flag'].mean(),top20=int(((~rank.right)&(rank.observed_log<=-1)).sum()),top20_unknown=int((rank.right&(rank.observed_log<-1)).sum()),flag_n=int(a.flag.sum())))
    met=pd.DataFrame(m);met.to_csv(root/'metrics_by_repeat.csv',index=False);met.groupby(['split','model'])[met.select_dtypes('number').columns.difference(['seed'])].agg(['mean','std','min','max']).to_csv(root/'metrics_summary.csv')
    st.groupby(['split','seed','scenario','rule']).error.mean().to_csv(root/'stress_by_repeat.csv');st.groupby(['split','scenario','rule']).error.mean().to_csv(root/'stress_summary.csv')
    rev['covered']=(rev.observed_log>=rev.interval_low_log)&(rev.observed_log<=rev.interval_high_log);rev['abs_error']=abs(rev.point_log-rev.observed_log)
    e=rev[~rev.right];e.groupby(['split','seed','adaptive_supported']).agg(n=('row_id','size'),mae=('abs_error','mean'),coverage=('covered','mean')).to_csv(root/'domain_by_repeat.csv')
    rev.to_csv(root/'review_all.csv',index=False);p.to_csv(root/'predictions_all.csv',index=False);audit.to_csv(root/'audit_all.csv',index=False)
    print(met.groupby(['split','model'])[['rmse','high_mae','right_violation','recall','fpr','top20']].mean().round(3).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--out',required=True);p.add_argument('--split',choices=['identity','mechanism']);p.add_argument('--seed',type=int,default=0);p.add_argument('--aggregate',action='store_true');a=p.parse_args();aggregate(a.out) if a.aggregate else run(a.data,a.out,a.split,a.seed)
