"""v0.8 exploratory dual-output benchmark, nested grouped validation, S1 only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score
import xgboost as xgb
from pfas_v07 import Data, NAMES, weighted, fit_weights, stratum, gauss, G, median
from pfas_v06 import nbr
from pfas_v05 import likelihood, update, norm

N = NAMES + ['qRidge1','qRidge40','qExact','qSoft','XExact','XSoft']
TH = -1.

def soft_ridge(x,y,r,xt):
    sc=StandardScaler().fit(x);a=np.c_[np.ones(len(x)),sc.transform(x)];at=np.c_[np.ones(len(xt)),sc.transform(xt)]
    def obj(b):
        e=a@b-y;v=np.where(r,np.minimum(e,0),e);w=np.where(r,.25,1.)
        return np.sum(w*v*v)+10*np.sum(b[1:]**2),2*a.T@(w*v)+np.r_[0,20*b[1:]]
    z=minimize(obj,np.r_[np.median(y),np.zeros(a.shape[1]-1)],jac=True,method='L-BFGS-B')
    if not z.success:raise RuntimeError(z.message)
    return at@z.x

def fit(D,tr,te,groups):
    p,ad=D.fit_predict(tr,te,groups);y,r=D.y,D.r
    def desc(i,ref):return nbr(i,ref,D.P,y)[1]
    def feat(rows,ref,leave):return np.c_[D.rich[rows],np.array([desc(i,ref[groups[ref]!=groups[i]] if leave else ref) for i in rows])]
    x=feat(tr,tr,True);xt=feat(te,tr,False);ex=tr[~r[tr]];xe=feat(ex,ex,True);xet=feat(te,ex,False)
    extra=[]
    for alpha in [1,40]:extra.append(make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y[tr]).predict(xt))
    extra.append(make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(xe,y[ex]).predict(xet))
    extra.append(soft_ridge(x,y[tr],r[tr],xt))
    params=dict(max_depth=3,eta=.05,subsample=.85,colsample_bytree=.7,reg_lambda=2,seed=42,nthread=1,tree_method='hist',objective='reg:squarederror')
    dt=xgb.DMatrix(D.ml[te],nthread=1);de=xgb.DMatrix(D.ml[ex],label=y[ex],nthread=1)
    extra.append(xgb.train(params,de,num_boost_round=64).predict(dt))
    da=xgb.DMatrix(D.ml[tr],label=y[tr],nthread=1)
    def obj(pred,d):
        e=pred-d.get_label();w=np.where(r[tr],np.where(e<0,.25,0.0001),1.);return w*e,w
    extra.append(xgb.train(params,da,num_boost_round=64,obj=obj).predict(dt))
    return np.column_stack([p,*extra]),ad

def candidates(p0,p,y,r):
    """Small frozen candidate library; all choices learned on inner OOF only."""
    a={n:p0[:,i] for i,n in enumerate(N) if n!='Adaptive'};b={n:p[:,i] for i,n in enumerate(N) if n!='Adaptive'}
    for name,ix in [('V07Fixed',[0,1,2,3,4]),('PointBlend',[0,1,5,6,7,9]),('SoftBlend',[0,1,2,3,4,8,10]),('AllBlend',list(range(len(N))))]:
        w=fit_weights(p0[:,ix],y,r,penalty=.5);a[name]=weighted(p0[:,ix],w);b[name]=weighted(p[:,ix],w)
    a['MeanFive']=weighted(p0[:,:5],np.ones(5));b['MeanFive']=weighted(p[:,:5],np.ones(5))
    return a,b

def choose(a,y,r):
    ex=~r;known=~(r&(y<TH));pos=(~r)&(y<=TH)
    mse={n:np.mean((z[ex]-y[ex])**2) for n,z in a.items()};best=min(mse,key=mse.get)
    # A second output minimizes point RMSE plus penalty for falling below censored bounds.
    joint={n:mse[n]+.5*np.mean(np.minimum(z[r]-y[r],0)**2) if r.any() else mse[n] for n,z in a.items()};jointbest=min(joint,key=joint.get)
    ap={n:average_precision_score(pos[known],-z[known]) for n,z in a.items()};risk=max(ap,key=ap.get)
    return best,jointbest,risk,mse,joint,ap

def distribution(v,res):
    sd=max(.35,float(np.sqrt(np.mean(res**2))));return gauss(v,sd)

def scenarios(y):return [('clean',y,False),('plus1',y+1,False),('minus1',y-1,False),('plus2',y+2,False),('minus2',y-2,False),('valid_right',y-.5,True),('conflicting_right',y+2,True)]

def fused(p,l,rule):
    if rule=='standard':return norm(p*l)
    if rule=='temper025':return norm(p*l**.25)
    if rule=='conflict10':return update(p,l,.1)[0]
    if rule=='conflict20':return update(p,l,.2)[0]
    raise ValueError(rule)

def run(data,out):
    D=Data(data);y,r=D.y,D.r;rows=[];choices=[];stress=[];reviews=[];refs=[];folds=[]
    rules=['standard','temper025','conflict10','conflict20']
    for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
        for fold,(tr,te) in enumerate(GroupKFold(3).split(D.ml,groups=groups),1):
            p0=np.full((len(tr),len(N)),np.nan);ad0=np.zeros((len(tr),3))
            for a,b in GroupKFold(3).split(D.ml[tr],groups=groups[tr]):p0[b],ad0[b]=fit(D,tr[a],tr[b],groups)
            p,ad=fit(D,tr,te,groups);a,b=candidates(p0,p,y[tr],r[tr]);best,joint,risk,mse,js,aps=choose(a,y[tr],r[tr]);ex=~r[tr];known=~(r[tr]&(y[tr]<TH));pos=(~r[tr])&(y[tr]<=TH)
            for n in a:choices.append(dict(split=split,fold=fold,candidate=n,inner_rmse=np.sqrt(mse[n]),inner_joint=js[n],inner_ap=aps[n],point_selected=n==best,joint_selected=n==joint,risk_selected=n==risk))
            # risk threshold targets >=80% known positive recall on inner reports; not independent calibration
            riskcut=np.quantile(a[risk][pos],.8,method='higher') if pos.any() else TH
            # empirical interval/scale from inner residuals; approximate, not conformal
            res=a[best][ex]-y[tr][ex];width=float(np.quantile(abs(res),.95,method='higher'));sd=max(.35,np.sqrt(np.mean(res**2)))
            # Select fusion rule on balanced stress scenarios using inner OOF predictions only.
            scores={k:[] for k in rules}
            for j in np.flatnonzero(ex):
                pr=gauss(a[best][j],sd)
                for _,v,c in scenarios(y[tr][j]):
                    l=likelihood(G,v,c,.5)
                    for rule in rules:scores[rule].append(abs(median(fused(pr,l,rule))-y[tr][j]))
            fr=min(rules,key=lambda k:np.mean(scores[k]));
            for rule in rules:choices.append(dict(split=split,fold=fold,candidate='fusion_'+rule,inner_stress_mae=np.mean(scores[rule]),fusion_selected=rule==fr))
            for j,i in enumerate(te):
                meta=dict(split=split,fold=fold,row_id=D.d.row_id[i],cas=D.d.cas[i],right=r[i],observed_log=y[i],adaptive_supported=bool(ad[j,2]),top_similarity=ad[j,0],effective_n=ad[j,1],moa=D.moa[i])
                folds.append(dict(**meta,group=groups[i]))
                allmodels=dict(b,PointSelected=b[best],JointSelected=b[joint],RiskSelected=b[risk],Adaptive=p[:,4]);
                for name,z in allmodels.items():rows.append(dict(**meta,model=name,pred_log=z[j],flag=bool(z[j]<=TH) if name!='RiskSelected' else bool(z[j]<=riskcut)))
                pr=gauss(b[best][j],sd);l=likelihood(G,y[i],r[i],.5);q=fused(pr,l,fr);_,conf=update(pr,l,.1)
                reviews.append(dict(**meta,point_model=best,joint_model=joint,risk_model=risk,fusion_rule=fr,point_ec50=10**b[best][j],joint_ec50=10**b[joint][j],risk_score_log=b[risk][j],risk_cut=riskcut,priority=bool(b[risk][j]<=riskcut),interval_low=10**(b[best][j]-width),interval_high=10**(b[best][j]+width),integrated_ec50=10**median(q),conflict_score=conf,reported_high=bool(not r[i] and y[i]<=TH),review=bool(ad[j,2] and conf>=.5 and b[best][j]<y[i]),support_note='analogue_supported' if ad[j,2] else 'ML_only_unverified_domain'))
                ix=tr[np.argsort(-D.P[i,tr],kind='stable')[:5]]
                for k in ix:refs.append(dict(split=split,fold=fold,row_id=D.d.row_id[i],reference=D.d.row_id[k],similarity=D.P[i,k],reference_report=D.d.ec50[k],reference_moa=D.moa[k]))
                if not r[i]:
                    for scenario,v,c in scenarios(y[i]):
                        ll=likelihood(G,v,c,.5)
                        for rule in rules+['selected']:
                            est=median(fused(pr,ll,fr if rule=='selected' else rule));stress.append(dict(**meta,scenario=scenario,rule=rule,estimate_log=est,error=abs(est-y[i])))
            print(split,fold,best,joint,risk,fr,flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p=pd.DataFrame(rows);p.to_csv(out/'predictions.csv',index=False);pd.DataFrame(choices).to_csv(out/'selection.csv',index=False);rev=pd.DataFrame(reviews);rev.to_csv(out/'review.csv',index=False);pd.DataFrame(refs).to_csv(out/'references.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);st=pd.DataFrame(stress);st.to_csv(out/'stress.csv',index=False);st.groupby(['split','scenario','rule']).error.agg(['count','mean']).to_csv(out/'stress_metrics.csv')
    met=[]
    for (split,name),z in p.groupby(['split','model']):
        for scope,b in [('all',z),('common',z[z.adaptive_supported])]:
            a=b.dropna(subset=['pred_log']);e=a[~a.right];hi=e[e.observed_log<=TH];err=e.pred_log-e.observed_log;k=a[~(a.right&(a.observed_log<TH))];pos=(~k.right)&(k.observed_log<=TH);rank=a.sort_values(['pred_log','row_id']).head(20)
            met.append(dict(split=split,model=name,scope=scope,n=len(a),exact_n=len(e),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),r2=r2_score(e.observed_log,e.pred_log),high_mae=abs(hi.pred_log-hi.observed_log).mean(),high_underestimate=(hi.pred_log>hi.observed_log).mean(),right_violation=(a[a.right].pred_log<a[a.right].observed_log).mean(),ap=average_precision_score(pos,-k.pred_log),recall=k.loc[pos,'flag'].mean(),fpr=k.loc[~pos,'flag'].mean(),top20=int(((~rank.right)&(rank.observed_log<=TH)).sum()),top20_unknown=int((rank.right&(rank.observed_log<TH)).sum())))
    m=pd.DataFrame(met);m.to_csv(out/'metrics.csv',index=False);rev[rev.cas=='511540-64-0'].to_csv(out/'s12_case.csv',index=False);print(m.query("model in ['PointSelected','JointSelected','RiskSelected','qRASAR','XGB','Adaptive']").round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
