"""v0.5: conflict-aware Bayesian updating of held-out v04-C priors."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr


def likelihood(g,y,right,sigma):
    def l(s):
        z=(y-g)/s
        return ndtr(-z) if right else np.exp(-z*z/2)/(s*np.sqrt(2*np.pi))
    return .9*l(sigma)+.1*l(3*sigma)


def norm(p):
    return p/p.sum()


def update(p,l,e):
    z=p@l; b=l.mean()
    return norm(p*((1-e)*l+e*b)), e*b/((1-e)*z+e*b)


def summary(g,p):
    q=np.interp([.025,.1,.5,.975],np.cumsum(p),g)
    return dict(log_median=q[2],ec50_median=10**q[2],ec50_q10=10**q[1],lower=10**q[0],upper=10**q[3],width_log=q[3]-q[0],p_high=p[g<=-1+1e-9].sum())


def run(folder,sigma=.5):
    folder=Path(folder); a=np.load(folder/'heldout_priors.npz',allow_pickle=False);g=a['grid'];prior=a['p'];ids=a['row_id'];d=pd.read_csv(folder/'predictions.csv',dtype={'cas':str});d=d[d.model=='v04_covariates'].set_index('row_id').loc[ids].reset_index()
    if len(d)!=len(prior) or not np.allclose(prior.sum(axis=1),1):raise ValueError('Invalid prior data')
    actual=[];stress=[]
    def variants(p,v,r):
        l=likelihood(g,v,r,sigma)
        yield 'structure_only',p,np.nan
        yield 'v04_standard',norm(p*l),0.
        yield 'fixed_temper_025',norm(p*l**.25),np.nan
        for e in [.05,.10,.20]:
            q,w=update(p,l,e);yield f'v05_e{int(e*100):02d}',q,w
    for i,r in d.iterrows():
        p=prior[i];y=r.observed_log;right=bool(r.right);supported=bool(r.supported)
        meta=dict(row_id=r.row_id,cas=r.cas,moa=r.moa,right=right,observed_log=y,analogue_supported=supported,effective_n=r.effective_n)
        for model,q,bad in variants(p,y,right):
            actual.append(dict(**meta,model=model,diagnostic_only=not supported,unreliable_channel_probability=bad,review_flag=bool(supported and np.isfinite(bad) and bad>=.5),**summary(g,q)))
        if not right:
            scenarios=[('clean',y,False),('exact_plus1',y+1,False),('exact_minus1',y-1,False),('exact_plus2',y+2,False),('exact_minus2',y-2,False),('valid_right',y-.5,True),('conflicting_right',y+2,True)]
            for scenario,v,c in scenarios:
                for model,q,bad in variants(p,v,c):
                    stress.append(dict(**meta,scenario=scenario,synthetic_report_log=v,synthetic_right=c,model=model,unreliable_channel_probability=bad,**summary(g,q)))
    a=pd.DataFrame(actual);s=pd.DataFrame(stress)
    # Screening safeguards are separate from latent estimates; never overwrite the original report.
    a['reported_high']=(~a.right)&(a.observed_log<=-1)
    a['protect_reported_high']=a.reported_high
    a['priority_review']=a.review_flag & (a.log_median<a.observed_log)
    a['screen_high_or_review']=a.reported_high | a.priority_review | (a.analogue_supported & (a.ec50_q10<=.1))
    a.to_csv(folder/'actual_updates.csv',index=False);s.to_csv(folder/'stress_predictions.csv',index=False);a[a.cas=='511540-64-0'].to_csv(folder/'v05_s12_case.csv',index=False)
    rows=[]
    for (scenario,model),z in s.groupby(['scenario','model']):
        for scope,t in [('supported',z[z.analogue_supported]),('direct_diagnostic',z[~z.analogue_supported])]:
            err=t.log_median-t.observed_log;hi=t[t.observed_log<=-1];neg=t[t.observed_log>-1]
            rows.append(dict(scenario=scenario,model=model,scope=scope,n=len(t),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),high_n=len(hi),high_mae=(hi.log_median-hi.observed_log).abs().mean(),high_underestimate=(hi.log_median>hi.observed_log).mean(),proxy_interval_coverage=((10**t.observed_log>=t.lower)&(10**t.observed_log<=t.upper)).mean(),median_width=t.width_log.median(),high_recall_q10=(hi.ec50_q10<=.1).mean(),fpr_q10=(neg.ec50_q10<=.1).mean(),flag_rate=(t.unreliable_channel_probability>=.5).mean() if model.startswith('v05') else np.nan))
    pd.DataFrame(rows).to_csv(folder/'stress_metrics.csv',index=False)
    print(pd.DataFrame(rows).query("scope=='supported' and model in ['v04_standard','v05_e10','structure_only']").round(3).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--sigma',type=float,default=.5);a=p.parse_args();run(a.folder,a.sigma)
