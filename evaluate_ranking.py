"""Common-support ranking, known reported threshold labels only."""
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import rankdata


def run(folder):
    folder=Path(folder);p=pd.read_csv(folder/'predictions.csv')
    shared=set.intersection(*(set(p[(p.model==m)&p.supported].row_id) for m in ['v03','v04_covariates','v04_local']))
    p=p[p.row_id.isin(shared)&~(p.right&(p.observed_log<-1))].copy()
    p['positive']=(~p.right)&(p.observed_log<=-1);rows=[]
    for m,d in p.groupby('model'):
        pos=d.positive.to_numpy();n=pos.sum();neg=len(pos)-n
        ranks=rankdata(d.p_high);auc=(ranks[pos].sum()-n*(n+1)/2)/(n*neg) if n and neg else float('nan')
        b=d.groupby('p_high').positive.agg(['sum','count']).sort_index(ascending=False);ap=((b['sum'].cumsum()/b['count'].cumsum())*b['sum']).sum()/n if n else float('nan')
        k=min(20,len(d));tp=int(d.sort_values(['p_high','row_id'],ascending=[False,True]).head(k).positive.sum())
        rows.append(dict(model=m,known_n=len(d),positive_n=n,average_precision=ap,roc_auc=auc,top_k=k,top_k_true_positive=tp))
    pd.DataFrame(rows).to_csv(folder/'ranking.csv',index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);run(p.parse_args().folder)
