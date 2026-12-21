from pathlib import Path
import argparse, sys, os, subprocess
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'src'; sys.path.insert(0,str(SRC if SRC.is_dir() else ROOT.parent))
DATA=ROOT/'data/private/s1_model_input.csv'
SEEDS=(0,19,43); SPLITS=('identity','mechanism')
KEY=['split','seed','features','mode','model']
MET=['mae','rmse','r2','high_mae','high_underestimate','right_violation','ap','recall','fpr','top20','top20_unknown','interval_coverage']
def setup(stage):
 p=argparse.ArgumentParser();p.add_argument('--fresh',action='store_true');p.add_argument('--retrain',action='store_true');a=p.parse_args();a.fresh=a.fresh or a.retrain
 o=ROOT/('reproduced/steps' if a.fresh else 'results')/stage;o.mkdir(parents=True,exist_ok=True);return a,o
def raw(a,v):
 p=ROOT/('reproduced/raw' if a.fresh else 'archive')/v
 if not p.exists():raise FileNotFoundError(f'{p}: run prerequisite stage with --retrain first')
 return p
def run(script,*args): subprocess.run([sys.executable,str(SRC/script if SRC.is_dir() else ROOT.parent/script),*map(str,args)],check=True,cwd=ROOT)
def repeats(script,v):
 out=ROOT/'reproduced/raw'/v;out.mkdir(parents=True,exist_ok=True)
 for s in SPLITS:
  for seed in SEEDS:run(script,'--data',DATA,'--out',out/f'{s}_{seed}','--split',s,'--seed',seed)
 return out
def read(p):return pd.read_csv(p)
def write(d,p):d.to_csv(p,index=False,encoding='utf-8-sig')
def metrics(p):
 from publication_benchmark import metrics as m
 return m(p)
def summaries(m):return m.groupby(['split','features','mode','model'],as_index=False)[MET].mean()
def complete(p):
 assert not p.duplicated(KEY+['row_id']).any()
 n=p.groupby(KEY).size();assert len(n) and (n==204).all()
def foldfiles(r,n):return pd.concat([read(r/f'{s}_{seed}'/n) for s in SPLITS for seed in SEEDS],ignore_index=True)
