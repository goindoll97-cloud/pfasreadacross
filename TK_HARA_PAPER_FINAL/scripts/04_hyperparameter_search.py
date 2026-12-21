from _common import *
import json
from publication_benchmark import GRID
a,o=setup('04_hyperparameters')
# Original nested code performs inner tuning AND outer prediction per fold. Stage 05 only summarizes held-out predictions.
if a.retrain:repeats('publication_benchmark.py','v11')
r=raw(a,'v11');ss=foldfiles(r,'selection.csv');write(ss,o/'selected_parameters_by_fold.csv');rows=[]
for rec in ss.to_dict('records'):
 errors=json.loads(rec['inner_mse']);chosen=json.loads(rec['params']);name=rec['model']
 grid=GRID.get(name,[(k,p) for k in (3,10) for p in ((1,2) if name=='GenRA_like' else (0,2))]);
 if not errors:continue
 assert len(grid)==len(errors);j=int(np.argmin(errors));assert json.loads(json.dumps(grid[j]))==chosen
 for i,(v,m) in enumerate(zip(grid,errors)):rows.append(dict(**{k:rec[k] for k in ['split','seed','fold','features','mode','model']},candidate=i+1,params=json.dumps(v),inner_mse=m,inner_rmse=np.sqrt(m),selected=i==j))
write(pd.DataFrame(rows),o/'all_candidate_inner_scores.csv');write(ss.groupby(['split','features','mode','model','params']).size().rename('selected_folds').reset_index(),o/'parameter_selection_frequency.csv')
