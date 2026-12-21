from _common import *
a,o=setup('06_hybrid')
if a.retrain:
 v=repeats('pfas_v09.py','v09');run('pfas_v09.py','--aggregate','--out',v);v=ROOT/'reproduced/raw/v11';v.mkdir(parents=True,exist_ok=True);run('common_pointblend.py','--data',DATA,'--out',v)
r=raw(a,'v11');old=read(raw(a,'v09')/'predictions_all.csv');old=old[old.model.isin(['PointBlend','qExact'])].copy();old['features']='native_v09';old['mode']=np.where(old.model=='qExact','exact','mixed');old['model']='Frozen_'+old.model;old['lower_log']=np.nan;old['upper_log']=np.nan
p=foldfiles(r,'predictions.csv');p=p[p.model=='CommonBlend'];common=read(r/'common_pointblend_predictions.csv');p=pd.concat([p,common,old[common.columns]],ignore_index=True);complete(p);m=metrics(p);write(p,o/'heldout_predictions.csv');write(m,o/'metrics_by_repeat.csv');write(summaries(m),o/'metrics_mean.csv');write(read(r/'common_pointblend_weights.csv'),o/'common_pointblend_weights.csv');sel=foldfiles(r,'selection.csv');write(sel[sel.model=='CommonBlend'],o/'common_blend_weights.csv')
