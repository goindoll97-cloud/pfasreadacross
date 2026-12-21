from _common import *
a,o=setup('07_ablation');r=raw(a,'v11')
if a.retrain:run('native_ablation.py','--data',DATA,'--out',r)
p=foldfiles(r,'predictions.csv');p=p[(p['mode']=='exact')&p.model.isin(['Ridge','XGB','SVR'])];native=read(r/'native_ablation_predictions.csv');complete(p);complete(native);m=metrics(p);n=metrics(native);write(p,o/'common_feature_predictions.csv');write(native,o/'native_predictions.csv');write(m,o/'common_feature_metrics_by_repeat.csv');write(n,o/'native_metrics_by_repeat.csv');write(summaries(m),o/'common_feature_metrics_mean.csv');write(summaries(n),o/'native_metrics_mean.csv');write(read(r/'native_ablation_selection.csv'),o/'native_selected_parameters.csv')
