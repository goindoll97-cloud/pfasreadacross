from _common import *
a,o=setup('09_paper_tables');root=o.parent
p=pd.concat([read(root/'05_baselines/heldout_predictions.csv'),read(root/'06_hybrid/heldout_predictions.csv'),read(root/'07_ablation/common_feature_predictions.csv')],ignore_index=True).drop_duplicates(KEY+['row_id']);complete(p);n=read(root/'07_ablation/native_predictions.csv');complete(n);m=metrics(p);nm=metrics(n);mean=summaries(m);nat=summaries(nm)
main=mean[mean.features.isin(['full','native_similarity','native_v09'])];abl=mean[(mean['mode']=='exact')&mean.model.isin(['Ridge','XGB','SVR'])];write(p,o/'main_predictions_raw.csv');write(m,o/'main_metrics_by_repeat.csv');write(main,o/'Table_1_benchmark.csv');write(abl,o/'Table_2_feature_ablation.csv');write(nat,o/'Table_3_native_ablation.csv');write(main[['split','features','mode','model','high_mae','high_underestimate','ap','recall','fpr','top20','top20_unknown']],o/'Table_4_screening.csv');write(main[['split','features','mode','model','right_violation','rmse','mae']],o/'Table_5_censoring.csv')
checks=[]
for file,new in [('table_1_benchmark.csv',main),('table_2_feature_ablation.csv',abl),('table_3_native_ablation.csv',nat)]:
 path=ROOT/'archive/v11'/file
 if not path.exists():continue
 old=read(path);keys=['split','features','mode','model'];v=old.merge(new,on=keys,how='outer',indicator=True,suffixes=('_old','_new'));cols=[k for k in MET if k+'_old' in v];delta=max((np.nanmax(np.abs(v[k+'_old']-v[k+'_new'])) for k in cols if (v[k+'_old']-v[k+'_new']).notna().any()),default=0);checks.append(dict(table=file,old_rows=len(old),new_rows=len(new),matched_rows=int((v._merge=='both').sum()),max_abs_delta=delta,archive_rounding_tolerance=5.01e-7,pass_check=bool((v._merge=='both').all() and delta<=5.01e-7 and all((v[k+'_old'].isna()==v[k+'_new'].isna()).all() for k in cols))))
write(pd.DataFrame(checks),o/'table_reproduction_check.csv');print(pd.DataFrame(checks).to_string(index=False))
