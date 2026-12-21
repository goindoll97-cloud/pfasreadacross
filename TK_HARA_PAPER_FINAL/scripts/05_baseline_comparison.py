from _common import *
a,o=setup('05_baselines');p=foldfiles(raw(a,'v11'),'predictions.csv');p=p[p.features.isin(['full','native_similarity'])&~p.model.isin(['CommonBlend'])];complete(p);m=metrics(p);write(p,o/'heldout_predictions.csv');write(m,o/'metrics_by_repeat.csv');write(summaries(m),o/'metrics_mean.csv')
