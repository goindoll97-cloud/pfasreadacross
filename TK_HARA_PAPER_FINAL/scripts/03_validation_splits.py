from _common import *
from pfas_v07 import Data
from pfas_v09 import splits
from sklearn.model_selection import GroupKFold
a,o=setup('03_splits');D=Data(DATA);outer=[];inner=[];audit=[]
for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
 for seed in SEEDS:
  for fold,(tr,te) in enumerate(splits(groups,seed),1):
   assert not set(groups[tr])&set(groups[te]) and not set(D.identity[tr])&set(D.identity[te]);key=dict(split=split,seed=seed,fold=fold);audit.append(dict(**key,train_n=len(tr),test_n=len(te),train_exact=int((~D.r[tr]).sum()),test_exact=int((~D.r[te]).sum()),group_overlap=0,identity_overlap=0))
   for i in te:outer.append(dict(**key,row_id=D.d.row_id[i],group=groups[i],identity=D.identity[i]))
   for f,(aa,bb) in enumerate(GroupKFold(3).split(D.ml[tr],groups=groups[tr]),1):
    assert not set(groups[tr[aa]])&set(groups[tr[bb]]) and not set(D.identity[tr[aa]])&set(D.identity[tr[bb]])
    for i in tr[bb]:inner.append(dict(**key,inner_fold=f,row_id=D.d.row_id[i],group=groups[i]))
write(pd.DataFrame(outer),o/'outer_test_assignment.csv');write(pd.DataFrame(inner),o/'inner_validation_assignment.csv');write(pd.DataFrame(audit),o/'audit.csv')
oldpath=ROOT/'archive/v11/audit_all.csv'
if oldpath.exists():
 old=read(oldpath);new=pd.DataFrame(audit);pd.testing.assert_frame_equal(new.sort_values(['split','seed','fold']).reset_index(drop=True),old[new.columns].sort_values(['split','seed','fold']).reset_index(drop=True),check_dtype=False)
