from _common import *
from publication_benchmark import Inputs
from pfas_v04 import GROUPS
from pfas_v06 import nbr
from pfas_v09 import splits
a,o=setup('02_features');I=Inputs(DATA);D=I.D;ids=D.d.row_id
names={'fp':[f'Morgan_{i:04d}' for i in range(2048)]+[f'MACCS_{i:03d}' for i in range(167)],'phys':['MW','MolLogP','TPSA','HBD','HBA','rotatable_bonds','formal_charge','fragment_count'],'pfas':['fluorinated_component_scaled_other','F_atom_fraction','carboxyl','sulfonate','sulfonamide','ether','alcohol','phosphate','aromatic','PFCA','FTCA','PFSA','PFCA_chain_centered','FTCA_chain_centered','PFSA_chain_centered'],'moa':['MoA_known','IRAC_indicator']+sorted(GROUPS),'ra':['RA_weighted_mean_log','RA_weighted_sd_log','RA_max_similarity','RA_mean_similarity','RA_min_similarity','RA_closest_log','RA_min_log','RA_max_log']}
blocks=[];dictionary=[]
for k,cols in names.items():
 dictionary.extend(dict(block=k,feature=c,scope='fold_local' if k=='ra' else 'structure_or_annotation') for c in cols)
 if k!='ra':
  assert I.blocks[k].shape[1]==len(cols);blocks.append(pd.DataFrame(I.blocks[k],columns=cols))
write(pd.concat([ids,*blocks],axis=1),o/'static_features_2251.csv');write(pd.DataFrame(dictionary),o/'feature_dictionary_2259.csv');write(pd.DataFrame(dict(row_id=ids,cas=D.d.cas,name=D.d.compound_name,moa=D.moa,identity=D.identity,mechanism_group=D.mech,annotation_status=np.where(D.moa=='unknown','unknown','inherited_v04_not_independently_verified'))),o/'moa_annotations.csv')
rows=[];refs=[]
for split,groups in [('identity',D.identity),('mechanism',D.mech)]:
 for seed in SEEDS:
  for fold,(tr,te) in enumerate(splits(groups,seed),1):
   for mode in ('exact','boundary'):
    ref=tr[~I.r[tr]] if mode=='exact' else tr
    for role,queries in [('train',ref),('test',te)]:
     for i in queries:
      pool=ref[groups[ref]!=groups[i]] if role=='train' else ref
      ix,z=nbr(i,pool,I.S,I.y,5);key=dict(split=split,seed=seed,fold=fold,mode=mode,role=role,row_id=ids[i]);rows.append(dict(**key,**dict(zip(names['ra'],z))))
      for rank,j in enumerate(ix,1):refs.append(dict(**key,rank=rank,reference_row_id=ids[j],similarity=I.S[i,j],reference_log=I.y[j],reference_right=I.r[j]))
write(pd.DataFrame(rows),o/'outer_fold_RA_features.csv');write(pd.DataFrame(refs),o/'outer_fold_RA_references.csv')
