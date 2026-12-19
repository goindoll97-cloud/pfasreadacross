# TK-HARA v1.1 — publication benchmark

This branch preserves v1.0 and adds research validation; it does not change the deployed inference engine. No ECOSAR, deep learning, artificial training data, or S12 outcomes. Authorized private S1 input required (204 compound summaries: 120 numerical reports and 84 right-censored reports).

## Reproduce

Install requirements_v10.txt in Python 3.13. From repository root:

```bash
for split in identity mechanism; do
  for seed in 0 19 43; do
    python publication_benchmark.py --data s1_model_input.csv --out results_v11/${split}_${seed} --split "$split" --seed "$seed"
  done
done
python common_pointblend.py --data s1_model_input.csv --out results_v11
python native_ablation.py --data s1_model_input.csv --out results_v11
python publication_benchmark.py --aggregate --out results_v11 --prior v09_predictions_all.csv
```

The optional prior file is the private v0.9 predictions_all.csv. The aggregation checks row IDs, folds, censor status and numerical reports against the new held-out predictions. Native ablation outputs remain separate. The private publication archive has data, prior predictions, all new outputs, mean tables, and detailed methods. Do not publish private data without authorization.

## Design

18 outer folds: three-fold identity and coarse mechanism/family/motif splits repeated with seeds 0, 19 and 43. Inner three-fold group CV selects four predefined configurations per basic model. Numerical-report MSE is the common selection criterion. Identical available inputs for Ridge, RF, SVR and XGB: 2048 Morgan bits, 167 MACCS bits, eight computed physicochemical descriptors, 15 PFAS features, 13 MoA indicators and eight RA features. RA uses top-five references and mean Morgan/MACCS Tanimoto similarity; reference construction excludes the whole query group within training and uses only training references at test time. Constant columns removed and scaler fitted within each training fold. Exact-only and boundary-substitution policies tested separately; AFT handles outcome censoring but its RA inputs retain boundary summaries. Native similarity models maintain their own representation (GenRA-like is not official EPA GenRA). CommonBlend combines tuned Ridge/XGB; CommonPointBlend retains six fixed expert configurations and learns regularized weights. Native v0.9 results are separate because their inputs and training policies differ.

Main ablations use exact-only Ridge/XGB/SVR, retuned with full, fingerprints only, and removal of phys/PFAS/MoA/RA blocks. RF ablations not run. Native qExact ablation added after main result inspection; tests compact native representation, RA inclusion/similarity, MoA and fingerprints. It is exploratory. MoA labels inherited from v04, not independently curated or established Daphnia mechanisms.

## Interpretation

RMSE (identity / mechanism), three-repeat mean:
- Frozen native PointBlend: 0.923 / 1.277
- Frozen native qExact: 0.966 / 1.156
- CommonPointBlend: 0.955 / 1.255
- CommonBlend boundary: 0.958 / 1.276
- Tuned XGB boundary: 0.993 / 1.360

Native ablation (mechanism): tuned native rich+RA 1.201; without MoA 1.405; adding fingerprints 1.352; without RA 1.208. This supports the compact representation and MoA contribution in this dataset, but not large independent RA accuracy gains. MoA annotations may proxy chemical classes and need provenance verification. AFT reduced bound contradiction but increased numerical RMSE. No universal superiority, causal mechanism, actual experimental-error correction, calibrated intervals, regulatory readiness, or independent prospective validation established. Repeated splits on reused S1 are dependent descriptive summaries. q-RASAR and GenRA-like methods are simplified comparators rather than exact official or published implementations.

References: OECD QAF (2023) https://doi.org/10.1787/d96118f6-en; Ghosh et al. (2023) https://doi.org/10.1016/j.aquatox.2023.106776; Banerjee and Roy (2023) https://doi.org/10.1021/acs.chemrestox.2c00374.
