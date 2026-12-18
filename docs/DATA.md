# Data contract

Target: Daphnia magna, 48 h EC50, mg/L; one row per original experimental observation, not one per substance. CSV UTF-8 or XLSX first sheet. Preserve original values and source references. Do not publish unpublished raw data in this public repo.

Required columns:

| Column | Meaning |
|---|---|
| row_id | Unique original record identifier |
| smiles | Original substance structure; salts and mixtures require review |
| ec50 | Original numeric value with any qualifier, e.g. 10, >100, <0.1, 10~50 |
| unit | mg/L (convert explicitly before use, retain original value/unit separately) |
| species | Daphnia magna |
| duration_h | 48 |
| endpoint | EC50 (do not combine LC50, NOEC, etc.) |
| source_type | experimental or synthetic, never mixed |

Optional: CAS, compound name, study_id (same underlying study ID across databases), source/reference/DOI, lab, test guideline, effect type (immobilization etc.), pH, temperature, test medium, purity, concentration basis, nominalmeasured, replicate identifier, obs_sigma_log10 (only with justified evidence), split_group (related substances/chemical family for group CV). Extra columns are preserved in audit output but not automatically modeled. EC50 ranges must describe bounds on the endpoint, not a tested concentration series or a confidence interval; retain confidence intervals separately. No automatic salt stripping, unit conversion or duplicate-study resolution. Review these manually before training. If data are only available as a processed median/threshold, original uncertainty cannot be reconstructed.

Targets CSV/XLSX: target_id, smiles, optional split_group. For a known compound, its own observations are excluded from its structural prior and then used as observation evidence. For a new compound, only the prior is available. Matching uses canonical isomeric SMILES; aliases/salts require curation. Do not use the synthetic dataset for real-world predictions.
