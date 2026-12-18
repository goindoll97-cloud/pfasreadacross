"""Convert a locally supplied S1 supplementary table; do not upload private data."""
import argparse
import math
import re
from pathlib import Path
import pandas as pd
from pfas_readacross import parse_ec50, feature

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workbook",required=True)
    ap.add_argument("--out",default="data/private/s1")
    args=ap.parse_args()
    raw=pd.read_excel(args.workbook,sheet_name="S1",header=1,dtype=str,keep_default_na=False)
    expected=["No.","Substance name","CAS RN","Canonical SMILES","Data source",
              "Reported 48-h EC50 (mg/L)","Limit value","Experimental logEC50"]
    missing=set(expected)-set(raw.columns)
    if missing:
        raise ValueError(f"Unexpected S1 schema: missing {sorted(missing)}")
    raw=raw[raw["No."].str.fullmatch(r"\d+(?:\.0+)?")]
    if raw.empty:
        raise ValueError("No numbered S1 records")
    rows=[]; audit=[]
    for r in raw.to_dict("records"):
        n=int(float(r["No."]))
        original=r["Reported 48-h EC50 (mg/L)"].strip()
        approx=bool(re.match(r"^(?:ca\.?|~|≈)\s*",original,re.I))
        ec=re.sub(r"^(?:ca\.?|~|≈)\s*","",original,flags=re.I) if approx else original
        lo,hi,kind=parse_ec50(ec)
        key=feature(r["Canonical SMILES"])["key"]
        z=lo if math.isfinite(lo) else hi
        old=float(r["Experimental logEC50"])
        row=dict(row_id=f"S1_{n}",smiles=r["Canonical SMILES"],ec50=ec,unit="mg/L",
                 species="Daphnia magna",duration_h=48,endpoint="EC50",source_type="experimental",
                 study_id="",cas=r["CAS RN"],compound_name=r["Substance name"],
                 data_source=r["Data source"],original_ec50=original,
                 record_level="compound_summary",qualifier_note="approximate value; sensitivity required" if approx else "",
                 obs_sigma_log10="")
        rows.append(row)
        audit.append(dict(row_id=row["row_id"],cas=row["cas"],canonical_smiles=key,
                          original_ec50=original,kind=kind,approximate=approx,
                          old_log=old,recomputed_log_boundary=z,delta_log=z-old,
                          discrepancy_gt_0_1=abs(z-old)>.1,
                          threshold_disagreement=(z<=-1)!=(old<=-1),
                          limit_flag_disagreement=(kind!="exact")!=(r["Limit value"].strip().lower()=="yes")))
    data=pd.DataFrame(rows); check=pd.DataFrame(audit)
    if data.row_id.duplicated().any() or check.canonical_smiles.duplicated().any():
        raise ValueError("Duplicate ID or canonical structure: review before modeling")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    data.to_csv(out/"s1_model_input.csv",index=False,encoding="utf-8-sig")
    data[["row_id","smiles"]].rename(columns={"row_id":"target_id"}).to_csv(out/"s1_targets.csv",index=False)
    check.to_csv(out/"s1_log_audit.csv",index=False)
    print(f"Records: {len(data)}; censoring: {check.kind.value_counts().to_dict()}")
    print("Rows with abs(log difference)>0.1:",check.loc[check.discrepancy_gt_0_1,"row_id"].tolist())
    print("Threshold disagreement:",check.loc[check.threshold_disagreement,"row_id"].tolist())
    print("Approximate values treated provisionally as point observations. Original qualifiers retained.")
    print("S1 is compound-level summary data, not raw study records. Verify against original sources.")
    print("S2 QSAR values and S12 new assays are not included in training by this adapter.")

if __name__=="__main__":
    main()
