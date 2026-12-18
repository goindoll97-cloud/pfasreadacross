"""Uncertainty-aware local Bayesian read-across, research prototype v0.1."""
import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr, logsumexp
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator

GRID = np.linspace(-8, 8, 1601)  # log10(mg/L); finite modeling assumption
STEP = GRID[1] - GRID[0]
UNIFORM = np.full(len(GRID), 1 / len(GRID))
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
NUM = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PAT = re.compile(r"^\s*(<=|>=|<|>|=)?\s*(" + NUM + r")\s*$")
RANGE = re.compile(r"^\s*(" + NUM + r")\s*(?:~|–|—|−|-|to)\s*(" + NUM + r")\s*$", re.I)
HEADS = {
    "carboxyl": "[CX3](=[OX1])[OX2H1,OX1-]",
    "sulfonate": "[SX4](=[OX1])(=[OX1])[OX2H1,OX1-]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "ether": "[#6]-[OX2]-[#6]",
    "alcohol": "[CX4]-[OX2H1]",
    "phosphate": "[PX4](=[OX1])[OX2H1,OX1-]",
    "aromatic": "a",
}
QUERIES = {k: Chem.MolFromSmarts(v) for k, v in HEADS.items()}
if any(q is None for q in QUERIES.values()):
    raise RuntimeError("Invalid structural motif definition")


def parse_ec50(value):
    """Return lower, upper on log scale and censoring kind; never impute bounds."""
    s = str(value).strip().replace("≤", "<=").replace("≥", ">=")
    m = RANGE.fullmatch(s)
    if m:
        a, b = map(float, m.groups())
        if not 0 < a < b or not math.isfinite(b):
            raise ValueError(f"Invalid interval: {value}")
        return math.log10(a), math.log10(b), "interval"
    m = PAT.fullmatch(s)
    if not m:
        raise ValueError(f"Unrecognized EC50: {value}")
    op, x = m.groups()
    x = float(x)
    if x <= 0 or not math.isfinite(x):
        raise ValueError(f"EC50 must be positive and finite: {value}")
    z = math.log10(x)
    if op in (">", ">="):
        return z, np.inf, "right"
    if op in ("<", "<="):
        return -np.inf, z, "left"
    return z, z, "exact"


def normalize(p):
    p = np.asarray(p, dtype=float)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Distribution has no numerical support")
    return p / s


def feature(smiles):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None or m.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")
    key = Chem.MolToSmiles(m, isomericSmiles=True)
    atoms = list(m.GetAtoms())
    carbons = [a for a in atoms if a.GetAtomicNum() == 6]
    fc = {a.GetIdx() for a in carbons if not a.GetIsAromatic()
          and any(n.GetAtomicNum() == 9 for n in a.GetNeighbors())}
    # Size of largest connected fluorinated-carbon component, not exact chain length.
    remaining = set(fc)
    biggest = 0
    while remaining:
        todo = [remaining.pop()]
        n = 0
        while todo:
            idx = todo.pop()
            n += 1
            for nb in m.GetAtomWithIdx(idx).GetNeighbors():
                j = nb.GetIdx()
                if j in remaining:
                    remaining.remove(j)
                    todo.append(j)
        biggest = max(biggest, n)
    return dict(key=key, morgan=GEN.GetFingerprint(m), maccs=MACCSkeys.GenMACCSKeys(m),
                heads={k for k, q in QUERIES.items() if m.HasSubstructMatch(q)},
                fc=biggest, f_fraction=sum(a.GetAtomicNum() == 9 for a in atoms) / len(atoms),
                mw=Descriptors.MolWt(m), charge=Chem.GetFormalCharge(m),
                fragments=len(Chem.GetMolFrags(m)))


def similarity(a, b, mode="adaptive"):
    m = DataStructs.TanimotoSimilarity(a["morgan"], b["morgan"])
    if mode == "morgan":
        return m
    k = DataStructs.TanimotoSimilarity(a["maccs"], b["maccs"])
    union = a["heads"] | b["heads"]
    head = len(a["heads"] & b["heads"]) / len(union) if union else 0.5
    chain = math.exp(-abs(a["fc"] - b["fc"]) / 3)
    desc = (math.exp(-abs(a["mw"] - b["mw"]) / 200)
            + math.exp(-abs(a["f_fraction"] - b["f_fraction"]) / .2)
            + math.exp(-abs(a["charge"] - b["charge"]))
            + float(a["fragments"] == b["fragments"])) / 4
    return .30*m + .15*k + .25*head + .20*chain + .10*desc


@dataclass
class Observation:
    row_id: str
    lo: float
    hi: float
    kind: str
    sigma: float
    study_id: str


def likelihood(o, sigma):
    """Likelihood over latent log EC50; exact observations are densities."""
    if o.kind == "exact":
        z = (o.lo - GRID) / sigma
        return np.exp(-.5*z*z) / (sigma * math.sqrt(2*math.pi))
    if o.kind == "right":
        return ndtr((GRID - o.lo) / sigma)
    if o.kind == "left":
        return ndtr((o.hi - GRID) / sigma)
    a, b = (o.lo - GRID)/sigma, (o.hi - GRID)/sigma
    return np.where(a > 0, ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))


def log_evidence(obs, contamination=.10):
    """Robust mixture likelihood. Within-study rows use fractional likelihood."""
    if not obs:
        return np.zeros(len(GRID))
    counts = {}
    for o in obs:
        counts[o.study_id] = counts.get(o.study_id, 0) + 1
    ans = np.zeros(len(GRID))
    for o in obs:
        p = (1-contamination)*likelihood(o, o.sigma)
        p += contamination*likelihood(o, 3*o.sigma)
        ans += np.log(np.maximum(p, 1e-300)) / counts[o.study_id]
    return ans


def posterior(prior, obs):
    logp = np.log(np.maximum(prior, 1e-300)) + log_evidence(obs)
    return np.exp(logp - logsumexp(logp))


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, dtype=str).fillna("")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require(df, cols):
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def load(path, default_sigma=.5):
    df = read_table(path)
    require(df, ["row_id","smiles","ec50","unit","species","duration_h","endpoint","source_type"])
    if df.empty or df.row_id.duplicated().any() or (df.row_id.str.strip()=="").any():
        raise ValueError("Nonempty, unique row_id required")
    features, observations, records, groups = {}, {}, [], {}
    for r in df.to_dict("records"):
        try:
            if r["source_type"].strip().lower() not in ("experimental", "synthetic"):
                raise ValueError("Only experimental or explicitly synthetic rows allowed; no QSAR proxies")
            if r["unit"].strip().lower() != "mg/l":
                raise ValueError("Convert units explicitly to mg/L first")
            if (r["species"].strip().lower() != "daphnia magna"
                or float(r["duration_h"]) != 48 or r["endpoint"].strip().lower() != "ec50"):
                raise ValueError("Only Daphnia magna 48 h EC50 supported")
            f = feature(r["smiles"])
            lo, hi, kind = parse_ec50(r["ec50"])
            if any(abs(x) >= 7.5 for x in (lo, hi) if np.isfinite(x)):
                raise ValueError("Concentration too near finite modeling-grid boundary; revise grid")
            sigma = float(r.get("obs_sigma_log10") or default_sigma)
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("obs_sigma_log10 must be positive")
            key = f["key"]
            group = r.get("split_group","").strip() or key
            if key in groups and groups[key] != group:
                raise ValueError("Conflicting split_group for same canonical structure")
            groups[key] = group
            features[key] = f
            # Unknown studies conservatively treated as one study per compound.
            study = r.get("study_id","").strip() or "__unknown__"
            observations.setdefault(key, []).append(Observation(r["row_id"], lo, hi, kind, sigma, study))
            records.append({**r, "canonical_smiles":key, "kind":kind,
                            "lo_log10":lo, "hi_log10":hi, "sigma_used":sigma,
                            "fc_component":f["fc"], "motifs":";".join(sorted(f["heads"])),
                            "fragments":f["fragments"], "split_group_used":group})
        except Exception as e:
            raise ValueError(f"row {r['row_id']}: {e}") from e
    if len({r["source_type"].strip().lower() for r in records}) != 1:
        raise ValueError("Do not mix synthetic and experimental rows")
    return pd.DataFrame(records), features, observations, groups


class ReadAcross:
    def __init__(self, features, observations, mode="adaptive",
                 min_similarity=.45, max_neighbors=8, bandwidth=.12, min_effective=2):
        self.features = features
        self.obs = observations
        self.mode = mode
        self.min_similarity = min_similarity
        self.max_neighbors = max_neighbors
        self.bandwidth = bandwidth
        self.min_effective = min_effective
        self.local = {k: posterior(UNIFORM, v) for k, v in observations.items()}

    def prior(self, target, exclude=()):
        scores = sorted(((similarity(target, f, self.mode), k)
                         for k, f in self.features.items()
                         if k not in exclude and k != target["key"]),
                        key=lambda z: (-z[0], z[1]))
        if not scores:
            return None, [], "no_analogues", 0
        top = scores[0][0]
        if self.mode == "morgan":
            selected = scores[:5]
        else:
            selected = [(s,k) for s,k in scores
                        if s >= max(self.min_similarity, top-self.bandwidth)][:self.max_neighbors]
        if not selected:
            return None, [], "below_similarity_floor", 0
        w = normalize([max(s, 1e-8)**4 for s,k in selected])
        eff = 1/np.sum(w*w)
        details = [{"canonical_smiles":k,"similarity":float(s),"weight":float(a),
                    "observations":len(self.obs[k]),"censoring":";".join(o.kind for o in self.obs[k])}
                   for (s,k),a in zip(selected,w)]
        if self.mode != "morgan" and eff < self.min_effective - 1e-8:
            return None, details, "insufficient_effective_analogues", float(eff)
        parts = []
        for s,k in selected:
            # Transfer uncertainty widens as similarity decreases. Mixture retains disagreement.
            transfer_sd = .25 + .9*(1-s)
            parts.append(normalize(gaussian_filter1d(self.local[k], transfer_sd/STEP,
                                                    mode="constant", cval=0)))
        p = normalize(np.sum(np.asarray(parts)*w[:,None], axis=0))
        return p, details, "supported", float(eff)


def summarize(p):
    if p is None:
        return {}
    cdf = np.cumsum(p)
    q = np.interp([.025,.5,.975], cdf, GRID)
    return dict(log10_lower=float(q[0]), log10_median=float(q[1]), log10_upper=float(q[2]),
                ec50_lower=float(10**q[0]), ec50_median=float(10**q[1]), ec50_upper=float(10**q[2]),
                p_ec50_le_0_1=float(p[GRID<=-1+1e-10].sum()),
                grid_edge_mass=float(p[:50].sum()+p[-50:].sum()))


def prior_conflict(p, obs):
    """Diagnostic: minimum predictive probability of observed censoring event,
    or two-sided predictive tail for exact result; not a calibrated p-value."""
    if p is None or not obs:
        return np.nan
    vals = []
    for o in obs:
        # Match the robust observation model, rather than use latent-only tails.
        cdf = lambda z: float(p @ (.9*ndtr((z-GRID)/o.sigma)+.1*ndtr((z-GRID)/(3*o.sigma))))
        if o.kind == "exact":
            a = cdf(o.lo)
            vals.append(2*min(a, 1-a))
        elif o.kind == "right":
            vals.append(1-cdf(o.lo))
        elif o.kind == "left":
            vals.append(cdf(o.hi))
        else:
            vals.append(cdf(o.hi)-cdf(o.lo))
    return max(0., min(vals))


def output_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def audit(args):
    rows, f, obs, groups = load(args.data, args.sigma)
    out = output_dir(args.out)
    rows.to_csv(out/"observations_audited.csv", index=False)
    info = dict(rows=len(rows), structures=len(f), split_groups=len(set(groups.values())),
                censoring=rows.kind.value_counts().to_dict(),
                structures_with_multiple_records=sum(len(v)>1 for v in obs.values()),
                structures_with_multiple_known_studies=sum(len({o.study_id for o in v if o.study_id!="__unknown__"})>1 for v in obs.values()),
                exact_rows_ec50_le_0_1=sum(o.kind=="exact" and o.lo<=-1 for v in obs.values() for o in v),
                missing_study_rows=sum(o.study_id=="__unknown__" for v in obs.values() for o in v),
                multicomponent_structures=sum(x["fragments"]>1 for x in f.values()),
                sigma_default=args.sigma)
    (out/"audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def estimate(args):
    _, f, obs, groups = load(args.data, args.sigma)
    targets = read_table(args.targets)
    require(targets, ["target_id","smiles"])
    if targets.empty or targets.target_id.duplicated().any():
        raise ValueError("Nonempty unique target IDs required")
    model = ReadAcross(f, obs)
    results, analogues, distributions = [], [], []
    for r in targets.to_dict("records"):
        t = feature(r["smiles"])
        key = t["key"]
        group = groups.get(key, r.get("split_group","").strip())
        excluded = {k for k,g in groups.items() if group and g==group}
        prior, details, status, eff = model.prior(t, excluded)
        own = obs.get(key, [])
        if prior is None and not own:
            combined = None
            source = "abstain"
        else:
            combined = posterior(prior if prior is not None else UNIFORM, own)
            source = ("combined" if prior is not None and own else
                      "structure_only" if prior is not None else "experiment_only")
        conflict = prior_conflict(prior, own)
        results.append(dict(target_id=r["target_id"], canonical_smiles=key, source=source,
                            structural_support=status, n_analogues=len(details), effective_n=eff,
                            n_own_observations=len(own), conflict_score=conflict,
                            review_flag=bool(np.isfinite(conflict) and conflict<.05),
                            **{"prior_"+k:v for k,v in summarize(prior).items()},
                            **{"experiment_"+k:v for k,v in summarize(posterior(UNIFORM, own) if own else None).items()},
                            **{"integrated_"+k:v for k,v in summarize(combined).items()}))
        analogues.extend(dict(target_id=r["target_id"], **d) for d in details)
        for name,p in [("structure",prior),("experiment",posterior(UNIFORM,own) if own else None),("integrated",combined)]:
            if p is not None:
                distributions.extend(dict(target_id=r["target_id"], evidence=name, log10_ec50=x, probability=y)
                                     for x,y in zip(GRID,p))
    out = output_dir(args.out)
    pd.DataFrame(results).to_csv(out/"estimates.csv",index=False)
    pd.DataFrame(analogues, columns=["target_id","canonical_smiles","similarity","weight","observations","censoring"]).to_csv(out/"analogues.csv",index=False)
    pd.DataFrame(distributions, columns=["target_id","evidence","log10_ec50","probability"]).to_csv(out/"distributions.csv",index=False)


def cv(args):
    """Leave split-group out: all target measurements excluded from prior."""
    _, f, obs, groups = load(args.data, args.sigma)
    rows = []
    for mode in ("morgan", "adaptive"):
        model = ReadAcross(f, obs, mode=mode)
        for key in f:
            excluded = {k for k,g in groups.items() if g==groups[key]}
            p, details, status, eff = model.prior(f[key], excluded)
            s = summarize(p)
            for o in obs[key]:
                if p is not None:
                    predictive = float(p @ (.9*likelihood(o,o.sigma)+.1*likelihood(o,3*o.sigma)))
                else:
                    predictive = np.nan
                rows.append(dict(model=mode, canonical_smiles=key, split_group=groups[key], row_id=o.row_id,
                                 kind=o.kind, lo=o.lo, hi=o.hi, status=status,
                                 n_analogues=len(details), effective_n=eff,
                                 log10_prediction=s.get("log10_median",np.nan),
                                 log10_lower=s.get("log10_lower",np.nan), log10_upper=s.get("log10_upper",np.nan),
                                 negative_log_predictive=-math.log(max(predictive,1e-300)) if np.isfinite(predictive) else np.nan))
    out = output_dir(args.out)
    df = pd.DataFrame(rows)
    df.to_csv(out/"cv_predictions.csv",index=False)
    summaries = []
    shared = set.intersection(*(set(x.loc[x.status=="supported","canonical_smiles"]) for _,x in df.groupby("model")))
    for mode, d in df.groupby("model"):
        for scope, sub in [("all_supported", d), ("common_supported",d[d.canonical_smiles.isin(shared)])]:
            ok = sub[sub.status=="supported"]
            exact = ok[ok.kind=="exact"].copy()
            exact["abs_error"] = (exact.log10_prediction-exact.lo).abs()
            exact["sq_error"] = exact.abs_error**2
            exact["underestimation"] = (exact.log10_prediction>exact.lo).astype(float)
            high = exact[exact.lo<=-1]
            summaries.append(dict(model=mode, scope=scope,
                                  total_structures=d.canonical_smiles.nunique(),
                                  supported_structures=ok.canonical_smiles.nunique(),
                                  coverage=ok.canonical_smiles.nunique()/d.canonical_smiles.nunique(),
                                  exact_rows=len(exact),
                                  mae_log10=exact.groupby("canonical_smiles").abs_error.mean().mean(),
                                  rmse_log10=np.sqrt(exact.groupby("canonical_smiles").sq_error.mean().mean()),
                                  high_exact_rows=len(high),
                                  high_mae_log10=high.groupby("canonical_smiles").abs_error.mean().mean(),
                                  high_underestimation_fraction=high.groupby("canonical_smiles").underestimation.mean().mean(),
                                  exact_mean_negative_log_predictive=ok[ok.kind=="exact"].groupby("canonical_smiles").negative_log_predictive.mean().mean(),
                                  censored_mean_negative_log_predictive=ok[ok.kind!="exact"].groupby("canonical_smiles").negative_log_predictive.mean().mean()))
    pd.DataFrame(summaries).to_csv(out/"cv_metrics.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [("audit",audit),("estimate",estimate),("cv",cv)]:
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--sigma", type=float, default=.5, help="Assumed observation SD in log10 units")
        if name=="estimate":
            p.add_argument("--targets", required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    if not np.isfinite(args.sigma) or args.sigma<=0:
        parser.error("--sigma must be positive and finite")
    args.func(args)


if __name__ == "__main__":
    main()
