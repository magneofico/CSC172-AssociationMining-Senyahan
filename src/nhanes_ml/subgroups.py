"""Subgroup analysis: how well the screening model and the usual body-size cutoffs work
in each race/ethnicity group, with a focus on Asian adults (NHANES's "Non-Hispanic Asian"
category, which includes Filipino Americans but does not identify them separately).

All estimates are survey-weighted. Uncertainty uses Rao–Wu replicate weights restricted
to the subgroup (domain estimation), so the 95 % intervals respect the NHANES design.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C


def weighted_quantile(x, w, q: float) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    keep = ~np.isnan(x) & (w > 0)
    x, w = x[keep], w[keep]
    if len(x) == 0:
        return np.nan
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cw, q * cw[-1])])


def _auc(y, p, w):
    if w.sum() == 0 or len(np.unique(y[w > 0])) < 2:
        return np.nan
    return roc_auc_score(y[w > 0], p[w > 0], sample_weight=w[w > 0])


def subgroup_performance(groups, y, preds: dict, w, rep_weights: np.ndarray) -> pd.DataFrame:
    """Per-group weighted prevalence, mean prediction and AUC with replicate-weight 95 % CI.

    ``preds`` maps model name → out-of-fold predicted probability (aligned with ``y``).
    ``rep_weights`` has shape (n_replicates, n).
    """
    groups, y, w = np.asarray(groups), np.asarray(y), np.asarray(w, float)
    rows = []
    for g in ["All adults"] + sorted(pd.unique(groups[pd.notna(groups)])):
        m = np.ones(len(y), bool) if g == "All adults" else groups == g
        for name, p in preds.items():
            p = np.asarray(p, float)
            ok = m & ~np.isnan(p)
            auc = _auc(y[ok], p[ok], w[ok])
            reps = np.array([_auc(y[ok], p[ok], rw[ok]) for rw in rep_weights])
            lo, hi = np.nanpercentile(reps, [2.5, 97.5])
            rows.append({
                "group": g, "model": name, "n": int(ok.sum()), "cases": int(y[ok].sum()),
                "weighted_prevalence": np.average(y[ok], weights=w[ok]),
                "mean_predicted": np.average(p[ok], weights=w[ok]),
                "auc": auc, "auc_lo": lo, "auc_hi": hi,
            })
    return pd.DataFrame(rows)


def cutoff_yield(df: pd.DataFrame, outcome: str, flag: pd.Series, label: str,
                 group_col: str = "race", weight_col: str = "weight") -> pd.DataFrame:
    """For a yes/no screening flag: share of adults flagged, sensitivity and PPV, per group."""
    rows = []
    for g, d in [("All adults", df)] + list(df.groupby(group_col)):
        f = flag.loc[d.index].fillna(False).astype(bool).values
        y = d[outcome].values.astype(bool)
        w = d[weight_col].values
        rows.append({
            "group": g, "rule": label, "n": len(d),
            "flagged": np.average(f, weights=w),
            "sensitivity": w[f & y].sum() / w[y].sum() if w[y].sum() else np.nan,
            "ppv": w[f & y].sum() / w[f].sum() if w[f].sum() else np.nan,
        })
    return pd.DataFrame(rows)


def bmi_cutoff_table(df: pd.DataFrame, outcome: str, groups=(C.ASIAN_GROUP, "Non-Hispanic White")) -> pd.DataFrame:
    """Compare the standard (BMI ≥ 25) and Asian (BMI ≥ 23) overweight cutoffs, plus the
    standard vs Asian waist cutoffs, as screening flags for ``outcome``."""
    male = df["male"] == 1
    flags = {
        "BMI ≥ 25 (standard)": df["bmi"] >= C.BMI_OVERWEIGHT,
        "BMI ≥ 23 (Asian)": df["bmi"] >= C.ASIAN_BMI_OVERWEIGHT,
        "Waist ≥ 102/88 cm (standard)": np.where(male, df["waist"] >= C.WAIST_HIGH_MALE,
                                                  df["waist"] >= C.WAIST_HIGH_FEMALE),
        "Waist ≥ 90/80 cm (Asian)": np.where(male, df["waist"] >= C.ASIAN_WAIST_HIGH_MALE,
                                              df["waist"] >= C.ASIAN_WAIST_HIGH_FEMALE),
    }
    out = pd.concat([cutoff_yield(df, outcome, pd.Series(f, index=df.index), k) for k, f in flags.items()])
    return out[out["group"].isin(groups)].reset_index(drop=True)


def bmi_among_cases(df: pd.DataFrame, outcome: str, group_col="race", weight_col="weight") -> pd.DataFrame:
    """Weighted median BMI and share with BMI < 25 among people who have ``outcome``."""
    rows = []
    for g, d in df[(df[outcome] == 1) & df["bmi"].notna()].groupby(group_col):
        w = d[weight_col].values
        rows.append({"group": g, "cases": len(d),
                     "median_bmi": weighted_quantile(d["bmi"], w, 0.5),
                     "share_bmi_under_25": np.average(d["bmi"] < 25, weights=w),
                     "share_bmi_under_23": np.average(d["bmi"] < 23, weights=w)})
    return pd.DataFrame(rows).sort_values("median_bmi").reset_index(drop=True)
