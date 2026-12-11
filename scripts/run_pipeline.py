"""Rebuild every result and model artifact used by the notebooks and the app.

Usage (from the project root, with the project's virtual environment):

    python scripts/run_pipeline.py              # use data/raw as-is
    python scripts/run_pipeline.py --download   # fetch the NHANES files from CDC first

Outputs
    results/rules_weighted.csv          all candidate rules with CIs, q-values, stability
    results/rules_significant.csv       rules that pass FDR < 5 % and are productive
    results/rules_permutation_null.csv  classic-threshold rule counts on shuffled data
    results/screening_cv_folds.csv      per-fold metrics for every model and target
    results/screening_cv_summary.csv    mean ± SD of those metrics
    results/screening_subgroups.csv     AUC (95 % CI) and calibration per race/ethnicity group
    results/asian_bmi_cutoffs.csv       standard vs Asian BMI / waist cutoffs as screening flags
    results/bmi_among_cases.csv         BMI of people with undiagnosed diabetes, per group
    results/cluster_selection.csv       BIC / silhouette for k = 2..8
    results/cluster_profiles.csv        weighted means and prevalences per phenotype
    results/cluster_enrichment.csv      lift of each item inside each phenotype
    models/screening_<target>.joblib    final logistic + XGBoost models (+ metadata)
    models/phenotypes.joblib            fitted phenotype model
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_missing = []
for _pkg in ("numpy", "pandas", "sklearn", "scipy", "xgboost", "joblib", "matplotlib"):
    try:
        __import__(_pkg)
    except ImportError:
        _missing.append(_pkg)
if _missing:
    _venv = Path(__file__).resolve().parents[1] / "ml_nhnes" / "bin" / "python"
    sys.exit(
        f"Missing packages: {', '.join(_missing)}\n"
        f"This script is running with: {sys.executable}\n"
        f"That is probably not the project environment. Either run\n"
        f"    {_venv} scripts/run_pipeline.py\n"
        f"or re-activate it:  deactivate; source ml_nhnes/bin/activate; hash -r"
    )

from nhanes_ml import clustering as K  # noqa: E402
from nhanes_ml import config as C  # noqa: E402
from nhanes_ml import data, features as F, modeling as M, rules as R  # noqa: E402
from nhanes_ml import subgroups as SG  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MIN_SUPPORT = 0.02
CLASSIC_MIN_CONF = 0.0
CLASSIC_MIN_LIFT = 1.2


def run_rules(fasting: pd.DataFrame, n_boot: int, n_perm: int) -> None:
    items = F.build_items(fasting)
    rules = R.mine_rules(items, fasting["weight"], F.RISK_ITEMS, F.OUTCOME_ITEMS,
                         F.EXCLUSIVE_GROUPS, MIN_SUPPORT, max_len=3)
    reps = R.rao_wu_replicate_weights(fasting["SDMVSTRA"], fasting["SDMVPSU"],
                                      fasting["weight"], n_boot, C.RANDOM_STATE)
    rules, conf_rep = R.bootstrap_rules(rules, items, reps, fasting["SDMVSTRA"],
                                        fasting["SDMVPSU"], MIN_SUPPORT)
    rules = R.flag_productive(rules, conf_rep)
    rules["antecedent_label"] = rules["antecedent"].apply(F.label)
    rules["consequent_label"] = rules["consequent"].apply(F.label)
    rules["antecedent"] = rules["antecedent"].apply(" & ".join)
    rules["significant"] = (rules["q_value"] < 0.05) & rules["productive"]
    rules.to_csv(C.RESULTS / "rules_weighted.csv", index=False)
    sig = rules[rules["significant"]].sort_values(["consequent", "lift"], ascending=[True, False])
    sig.to_csv(C.RESULTS / "rules_significant.csv", index=False)

    null = R.permutation_null(items, fasting["weight"], F.RISK_ITEMS, F.OUTCOME_ITEMS,
                              F.EXCLUSIVE_GROUPS, MIN_SUPPORT, CLASSIC_MIN_CONF,
                              CLASSIC_MIN_LIFT, n_perm=n_perm)
    pd.DataFrame({"permutation": range(len(null)), "rules_passing": null}).to_csv(
        C.RESULTS / "rules_permutation_null.csv", index=False)
    real = int(R.classic_pass(rules, CLASSIC_MIN_CONF, CLASSIC_MIN_LIFT).sum())
    print(f"[rules] {len(rules)} candidates, {len(sig)} significant & productive; "
          f"classic thresholds pass {real} real vs {null.mean():.1f} shuffled (mean)")


def run_screening(screen: pd.DataFrame, n_repeats: int, n_boot: int) -> None:
    X = screen[M.FEATURES]
    folds, summaries, subs, cutoffs, bmi_cases = [], [], [], [], []
    reps = R.rao_wu_replicate_weights(screen["SDMVSTRA"], screen["SDMVPSU"], screen["weight"],
                                      n_boot, C.RANDOM_STATE)
    for target, desc in M.TARGETS.items():
        y = screen[target]
        cv_df, oof = M.cross_validate(M.model_zoo(), X, y, screen["weight"], n_repeats=n_repeats)
        sub = SG.subgroup_performance(screen["race"], y, {k: oof[k].values for k in oof}, screen["weight"], reps)
        sub["target"] = target
        subs.append(sub)
        cut = SG.bmi_cutoff_table(screen, target)
        cut["target"] = target
        cutoffs.append(cut)
        bc = SG.bmi_among_cases(screen, target)
        bc["target"] = target
        bmi_cases.append(bc)
        cv_df["target"] = target
        folds.append(cv_df)
        s = M.summarize_cv(cv_df)
        s["target"] = target
        summaries.append(s.reset_index())

        final = {name: est.fit(X, y) for name, est in M.model_zoo().items()
                 if name != "ADA-style score"}
        meta = {
            "target": target, "description": desc,
            "n": int(len(y)), "positives": int(y.sum()),
            "weighted_prevalence": float(np.average(y, weights=screen["weight"])),
            "features": M.FEATURES,
            "races": sorted(screen["race"].dropna().unique().tolist()),
            "prevalence_by_race": {
                g: {"n": int(len(d)), "weighted_prevalence": float(np.average(d[target], weights=d["weight"]))}
                for g, d in screen.groupby("race")},
        }
        joblib.dump({"models": final, "meta": meta}, C.MODELS / f"screening_{target}.joblib")
        print(f"[screening] {target}: n={len(y)}, positives={int(y.sum())}")
        print(s.to_string())
    pd.concat(folds).to_csv(C.RESULTS / "screening_cv_folds.csv", index=False)
    pd.concat(summaries).to_csv(C.RESULTS / "screening_cv_summary.csv", index=False)
    pd.concat(subs).to_csv(C.RESULTS / "screening_subgroups.csv", index=False)
    pd.concat(cutoffs).to_csv(C.RESULTS / "asian_bmi_cutoffs.csv", index=False)
    pd.concat(bmi_cases).to_csv(C.RESULTS / "bmi_among_cases.csv", index=False)
    asian = pd.concat(subs).query("group == @C.ASIAN_GROUP and model == 'Logistic regression'")
    print("[subgroups] Asian adults, logistic regression:")
    print(asian[["target", "n", "cases", "weighted_prevalence", "mean_predicted", "auc", "auc_lo", "auc_hi"]]
          .round(3).to_string(index=False))


def run_clusters(fasting: pd.DataFrame, n_stab: int) -> None:
    d = fasting.dropna(subset=K.CLUSTER_FEATURES).reset_index(drop=True)
    K.select_k(d).to_csv(C.RESULTS / "cluster_selection.csv", index=False)
    model = K.PhenotypeModel(k=4).fit(d, d["weight"])
    labels = model.predict(d)
    items = F.build_items(d)
    prof_cols = K.CLUSTER_FEATURES + ["age", "male", "told_diabetes"]
    prof = K.weighted_profile(d, labels, d["weight"], prof_cols)
    prev = K.weighted_profile(items, labels, d["weight"],
                              ["glyc_diabetes", "undiagnosed_diabetes", "glyc_prediabetes",
                               "high_bp", "low_hdl", "high_trig", "central_obesity"])
    prof = prof.join(prev.drop(columns=["n", "population_share"]))
    prof.insert(0, "phenotype", [model.names_[int(c)] for c in prof.index])
    prof.to_csv(C.RESULTS / "cluster_profiles.csv", index_label="cluster")
    enr = K.item_enrichment(items, labels, d["weight"])
    enr.insert(0, "phenotype", [model.names_[int(c)] for c in enr.index])
    enr.to_csv(C.RESULTS / "cluster_enrichment.csv", index_label="cluster")

    reps = R.rao_wu_replicate_weights(d["SDMVSTRA"], d["SDMVPSU"], d["weight"], n_stab,
                                      C.RANDOM_STATE + 1)
    ari = K.bootstrap_stability(d, d["weight"], reps, 4, n_stab)
    joblib.dump({"model": model, "ari": ari}, C.MODELS / "phenotypes.joblib")
    print(f"[clusters] n={len(d)}, phenotypes={model.names_}, "
          f"bootstrap ARI median={np.median(ari):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download raw NHANES files first")
    ap.add_argument("--fast", action="store_true", help="fewer bootstrap/CV repeats (for testing)")
    args = ap.parse_args()

    C.RESULTS.mkdir(exist_ok=True)
    C.MODELS.mkdir(exist_ok=True)
    if args.download:
        data.download_raw()

    merged = data.add_derived_measures(data.load_merged())
    fasting = data.fasting_cohort(merged)
    screen = data.screening_cohort(merged)
    meta = {"fasting_n": len(fasting), "screening_n": len(screen)}
    (C.RESULTS / "cohorts.json").write_text(json.dumps(meta, indent=2))

    run_rules(fasting, n_boot=100 if args.fast else 1000, n_perm=10 if args.fast else 200)
    run_screening(screen, n_repeats=1 if args.fast else 5, n_boot=50 if args.fast else 500)
    run_clusters(fasting, n_stab=10 if args.fast else 50)


if __name__ == "__main__":
    main()
