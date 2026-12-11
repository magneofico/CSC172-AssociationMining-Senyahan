"""Undiagnosed-diabetes screening models.

Question: among adults who have never been told they have diabetes, can
information you could collect *without a blood test* (age, sex, body size,
blood pressure, socio-economic status) flag who is likely to have undiagnosed
diabetes or prediabetes-range blood sugar?

Three models are compared with repeated stratified cross-validation:

* ``ADA-style score`` – a points score adapted from the American Diabetes
  Association risk test (age, sex, BMI, measured blood pressure). Family
  history, physical activity and gestational diabetes are not in this data,
  so it is a *partial* version and is used only as a transparent baseline.
* ``Logistic regression`` – median imputation, scaling, one-hot race.
* ``XGBoost`` – gradient-boosted trees, missing values handled natively.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

NUMERIC_FEATURES = ["age", "bmi", "waist", "whtr", "sbp", "dbp", "pulse",
                    "income_ratio", "education"]
BINARY_FEATURES = ["male", "us_born"]
CATEGORICAL_FEATURES = ["race"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "age": "Age (years)",
    "bmi": "BMI (kg/m²)",
    "waist": "Waist (cm)",
    "whtr": "Waist-to-height ratio",
    "sbp": "Systolic BP (mmHg)",
    "dbp": "Diastolic BP (mmHg)",
    "pulse": "Resting pulse (bpm)",
    "income_ratio": "Income-to-poverty ratio",
    "education": "Education level (1–5)",
    "male": "Male",
    "us_born": "Born in the US",
    "race": "Race / ethnicity",
}

TARGETS = {
    "undx_diabetes": "Undiagnosed diabetes (HbA1c ≥ 6.5% or FPG ≥ 126)",
    "undx_dysglycemia": "Undiagnosed prediabetes or diabetes (HbA1c ≥ 5.7% or FPG ≥ 100)",
}


# ---------------------------------------------------------------------------
# Baseline score
# ---------------------------------------------------------------------------
def ada_style_score(X: pd.DataFrame) -> np.ndarray:
    """Partial ADA risk-test points (0–8 here; the full test goes to 11)."""
    age = X["age"]
    pts = np.select([age >= 60, age >= 50, age >= 40], [3, 2, 1], 0)
    pts = pts + X["male"].fillna(0).to_numpy()
    high_bp = ((X["sbp"] >= 140) | (X["dbp"] >= 90)).to_numpy()
    pts = pts + high_bp
    bmi = X["bmi"]
    pts = pts + np.select([bmi >= 40, bmi >= 30, bmi >= 25], [3, 2, 1], 0)
    return pts.astype(float)


class ADAScoreClassifier(BaseEstimator, ClassifierMixin):
    """Wraps the points score as a classifier (probability = logistic fit on points)."""

    def fit(self, X, y, sample_weight=None):
        s = ada_style_score(X).reshape(-1, 1)
        self.lr_ = LogisticRegression().fit(s, y)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(ada_style_score(X).reshape(-1, 1))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_logistic() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        # Non-Hispanic White (largest group) is the reference category for odds ratios
        ("cat", OneHotEncoder(handle_unknown="ignore", drop=[["Non-Hispanic White"]]),
         CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=1.0, max_iter=2000))])


class XGBWithRace(BaseEstimator, ClassifierMixin):
    """XGBoost on the raw features, with race one-hot encoded and NaNs kept."""

    def __init__(self, n_estimators=300, max_depth=3, learning_rate=0.03,
                 subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                 reg_lambda=2.0, random_state=C.RANDOM_STATE):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[NUMERIC_FEATURES + BINARY_FEATURES].astype(float).copy()
        for r in self.races_:
            Z[f"race_{r}"] = (X["race"] == r).astype(float)
        return Z

    def fit(self, X, y, sample_weight=None):
        self.races_ = sorted(X["race"].dropna().unique())
        Z = self._encode(X)
        self.feature_names_ = list(Z.columns)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight, reg_lambda=self.reg_lambda,
            eval_metric="logloss", random_state=self.random_state, n_jobs=4,
        )
        self.model_.fit(Z, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._encode(X))


def model_zoo() -> dict:
    return {
        "ADA-style score": ADAScoreClassifier(),
        "Logistic regression": make_logistic(),
        "XGBoost": XGBWithRace(),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def cross_validate(models: dict, X: pd.DataFrame, y: pd.Series, w: pd.Series,
                   n_splits=5, n_repeats=5, seed=C.RANDOM_STATE):
    """Repeated stratified CV.

    Returns (per-fold metrics DataFrame, out-of-fold predictions from the first
    repeat). Weighted metrics use the NHANES sample weight of the test fold so
    they estimate performance in the US population.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    oof = {name: np.full(len(y), np.nan) for name in models}
    y = np.asarray(y)
    w = np.asarray(w)
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        for name, est in models.items():
            m = clone(est).fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            if fold < n_splits:
                oof[name][te] = p
            rows.append({
                "model": name, "fold": fold,
                "roc_auc": roc_auc_score(y[te], p),
                "pr_auc": average_precision_score(y[te], p),
                "brier": brier_score_loss(y[te], p),
                "roc_auc_weighted": roc_auc_score(y[te], p, sample_weight=w[te]),
                "pr_auc_weighted": average_precision_score(y[te], p, sample_weight=w[te]),
            })
    return pd.DataFrame(rows), pd.DataFrame(oof)


def summarize_cv(cv_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["roc_auc", "roc_auc_weighted", "pr_auc", "pr_auc_weighted", "brier"]
    g = cv_df.groupby("model")[metrics]
    mean, sd = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for m in metrics:
        out[m] = mean[m].map("{:.3f}".format) + " ± " + sd[m].map("{:.3f}".format)
    return out


def paired_auc_difference(cv_df: pd.DataFrame, a: str, b: str, metric="roc_auc"):
    """Mean fold-wise difference a − b with the share of folds where a wins."""
    pa = cv_df[cv_df.model == a].set_index("fold")[metric]
    pb = cv_df[cv_df.model == b].set_index("fold")[metric]
    d = pa - pb
    return {"mean_diff": d.mean(), "sd": d.std(), "a_wins": (d > 0).mean()}


def screening_table(y, p, w, referral_rates=(0.1, 0.2, 0.3, 0.4, 0.5)) -> pd.DataFrame:
    """What happens if the top X % highest-risk people are referred for a blood test.

    All quantities are survey-weighted.
    """
    y, p, w = map(np.asarray, (y, p, w))
    rows = []
    order = np.argsort(-p)
    cw = np.cumsum(w[order]) / w.sum()
    for rate in referral_rates:
        k = np.searchsorted(cw, rate) + 1
        sel = np.zeros(len(p), bool)
        sel[order[:k]] = True
        tp = w[sel & (y == 1)].sum()
        fn = w[~sel & (y == 1)].sum()
        fp = w[sel & (y == 0)].sum()
        tn = w[~sel & (y == 0)].sum()
        rows.append({
            "referred": f"{int(rate * 100)}%",
            "risk_cutoff": p[order[k - 1]],
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "ppv": tp / (tp + fp),
            "tests_per_case_found": (tp + fp) / tp if tp > 0 else np.inf,
        })
    return pd.DataFrame(rows)


def calibration(y, p, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_pred, "observed": frac_pos})
