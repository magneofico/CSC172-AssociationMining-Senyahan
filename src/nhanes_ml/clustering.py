"""Metabolic phenotype clustering of the fasting cohort.

* Features: BMI, waist, systolic/diastolic BP, HbA1c, fasting glucose,
  triglycerides, HDL and total cholesterol. Skewed lab values are
  log-transformed, then everything is standardized. Age is *not* used to
  form clusters; it is only used to describe them afterwards.
* The number of clusters is chosen with the Gaussian-mixture BIC.
* The final partition is k-means with NHANES sample weights, so the centroids
  describe the US population. k-means also makes it easy to assign a new person
  to their nearest phenotype in the app.
* Stability is checked by refitting on survey-bootstrap resamples and measuring
  the adjusted Rand index (ARI) against the reference partition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from . import config as C

CLUSTER_FEATURES = ["bmi", "waist", "sbp", "dbp", "a1c", "fpg", "trig", "hdl", "tchol"]
LOG_FEATURES = ["a1c", "fpg", "trig"]
CLUSTER_LABELS = {
    "bmi": "BMI", "waist": "Waist", "sbp": "Systolic BP", "dbp": "Diastolic BP",
    "a1c": "HbA1c", "fpg": "Fasting glucose", "trig": "Triglycerides",
    "hdl": "HDL", "tchol": "Total cholesterol",
}


class PhenotypeModel:
    """Scaler + weighted k-means, with readable cluster names."""

    def __init__(self, k=4, random_state=C.RANDOM_STATE):
        self.k = k
        self.random_state = random_state

    @staticmethod
    def transform_raw(df: pd.DataFrame) -> pd.DataFrame:
        Z = df[CLUSTER_FEATURES].astype(float).copy()
        for c in LOG_FEATURES:
            Z[c] = np.log(Z[c])
        return Z

    def fit(self, df: pd.DataFrame, weight=None):
        Z = self.transform_raw(df)
        self.scaler_ = StandardScaler().fit(Z, sample_weight=weight)
        Zs = self.scaler_.transform(Z)
        self.kmeans_ = KMeans(self.k, n_init=25, random_state=self.random_state)
        self.kmeans_.fit(Zs, sample_weight=weight)
        self.names_ = name_clusters(self.centroids_raw())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.kmeans_.predict(self.scaler_.transform(self.transform_raw(df)))

    def centroids_raw(self) -> pd.DataFrame:
        c = self.scaler_.inverse_transform(self.kmeans_.cluster_centers_)
        c = pd.DataFrame(c, columns=CLUSTER_FEATURES)
        for col in LOG_FEATURES:
            c[col] = np.exp(c[col])
        return c

    def centroids_z(self) -> pd.DataFrame:
        return pd.DataFrame(self.kmeans_.cluster_centers_, columns=CLUSTER_FEATURES)


def name_clusters(centroids: pd.DataFrame) -> dict:
    """Give clusters clinical names from their centroids (designed for k = 4).

    Order of assignment: highest HbA1c → hyperglycemic; then highest systolic
    BP → hypertensive; then lowest BMI → lean; the remaining one → obese with
    poor lipids. Any extra clusters fall back to "Cluster i".
    """
    names = {}
    remaining = list(centroids.index)

    def take(idx, name):
        names[int(idx)] = name
        remaining.remove(idx)

    if remaining:
        take(centroids.loc[remaining, "a1c"].idxmax(), "Hyperglycemic")
    if remaining:
        take(centroids.loc[remaining, "sbp"].idxmax(), "Hypertensive")
    if remaining:
        take(centroids.loc[remaining, "bmi"].idxmin(), "Lean, low-risk")
    if len(remaining) == 1:
        take(remaining[0], "Obese, dyslipidemic")
    for i in list(remaining):
        take(i, f"Cluster {i}")
    return names


def select_k(df: pd.DataFrame, k_range=range(2, 9), seed=C.RANDOM_STATE) -> pd.DataFrame:
    """GMM BIC and k-means silhouette for each candidate k."""
    Zs = StandardScaler().fit_transform(PhenotypeModel.transform_raw(df))
    rows = []
    for k in k_range:
        gmm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=seed).fit(Zs)
        km = KMeans(k, n_init=10, random_state=seed).fit(Zs)
        rows.append({"k": k, "gmm_bic": gmm.bic(Zs),
                     "kmeans_silhouette": silhouette_score(Zs, km.labels_),
                     "kmeans_inertia": km.inertia_})
    return pd.DataFrame(rows)


def bootstrap_stability(df: pd.DataFrame, weight, rep_weights: np.ndarray, k=4,
                        n_boot=50, seed=C.RANDOM_STATE) -> np.ndarray:
    """ARI between the reference partition and partitions refit on replicate weights.

    Each survey-bootstrap replicate gives zero weight to some PSUs and extra
    weight to others; refitting on it shows how much the phenotypes depend on
    which communities happened to be sampled.
    """
    ref = PhenotypeModel(k, seed).fit(df, weight).predict(df)
    aris = []
    for b in range(min(n_boot, len(rep_weights))):
        wb = rep_weights[b]
        keep = wb > 0
        m = PhenotypeModel(k, seed + b + 1).fit(df[keep], wb[keep])
        aris.append(adjusted_rand_score(ref, m.predict(df)))
    return np.array(aris)


def weighted_profile(df: pd.DataFrame, labels, weight, columns) -> pd.DataFrame:
    """Survey-weighted mean of each column by cluster."""
    d = df[columns].astype(float).copy()
    d["_c"] = labels
    d["_w"] = np.asarray(weight)
    out = {}
    for c, g in d.groupby("_c"):
        row = {}
        for col in columns:
            m = g[col].notna()
            row[col] = np.average(g.loc[m, col], weights=g.loc[m, "_w"]) if m.any() else np.nan
        row["n"] = len(g)
        row["population_share"] = g["_w"].sum() / d["_w"].sum()
        out[c] = row
    return pd.DataFrame(out).T


def item_enrichment(items: pd.DataFrame, labels, weight) -> pd.DataFrame:
    """Lift of each item inside each cluster: P(item | cluster) / P(item).

    This is the rule {cluster} → {item}, which links the clusters back to the
    association-rule vocabulary.
    """
    w = np.asarray(weight, dtype=float)
    base = (items.to_numpy() * w[:, None]).sum(0) / w.sum()
    rows = {}
    for c in np.unique(labels):
        m = np.asarray(labels) == c
        p = (items.to_numpy()[m] * w[m, None]).sum(0) / w[m].sum()
        rows[c] = p / np.where(base > 0, base, np.nan)
    return pd.DataFrame(rows, index=items.columns).T
