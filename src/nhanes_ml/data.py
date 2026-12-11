"""Loading, merging and cleaning NHANES 2021–2023 files.

Two analytic cohorts are built from the same merged table:

* ``fasting`` – adults in the fasting subsample (have fasting glucose).
  Weighted with the fasting-subsample weight ``WTSAF2YR``. Used for the
  association rules and the clustering, which need fasting glucose and
  triglycerides.
* ``screening`` – adults who were *never told* they have diabetes and have an
  HbA1c result. Weighted with the phlebotomy weight ``WTPH2YR``. Used for the
  undiagnosed-diabetes screening model, which must not see any lab values.
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from . import config as C


def download_raw(overwrite: bool = False) -> None:
    """Download the nine NHANES .xpt files from the CDC website."""
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for fname, _ in C.NHANES_FILES.values():
        dest = C.DATA_RAW / fname
        if dest.exists() and not overwrite:
            continue
        url = C.NHANES_URL.format(file=fname)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)


def _read_xpt(fname: str) -> pd.DataFrame:
    # Raw files may be saved as .xpt or .XPT depending on the download.
    for candidate in (fname, fname.upper(), fname.replace(".xpt", ".XPT")):
        path = C.DATA_RAW / candidate
        if path.exists():
            return pd.read_sas(path, format="xport")
    raise FileNotFoundError(
        f"{fname} not found in {C.DATA_RAW}. Run `python scripts/run_pipeline.py --download`."
    )


def load_merged() -> pd.DataFrame:
    """Left-join every component file onto Demographics by SEQN."""
    frames = {k: _read_xpt(v[0]) for k, v in C.NHANES_FILES.items()}
    df = frames.pop("demo")
    for part in frames.values():
        # Some files repeat a weight column (e.g. WTSAF2YR in GLU and TRIGLY);
        # keep the first copy so no "_x"/"_y" suffixes appear.
        dup = [c for c in part.columns if c != "SEQN" and c in df.columns]
        df = df.merge(part.drop(columns=dup), on="SEQN", how="left")
    return df


def add_derived_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Readable demographic columns and averaged blood pressure."""
    df = df.copy()
    df["age"] = df["RIDAGEYR"]
    df["male"] = (df["RIAGENDR"] == 1).astype(int)
    df["race"] = df["RIDRETH3"].map(C.RACE_LABELS)
    df["sbp"] = df[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1, skipna=True)
    df["dbp"] = df[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1, skipna=True)
    df["pulse"] = df[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1, skipna=True)
    df["bmi"] = df["BMXBMI"]
    df["waist"] = df["BMXWAIST"]
    df["height"] = df["BMXHT"]
    df["whtr"] = df["BMXWAIST"] / df["BMXHT"]
    df["a1c"] = df["LBXGH"]
    df["fpg"] = df["LBXGLU"]
    df["tchol"] = df["LBXTC"]
    df["hdl"] = df["LBDHDD"]
    df["trig"] = df["LBXTLG"]
    df["income_ratio"] = df["INDFMPIR"]
    # Education (adults 20+): 1–5, 7/9 = refused/don't know -> missing
    df["education"] = df["DMDEDUC2"].where(df["DMDEDUC2"].between(1, 5))
    df["us_born"] = df["DMDBORN4"].map({1: 1, 2: 0})
    # Self-reported diagnosis: 1 = yes, 2 = no, 3 = borderline, 7/9 = refused/don't know
    df["told_diabetes"] = df["DIQ010"].map({1: 1, 2: 0, 3: 0})
    df["told_borderline"] = (df["DIQ010"] == 3).astype(int)
    df["told_prediabetes"] = df["DIQ160"].map({1: 1, 2: 0})
    return df


def fasting_cohort(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adults 18+ in the fasting subsample with HbA1c, glucose and a valid DIQ010."""
    if df is None:
        df = add_derived_measures(load_merged())
    out = df[
        (df["age"] >= 18)
        & df["DIQ010"].isin([1, 2, 3])
        & df["a1c"].notna()
        & df["fpg"].notna()
        & (df["WTSAF2YR"] > 0)
    ].copy()
    out["weight"] = out["WTSAF2YR"]
    return out.reset_index(drop=True)


def screening_cohort(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adults 18+ who were never told they have diabetes, with an HbA1c result.

    Outcome columns:
      * ``undx_diabetes`` – HbA1c ≥ 6.5 %, or fasting glucose ≥ 126 mg/dL when measured.
      * ``undx_dysglycemia`` – HbA1c ≥ 5.7 %, or fasting glucose ≥ 100 mg/dL when measured.
    """
    if df is None:
        df = add_derived_measures(load_merged())
    out = df[
        (df["age"] >= 18)
        & df["DIQ010"].isin([2, 3])  # not diagnosed (borderline counts as not diagnosed)
        & df["a1c"].notna()
        & (df["WTPH2YR"] > 0)
    ].copy()
    fpg = out["fpg"]
    out["undx_diabetes"] = (
        (out["a1c"] >= C.A1C_DIABETES) | (fpg >= C.FPG_DIABETES)
    ).astype(int)
    out["undx_dysglycemia"] = (
        (out["a1c"] >= C.A1C_PREDIABETES) | (fpg >= C.FPG_PREDIABETES)
    ).astype(int)
    out["weight"] = out["WTPH2YR"]
    return out.reset_index(drop=True)


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    m = x.notna() & w.notna()
    return float(np.average(x[m], weights=w[m]))
