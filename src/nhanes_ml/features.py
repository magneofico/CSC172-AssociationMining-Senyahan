"""Binary indicators ("items") for association rule mining.

Items are split into two disjoint groups so rules cannot be true by definition:

* **Risk-factor items** – demographics and non-glycemic measurements. These may
  only appear on the left-hand side (antecedent) of a rule.
* **Outcome items** – glycemic status categories. These may only appear on the
  right-hand side (consequent), and are mutually exclusive.

In the original notebook, high HbA1c and high fasting glucose were both items,
and the strongest rules linked them. Both are ADA diagnostic criteria for the
same disease, so those rules were true by definition. Here they are combined
into one outcome.
"""

from __future__ import annotations

import pandas as pd

from . import config as C

ITEM_LABELS = {
    # Age (mutually exclusive)
    "age_18_39": "Age 18–39",
    "age_40_59": "Age 40–59",
    "age_60_plus": "Age 60+",
    # Sex
    "male": "Male",
    "female": "Female",
    # Race / ethnicity
    "race_mexican": "Mexican American",
    "race_other_hispanic": "Other Hispanic",
    "race_white": "Non-Hispanic White",
    "race_black": "Non-Hispanic Black",
    "race_asian": "Non-Hispanic Asian",
    "race_other": "Other / Multiracial",
    # Body size (BMI categories are mutually exclusive)
    "bmi_healthy": "Healthy BMI (18.5–24.9)",
    "bmi_overweight": "Overweight (BMI 25–29.9)",
    "bmi_obese": "Obese (BMI ≥ 30)",
    "central_obesity": "Large waist (ATP III)",
    # Cardiometabolic
    "high_bp": "High BP (≥130/80)",
    "high_trig": "High triglycerides (≥150)",
    "low_hdl": "Low HDL (<40 M / <50 F)",
    # Socio-economic
    "low_income": "Low income (PIR < 1.3)",
    # Outcomes
    "glyc_diabetes": "Diabetes (diagnosed or lab-confirmed)",
    "glyc_prediabetes": "Prediabetes range",
    "glyc_normal": "Normal glycemia",
    "undiagnosed_diabetes": "Undiagnosed diabetes",
}

RISK_ITEMS = [
    "age_18_39", "age_40_59", "age_60_plus",
    "male", "female",
    "race_mexican", "race_other_hispanic", "race_white",
    "race_black", "race_asian", "race_other",
    "bmi_healthy", "bmi_overweight", "bmi_obese", "central_obesity",
    "high_bp", "high_trig", "low_hdl", "low_income",
]
OUTCOME_ITEMS = ["glyc_diabetes", "glyc_prediabetes", "glyc_normal", "undiagnosed_diabetes"]

# Items in the same group can never be true together, so itemsets mixing them are skipped.
EXCLUSIVE_GROUPS = [
    ["age_18_39", "age_40_59", "age_60_plus"],
    ["male", "female"],
    ["race_mexican", "race_other_hispanic", "race_white", "race_black", "race_asian", "race_other"],
    ["bmi_healthy", "bmi_overweight", "bmi_obese"],
]


def build_items(df: pd.DataFrame) -> pd.DataFrame:
    """Return a 0/1 item matrix (same index as ``df``).

    A risk item whose source measurement is missing is coded 0, the usual
    convention for transaction data. The number of missing values per source
    column is small (<5 %) in the fasting cohort; see notebook 02.
    """
    it = pd.DataFrame(index=df.index)
    age = df["age"]
    it["age_18_39"] = age.between(18, 39.999)
    it["age_40_59"] = age.between(40, 59.999)
    it["age_60_plus"] = age >= 60
    it["male"] = df["male"] == 1
    it["female"] = df["male"] == 0

    race = df["RIDRETH3"]
    for code, name in [(1, "race_mexican"), (2, "race_other_hispanic"), (3, "race_white"),
                       (4, "race_black"), (6, "race_asian"), (7, "race_other")]:
        it[name] = race == code

    bmi = df["bmi"]
    it["bmi_healthy"] = bmi.between(C.BMI_HEALTHY_LOW, C.BMI_OVERWEIGHT - 1e-9)
    it["bmi_overweight"] = bmi.between(C.BMI_OVERWEIGHT, C.BMI_OBESE - 1e-9)
    it["bmi_obese"] = bmi >= C.BMI_OBESE
    waist_cut = df["male"].map({1: C.WAIST_HIGH_MALE, 0: C.WAIST_HIGH_FEMALE})
    it["central_obesity"] = df["waist"] >= waist_cut

    it["high_bp"] = (df["sbp"] >= C.SBP_HIGH) | (df["dbp"] >= C.DBP_HIGH)
    it["high_trig"] = df["trig"] >= C.TRIG_HIGH
    hdl_cut = df["male"].map({1: C.HDL_LOW_MALE, 0: C.HDL_LOW_FEMALE})
    it["low_hdl"] = df["hdl"] < hdl_cut
    it["low_income"] = df["income_ratio"] < 1.3

    lab_diabetes = (df["a1c"] >= C.A1C_DIABETES) | (df["fpg"] >= C.FPG_DIABETES)
    lab_prediabetes = (df["a1c"] >= C.A1C_PREDIABETES) | (df["fpg"] >= C.FPG_PREDIABETES)
    told = df["told_diabetes"] == 1
    it["glyc_diabetes"] = told | lab_diabetes
    it["glyc_prediabetes"] = ~it["glyc_diabetes"] & lab_prediabetes
    it["glyc_normal"] = ~it["glyc_diabetes"] & ~it["glyc_prediabetes"]
    it["undiagnosed_diabetes"] = ~told & lab_diabetes

    return it.fillna(False).astype(int)


def label(item_or_items) -> str:
    if isinstance(item_or_items, str):
        return ITEM_LABELS.get(item_or_items, item_or_items)
    return " + ".join(ITEM_LABELS.get(i, i) for i in item_or_items)
