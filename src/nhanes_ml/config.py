"""Project-wide paths and clinical thresholds.

Every threshold used to turn a continuous measurement into a yes/no indicator
lives here, so the notebooks, the pipeline script and the Streamlit app all
agree on the same definitions.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

RANDOM_STATE = 42

# NHANES 2021–2023 ("_L" cycle) component files: key -> (file name, description)
NHANES_FILES = {
    "demo": ("DEMO_L.xpt", "Demographics"),
    "bmx": ("BMX_L.xpt", "Body Measures"),
    "bpxo": ("BPXO_L.xpt", "Blood Pressure (oscillometric)"),
    "diq": ("DIQ_L.xpt", "Diabetes questionnaire"),
    "ghb": ("GHB_L.xpt", "Glycohemoglobin (HbA1c)"),
    "glu": ("GLU_L.xpt", "Fasting plasma glucose"),
    "tchol": ("TCHOL_L.xpt", "Total cholesterol"),
    "hdl": ("HDL_L.xpt", "HDL cholesterol"),
    "trig": ("TRIGLY_L.xpt", "Triglycerides & LDL"),
}
NHANES_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{file}"

# --- Clinical thresholds -----------------------------------------------------
A1C_DIABETES = 6.5        # % — ADA diagnostic threshold
A1C_PREDIABETES = 5.7     # % — ADA lower bound of prediabetes
FPG_DIABETES = 126        # mg/dL — ADA diagnostic threshold
FPG_PREDIABETES = 100     # mg/dL
BMI_OBESE = 30            # kg/m² — CDC
BMI_OVERWEIGHT = 25
BMI_HEALTHY_LOW = 18.5
SBP_HIGH, DBP_HIGH = 130, 80        # mmHg — ACC/AHA 2017 stage 1 hypertension
TRIG_HIGH = 150           # mg/dL — NCEP ATP III metabolic-syndrome criterion
HDL_LOW_MALE, HDL_LOW_FEMALE = 40, 50   # mg/dL — ATP III (sex-specific)
WAIST_HIGH_MALE, WAIST_HIGH_FEMALE = 102, 88  # cm — ATP III central obesity

# Asian-specific body-size cutoffs. Asian adults develop diabetes at lower body weight,
# so WHO (Asia-Pacific, 2000/2004) and IDF use lower thresholds; the ADA screens Asian
# Americans from BMI 23 instead of 25.
ASIAN_BMI_OVERWEIGHT = 23
ASIAN_BMI_OBESE = 25
ASIAN_WAIST_HIGH_MALE, ASIAN_WAIST_HIGH_FEMALE = 90, 80  # cm — IDF South/East Asian
ASIAN_GROUP = "Non-Hispanic Asian"
WHTR_HIGH = 0.5           # waist-to-height ratio

RACE_LABELS = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multiracial",
}
