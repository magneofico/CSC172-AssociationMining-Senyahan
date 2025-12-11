# CSC172 Association Rule Mining Project Proposal
**Student:** KRISTOFFER NEO V. SENYAHAN, 2022-4762   
**Date:** December 12, 2025  

## Project Title
**Predicting Diabetes Status Using National Health and Nutrition Examination Survey(NHANES) 2021–2023 Through Machine Learning-Based Risk Modeling**

## Problem Statement

Diabetes Mellitus has escalated into a pervasive global health crisis, imposing a significant burden on healthcare systems and diminishing the quality of life for millions. The disease is a primary driver of severe comorbidities, including cardiovascular failure, renal dysfunction, and metabolic disorders. despite the availability of treatment, a critical gap remains in early detection; the asymptomatic nature of the disease's onset often leaves individuals unaware of their condition until irreversible complications arise.

To address this diagnostic gap, this study aims to develop a **machine learning classification model*** using data from the National Health and Nutrition Examination Survey (NHANES) 2021–2023. By leveraging a comprehensive set of predictors—ranging from ***demographic and anthropometric data to laboratory values and medical questionnaires data***—the model seeks to identify underlying patterns indicative of diabetes risk. This approach mirrors the architecture of modern Clinical Decision Support Systems (CDSS), demonstrating how advanced analytics can be deployed for effective risk stratification and proactive health management.

## Objectives
- Clean, preprocess, and merge multiple NHANES components using SEQN as the key join.
- Perform exploratory data analysis (EDA), including:
    - Distributions of metabolic indicators
    - Correlation analysis across laboratory values
    - Group comparisons (diabetic vs non-diabetic)
- Engineer clinically meaningful features such as BMI category, cholesterol ratios, blood pressure indices, and composite health scores.
- Train and evaluate classification models for diabetes prediction:
    - Logistic Regression
    - Random Forest
    - XGBoost
- Compare models using metrics such as accuracy, ROC-AUC, PR-AUC, and feature importance.
- Produce a model interpretation summary using SHAP values or feature importances.


## Dataset Plans
### Source: CDC National Health and Nutrition Examination Survey**
Access: [NHANES 2021–2023 Cycle Web Access Link](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023)

The following component files will be acquired and stored under `data/raw/:`
| Category      | File          | Purpose                                                 |
| ------------- | ------------- | --------------------------------------------------------|
| Demographics  | `DEMO_P.XPT`  | Age, gender, race, income, education, SEQN              |
| Examination   | `BMX_L.XPT`   | BMI, weight, height, waist circumference                |
| Examination   | `BPXO_L.XPT`  | Systolic and diastolic blood pressure                   |
| Laboratory    | `GHB_L.XPT`   | Hemoglobin A1C (primary diabetes indicator)             |
| Laboratory    | `GLU_L.XPT`   | Plasma fasting glucose levels                           |
| Laboratory    | `TCHOL_L.XPT` | Total cholesterol (cardiometabolic risk factor)         |
| Laboratory    | `HDL_L.XPT`   | HDL cholesterol (protective lipid; used in ratios)      |
| Laboratory    | `TRIGLY_L.XPT`| Triglycerides (elevated in metabolic syndrome/diabetes) |
| Questionnaire | `DIQ_P.XPT`   | Diabetes diagnosis (label variable)                     |

### Domain
    Public health, epidemiology, metabolic disease detection.

### Data Acquisition
Downloaded manually from the NHANES CDC website and saved into the project repository.

## Technical Approach
These are the recommended, fully compatible python packages versions as of 2025 that will be used in the project.

| Library                                    | Purpose                                     |
| ------------------------------------------ | ------------------------------------------- |
| `pandas` >= 2.2                            | Data handling & merging XPT files           |
| `numpy` >= 1.26                            | Numerics                                    |
| `matplotlib` >= 3.8                        | EDA charts                                  |
| `seaborn` >= 0.13                          | Statistical plots, heatmaps                 |
| `scikit-learn` >= 1.6                      | ML algorithms, scaling, evaluation          |
| `xgboost` >= 2.1                           | Gradient boosting model                     |
| `shap` >= 0.45                             | Model interpretability                      |
| `ipywidgets`                               | Interactive notebook widgets                |
| `pyreadstat` or built-in `pandas.read_sas` | To read `.XPT` (SAS Transport) NHANES files |

## Technical Workflow
### Data Preprocessing
- Load .XPT files with pandas.read_sas().
- Standardize column names.
- Merge datasets by SEQN.
- Filter respondents aged 18+ (optional).
- Clean missing values using median or KNN imputation.
- Remove outliers using physiological plausibility thresholds (e.g., BMI < 10 or > 65).

### Feature Engineering
- BMI categories `(Underweight, Normal, Overweight, Obese)`
- Mean Arterial Pressure (MAP)
- Cholesterol ratios (if cholesterol data added)
- Age bins `(e.g., 18–29, 30–44, 45–59, 60+)`
- Interaction terms (BP × BMI, Glucose × A1C)

### Exploration and Analysis
- Distribution of A1C and fasting glucose
- Correlation heatmap across labs, BMI, BP
- Group means between diabetic and non-diabetic respondents
- Missingness matrix (using seaborn or missingno)

### Model Training
- Models to train:
    - Logistic Regression
    - Random Forest Classifier
    - XGBoost Classifier
- Techniques:
    - Train-test split (80/20)
    - Standardization (for LR)
    - SMOTE oversampling if class imbalance is high

### Evaluation
- Metrics:
    - Accuracy
    - ROC Curve & AUC
    - Precision-Recall Curve
    - F1 Score
    - Confusion Matrix
- Interpretation:
    - Feature Importance (RF/XGBoost)
    - SHAP value plots (global + individual explanations)