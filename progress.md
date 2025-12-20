# CSC173 Deep Computer Vision Project Progress Report
**Student:** KRISTOFFER NEO V. SENYAHAN, 2022-4762 
**Date:** December 15, 2025  
**Repository:** https://github.com/magneofico/CSC172-AssociationMining-Senyahan.git
**Commits Since Proposal:** [4 commit/s] | **Last Commit:** December 17, 2025  

## Project Title
**Discovering Metabolic Risk Clusters in the NHANES 2021–2023 Population: An Association Rule Mining Approach**

## Project Description
This project explores metabolic risk patterns in the NHANES 2021–2023 population using association rule mining and exploratory data analysis. Rather than building predictive models, the goal is to identify co-occurring demographic and metabolic indicators that form meaningful risk and protective clusters related to diabetes and glycemic health.

The project focuses on transforming raw NHANES survey data into a clean, interpretable analytical dataset and applying unsupervised pattern discovery techniques to uncover frequent and high-strength associations among health indicators such as age group, body mass index (BMI), blood glucose, and HbA1c.

Specifically, this project aims to:

1. Clean and integrate NHANES demographic, examination, and laboratory data from 2021–2023.
2. Systematically handle missing data and derive stable metabolic indicators.
3. Apply association rule mining to identify frequent co-occurring health profiles.
4. Visualize metabolic risk and protective clusters using network-based representations.
5. Interpret discovered patterns in a clinically meaningful and population-level context.

This repository contains:

- NHANES data preprocessing and feature engineering notebooks
- Missing data analysis and filtering logic
- Exploratory data analysis and visualization
- Association rule mining (Apriori) implementation
- Network visualizations of metabolic risk clusters
- Documentation supporting reproducibility and analytical interpretation

## Current Status

| Milestone                          | Status     | Notes                                                                 |
|-----------------------------------|------------|-----------------------------------------------------------------------|
| Project Infrastructure            | Completed  | Configured environment for `mlxtend` (ARM) and `networkx` (topology). |
| NHANES Data Synthesis             | Completed  | Systematically merged 9 CDC datasets including demographics, BMI, and laboratory results. |
| Data Preprocessing                | Completed  | Cleaned variables, standardized data types, harmonized categorical labels, and removed invalid records. |
| Data Exploration & Visualization  | Completed  | Performed distribution analysis and visualized key demographic and metabolic indicators. |
| Technical Data Validation         | Completed  | Implemented side-by-side audit trails comparing raw codes (LBXGH) to derived binary indicators. |
| Metabolic Indicator Engineering  | Completed  | Developed evidence-based thresholds for HbA1c (≥6.5%), glucose, and obesity. |
| Comparative Analysis              | Completed  | Visualized prevalence disparities between diabetic and non-diabetic populations. |
| Association Rule Discovery        | Completed  | Identified high-lift clusters (lift > 6.4); isolated the “triple-threat” glycemic profile. |
| Network Topology Mapping          | Completed  | Visualized metabolic risks using hub-and-spoke models; identified obesity as a central hub. |
| Pattern Interpretation            | Completed  | Documented 10 leading risk profiles and analyzed age and race as demographic modifiers. |
| Documentation & Synthesis         | Completed  | Unified technical findings into a clinically aligned research report. |


## Dataset and Short Description

This study uses data from the **National Health and Nutrition Examination Survey (NHANES) 2021–2023**, a nationally representative health survey conducted by the U.S. Centers for Disease Control and Prevention (CDC). NHANES combines interviews, physical examinations, and laboratory measurements to assess the health and nutritional status of the U.S. population.

For this project, multiple NHANES components—including demographics, body measurements, blood pressure, and laboratory biomarkers (e.g., glucose and HbA1c)—were integrated to explore metabolic risk patterns and co-occurring health indicators related to diabetes.

**Dataset link:**  [https://wwwn.cdc.gov/nchs/nhanes/](https://wwwn.cdc.gov/nchs/nhanes/)

## Dataset 
Successfully consolidated the fragmented NHANES 2021–2023 survey components—spanning demographics, physical examinations, and specialized laboratory results—from their raw XPT formats into a single, unified CSV master file. By synchronizing these disparate records through unique participant sequence numbers (SEQN), I have established a robust, centralized foundation that ensures data integrity and eliminates the complexity of multi-file joins for the upcoming machine learning analysis.

![Dataset Aggregation Through SEQ](results/01_SEQ_ntegrated_preview.png)

## Data Visualization and Exploration

I examined the distributions of HbA1c and fasting plasma glucose to assess their spread and alignment with clinical diabetes thresholds. Both variables show right-skewed patterns, with most observations below diagnostic cutoffs and a smaller tail representing elevated metabolic risk, confirming expected population-level behavior.

![Distribution HBA1C](results/02_distribution_hba1c_preview.png)

I examined the distributions of key clinical measurements—including BMI, lipid profiles, and averaged blood pressure—to assess their spread and overall shape. Most variables exhibit right-skewed distributions with long tails, particularly triglycerides and BMI, while blood pressure measures appear more normally distributed. This confirms expected population-level patterns and completes the exploratory analysis for these clinical features.

![Key Metrics](results/03_keymetrics_preview.png)
