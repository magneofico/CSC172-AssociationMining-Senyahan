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

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Column</th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SEQN</td>
      <td>11933.0</td>
      <td>136344.000000</td>
      <td>3444.904716</td>
      <td>1.303780e+05</td>
      <td>133361.000</td>
      <td>136344.000</td>
      <td>139327.0000</td>
      <td>142310.000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>SDDSRVYR</td>
      <td>11933.0</td>
      <td>12.000000</td>
      <td>0.000000</td>
      <td>1.200000e+01</td>
      <td>12.000</td>
      <td>12.000</td>
      <td>12.0000</td>
      <td>12.000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>RIDSTATR</td>
      <td>11933.0</td>
      <td>1.742479</td>
      <td>0.437287</td>
      <td>1.000000e+00</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>2.0000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>RIAGENDR</td>
      <td>11933.0</td>
      <td>1.532808</td>
      <td>0.498943</td>
      <td>1.000000e+00</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>2.0000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>RIDAGEYR</td>
      <td>11933.0</td>
      <td>38.317858</td>
      <td>25.601990</td>
      <td>5.397605e-79</td>
      <td>13.000</td>
      <td>37.000</td>
      <td>62.0000</td>
      <td>80.000</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>81</th>
      <td>LBDLDLSI</td>
      <td>3480.0</td>
      <td>2.733339</td>
      <td>0.938576</td>
      <td>7.800000e-02</td>
      <td>2.043</td>
      <td>2.638</td>
      <td>3.3360</td>
      <td>8.120</td>
    </tr>
    <tr>
      <th>82</th>
      <td>LBDLDLM</td>
      <td>3480.0</td>
      <td>106.773563</td>
      <td>35.787874</td>
      <td>1.700000e+01</td>
      <td>80.000</td>
      <td>103.000</td>
      <td>129.2500</td>
      <td>313.000</td>
    </tr>
    <tr>
      <th>83</th>
      <td>LBDLDMSI</td>
      <td>3480.0</td>
      <td>2.761166</td>
      <td>0.925472</td>
      <td>4.400000e-01</td>
      <td>2.069</td>
      <td>2.664</td>
      <td>3.3425</td>
      <td>8.094</td>
    </tr>
    <tr>
      <th>84</th>
      <td>LBDLDLN</td>
      <td>3513.0</td>
      <td>107.737262</td>
      <td>36.876234</td>
      <td>1.300000e+01</td>
      <td>81.000</td>
      <td>104.000</td>
      <td>131.0000</td>
      <td>314.000</td>
    </tr>
    <tr>
      <th>85</th>
      <td>LBDLDNSI</td>
      <td>3513.0</td>
      <td>2.786092</td>
      <td>0.953620</td>
      <td>3.360000e-01</td>
      <td>2.095</td>
      <td>2.689</td>
      <td>3.3880</td>
      <td>8.120</td>
    </tr>
  </tbody>
</table>
<p>86 rows × 9 columns</p>
</div>
