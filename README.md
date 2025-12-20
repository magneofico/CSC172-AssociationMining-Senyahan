## Discovering Metabolic Risk Clusters in the NHANES 2021–2023 Population: An Association Rule Mining Approach
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** KRISTOFFER NEO V. SENYAHAN, 2022-4762  
**Semester:** AY 2025–2026 Semester 1  

## Abstract
This project explores metabolic risk patterns within the U.S. population using data from the **National Health and Nutrition Examination Survey (NHANES) 2021–2023** through an association rule mining approach. While traditional diabetes studies often focus on predictive modeling, this work emphasizes **unsupervised pattern discovery** to better understand how demographic and metabolic indicators co-occur at the population level.

The project follows a structured analytical pipeline beginning with data synthesis, preprocessing, and exploratory data analysis of NHANES demographic, clinical, and laboratory components. Key metabolic indicators—including body mass index (BMI), fasting plasma glucose, HbA1c, lipid profiles, and averaged blood pressure—are engineered and validated to ensure clinical consistency and interpretability. Visualization techniques are used to assess variable distributions and confirm expected population-level behavior prior to pattern discovery.

Association rule mining is then applied to identify frequent and high-strength co-occurring health profiles. Rules are filtered using strict support, confidence, and lift thresholds to isolate meaningful metabolic risk and protective clusters. These associations are further analyzed using network-based visualizations, revealing hub-and-spoke structures where obesity and elevated glucose emerge as central risk hubs, while younger age and healthy BMI cluster around normoglycemic outcomes.

Overall, this project demonstrates how association rule mining and network analysis can be used to uncover interpretable metabolic risk structures in large-scale health survey data. The findings provide population-level insights into diabetes-related risk patterns and establish a strong analytical foundation for future modeling or public health interpretation.

## Introduction
Large-scale health surveys such as the National Health and Nutrition Examination Survey (NHANES) contain rich demographic, clinical, and laboratory information that can provide valuable insights into population-level metabolic health. However, the complexity and fragmentation of these datasets make it challenging to identify meaningful relationships among health indicators without a structured analytical approach. Understanding how metabolic risk factors co-occur is particularly important for studying diabetes-related conditions, where risk is often driven by combinations of physiological and demographic factors rather than isolated variables.

This project applies exploratory data analysis and association rule mining to NHANES 2021–2023 data to uncover interpretable metabolic risk and protective clusters. By focusing on pattern discovery rather than prediction, the study aims to provide a clearer view of how key health indicators interact within the population.

### Problem Statement

Despite the availability of comprehensive health survey data, many analyses focus on single risk factors or predictive outcomes, which can obscure important co-occurring patterns among metabolic indicators. In the context of diabetes-related health, factors such as age, body mass index, glucose levels, and HbA1c often interact in complex ways that are not easily captured through univariate analysis.

The primary problem addressed in this project is the lack of an interpretable, population-level view of how metabolic risk factors cluster together in NHANES data. Without systematic pattern discovery methods, these relationships remain difficult to quantify and visualize, limiting their usefulness for exploratory health analysis and risk interpretation.

### Objectives

The objectives of this project are to:
- Integrate and preprocess NHANES 2021–2023 demographic, clinical, and laboratory datasets
- Perform exploratory data analysis to assess the distribution and behavior of key metabolic indicators
- Engineer clinically meaningful metabolic risk variables and categories
- Apply association rule mining to identify frequent and high-strength co-occurring health profiles
- Visualize discovered associations using network-based representations
- Interpret identified risk and protective clusters in a population and clinical context

### Scope and Limitations

This study is limited to publicly available NHANES data from the 2021–2023 survey cycles and focuses on adult participants with available metabolic measurements. The analysis emphasizes exploratory pattern discovery using association rule mining and does not attempt to build or evaluate predictive models.

The findings are descriptive and do not imply causal relationships between health indicators. Additionally, results are influenced by survey design, missing data patterns, and the discretization of continuous variables into categorical indicators. Despite these limitations, the project provides a structured and interpretable view of metabolic risk clustering within a nationally representative population.


## 2. Dataset Description

### 2.1 Source and Acquisition

The dataset used in this study is derived from the **National Health and Nutrition Examination Survey (NHANES) 2021–2023**, a nationally representative health survey conducted by the U.S. Centers for Disease Control and Prevention (CDC). NHANES collects comprehensive health-related data through interviews, physical examinations, and laboratory testing.

Raw data files were obtained directly from the official NHANES website in **XPT (SAS transport) format** and include multiple survey components such as demographics, body measurements, blood pressure, and laboratory results. These components were systematically merged using the unique participant identifier **SEQN (Participant Sequence Number)** to construct a unified analytical dataset.

**NHANES official data portal:**  
[https://wwwn.cdc.gov/nchs/nhanes/](https://wwwn.cdc.gov/nchs/nhanes/)

---

### 2.2 Data Structure

The final dataset is organized in a **tabular format**, where each row represents a single survey participant and each column corresponds to a demographic attribute, clinical measurement, laboratory biomarker, or derived metabolic indicator.

Key variable groups include:
- **Demographic variables:** age group, sex, race/ethnicity  
- **Anthropometric measures:** body mass index (BMI) and obesity category  
- **Clinical measurements:** averaged systolic and diastolic blood pressure  
- **Laboratory biomarkers:** fasting plasma glucose, HbA1c, lipid profiles  
- **Derived indicators:** binary and categorical variables representing metabolic risk states  

Continuous clinical measurements were transformed into clinically meaningful categories based on established diagnostic thresholds to support association rule mining and improve interpretability.

---

### 2.3 Sample Transactions

For association rule mining, each participant record was converted into a **transaction-style representation**, where categorical and binary indicators describe the presence or absence of specific metabolic states (e.g., `high_glucose`, `obese`, `normal_HbA1c`). This structure allows the application of frequent itemset and rule discovery algorithms.

An example of a simplified transaction is shown below:

```text
{age_senior, obese, high_glucose, high_HbA1c, high_bp}
