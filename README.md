# Discovering Metabolic Risk Clusters in the NHANES 2021–2023 Population: An Association Rule Mining Approach

*Population-level analysis of diabetes risk using U.S. health survey data, extended with rigorous rule mining, a no-blood-test screening model, metabolic phenotypes, a Filipino / Asian subgroup analysis and an interactive app.*

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** KRISTOFFER NEO V. SENYAHAN, 2022-4762  
**Semester:** AY 2025–2026 Semester 1

| | |
|---|---|
| **Live app** | [nhanes-metabolic-risk.streamlit.app](https://nhanes-metabolic-risk.streamlit.app) (Streamlit Community Cloud; see [§18](#18-deploying-the-app-for-free)) |
| **Formatted version of this README** | [README.html](README.html): same content with a side menu, rendered diagrams and dark mode. Download it and open it in a browser. |
| **Video presentation** | [youtu.be/LsGlNTCdXCc](https://youtu.be/LsGlNTCdXCc) |
| **Run it yourself** | [§17 Reproducing the project](#17-reproducing-the-project-step-by-step) |

> **Not medical advice.** Everything here is a statistical analysis of survey data for education. Only a blood test (HbA1c or fasting glucose) can diagnose diabetes.

---

## Contents

**Start here**
- [At a glance](#at-a-glance)
- [How to read this repository](#how-to-read-this-repository)

**Part I · Original study (notebook 01)**
- [Abstract](#abstract) · [Introduction](#introduction) · [2. Dataset](#2-dataset-description) · [3. Methodology](#3-methodology) · [Results](#results) · [Discussions](#discussions) · [Conclusion](#conclusion)

**Part II · Extended analysis (notebooks 02–05, code, app)**
- [6. Why the project was extended](#6-why-the-project-was-extended)
- [7. Key ideas you need to know](#7-key-ideas-you-need-to-know)
- [8. Data, survey design and cohorts](#8-data-survey-design-and-cohorts)
- [9. Fixes to notebook 01](#9-fixes-to-notebook-01)
- [10. Notebook 02 · Rigorous association rules](#10-notebook-02--rigorous-association-rules)
- [11. Notebook 03 · Undiagnosed diabetes screening model](#11-notebook-03--undiagnosed-diabetes-screening-model)
- [12. Notebook 04 · Metabolic phenotypes](#12-notebook-04--metabolic-phenotypes)
- [13. Notebook 05 · Does it work for Filipinos?](#13-notebook-05--does-it-work-for-filipinos)
- [14. How the pieces fit together](#14-how-the-pieces-fit-together)
- [15. The interactive app](#15-the-interactive-app)
- [16. Code architecture](#16-code-architecture)
- [17. Reproducing the project step by step](#17-reproducing-the-project-step-by-step)
- [18. Deploying the app for free](#18-deploying-the-app-for-free)
- [19. Questions a reviewer might ask](#19-questions-a-reviewer-might-ask)
- [20. Limitations](#20-limitations)
- [21. Future work](#21-future-work)
- [22. Project structure](#22-project-structure)
- [Video Presentation](#video-presentation) · [Appendix](#appendix)

---

## At a glance

**Question.** Which combinations of demographic and metabolic factors go with diabetes in U.S. adults, and can that knowledge find people who have diabetes without knowing it?

**Data.** NHANES 2021–2023 (CDC): interviews, body measurements, blood pressure and lab tests from a nationally representative sample. Nine public files merged on the participant ID `SEQN`.

**Methods.** Apriori association rules (original), then survey-weighted rules with confidence intervals and false-discovery control, logistic regression and XGBoost screening models, weighted k-means clustering, and a subgroup analysis of Asian adults as a proxy for Filipinos.

**Headline findings**

| # | Finding | Where |
|---|---|---|
| 1 | The original top rules (lift 6.1–6.4) were **true by definition**: high HbA1c and high fasting glucose are both diagnostic tests for diabetes. | [§10](#10-notebook-02--rigorous-association-rules) |
| 2 | After fixing that, the strongest real diabetes profile is **age 60+ with low HDL**: 49 % have diabetes, lift 3.2 (95 % CI 2.8–3.8). | [§10](#10-notebook-02--rigorous-association-rules) |
| 3 | About **23 % of U.S. adults with diabetes are undiagnosed** (≈ 8.4 million people). | [§11](#11-notebook-03--undiagnosed-diabetes-screening-model) |
| 4 | A model using **no blood test** finds undiagnosed diabetes with **AUC 0.84**, against 0.77 for an ADA-style points score. Testing the top 30 % by risk finds 78 % of cases. | [§11](#11-notebook-03--undiagnosed-diabetes-screening-model) |
| 5 | **57 % of undiagnosed diabetes** sits in an "obese, dyslipidemic" phenotype whose *average* blood sugar looks almost normal. | [§12](#12-notebook-04--metabolic-phenotypes) |
| 6 | **Standard BMI cutoffs miss about half** of Asian adults (incl. Filipino Americans) with undiagnosed diabetes; Asian waist cutoffs catch 87 %. | [§13](#13-notebook-05--does-it-work-for-filipinos) |

**The app** turns these results into a plain-language diabetes risk check, with a Filipino / Asian version:

![Diabetes Risk Check result, Filipino / Asian version](docs/images/app_results_filipino.png)

### Project map

```mermaid
flowchart LR
    A["CDC NHANES 2021–2023<br/>9 public .xpt files"] --> B["src/nhanes_ml<br/>load · merge · derive"]
    B --> C1["Fasting cohort<br/>3,326 adults"]
    B --> C2["Screening cohort<br/>5,181 never-diagnosed adults"]
    C1 --> N1["01 Apriori rules<br/>(original study)"]
    C1 --> N2["02 Weighted, tested rules"]
    C1 --> N4["04 Metabolic phenotypes"]
    C2 --> N3["03 No-blood-test<br/>screening model"]
    C2 --> N5["05 Asian / Filipino<br/>subgroup"]
    N2 --> P["scripts/run_pipeline.py<br/>results/*.csv · models/*.joblib"]
    N3 --> P
    N4 --> P
    N5 --> P
    P --> APP["Streamlit app<br/>app/streamlit_app.py"]
```

---

## How to read this repository

| If you want to… | Go to |
|---|---|
| Understand the original course project | [Part I](#abstract) and `notebooks/01_nhanes_overview.ipynb` |
| Understand what was improved and why | [§6](#6-why-the-project-was-extended), then [§9](#9-fixes-to-notebook-01)–[§14](#14-how-the-pieces-fit-together) |
| Learn the statistics vocabulary first | [§7 Key ideas](#7-key-ideas-you-need-to-know) |
| Try the model | the [live app](https://nhanes-metabolic-risk.streamlit.app) or [§17](#17-reproducing-the-project-step-by-step) |
| Rebuild every number from raw data | [§17](#17-reproducing-the-project-step-by-step) |
| Prepare for questions in a defense | [§19 Reviewer Q&A](#19-questions-a-reviewer-might-ask) and [§20 Limitations](#20-limitations) |

The notebooks are meant to be read **in order**. Each one answers a question the previous one raised:

```mermaid
flowchart TD
    N1["<b>01 · Overview & Apriori</b><br/>'Obesity + glucose → HbA1c', lift 6.4"]
    N2["<b>02 · Rigorous rules</b><br/>Top rules are definitional.<br/>Real pattern: age + poor lipids → diabetes"]
    N3["<b>03 · Screening model</b><br/>No blood test, AUC 0.84.<br/>Waist-to-height ratio matters most"]
    N4["<b>04 · Phenotypes</b><br/>4 metabolic types; most hidden diabetes<br/>is in the obese, dyslipidemic group"]
    N5["<b>05 · Asian / Filipino</b><br/>Diabetes at lower BMI;<br/>use Asian waist cutoffs"]
    N1 -->|"Are these rules real?"| N2
    N2 -->|"Rules can't use continuous values.<br/>Can we predict hidden cases?"| N3
    N3 -->|"Who exactly are these people?"| N4
    N3 -->|"Does it work for Filipinos?"| N5
```

---

# Part I · Original study

*The sections below are the original course report for notebook 01, kept as submitted. Part II explains what later checks found and how the analysis was extended.*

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

The final dataset is organized in a **tabular format**, where each row represents a single survey participant and each column corresponds to a demographic attribute, clinical measurement, laboratory biomarker, or derived metabolic indicator. From an initial set of **87 feature columns**, the dataset was systematically reduced to **17 core raw variables** to focus on clinically relevant and well-populated measurements. Similarly, the sample size was refined from **7,876 participants to 3,119 participants** after applying cohort filtering, adult-only constraints, and missingness criteria required for reliable metabolic analysis.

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
```

---

### 3. Methodology

### 3.1 Data Preprocessing

This study begins by preparing an integrated, analysis-ready NHANES dataset suitable for exploratory pattern discovery and association rule mining. The preprocessing pipeline follows a structured sequence:

1. **Data loading and initial inspection**  
   The merged NHANES dataset is loaded from a consolidated CSV, and summary statistics (`describe()`) and schema information (`info()`) are examined to validate data types and identify missingness patterns.

2. **Cohort filtering and target flag creation** 
   Participants are filtered to include only valid self-reported diabetes diagnosis responses (`DIQ010 ∈ {1,2}`), and a binary indicator is created:
   - `diabetes = 1` if `DIQ010 = 1`
   - `diabetes = 0` if `DIQ010 = 2`  
   The dataset is then restricted to **adults** (`RIDAGEYR ≥ 18`). The diabetes indicator was retained for contextual analysis but not used as an item in rule mining. 

3. **Feature selection (glycemic core + supporting clinical variables)**  
   The analysis retains a focused set of clinically relevant variables spanning demographics, anthropometrics, blood pressure, and laboratory biomarkers (e.g., HbA1c, glucose, lipids). This step reduces noise and improves interpretability.

4. **Missing data handling**  
   Missingness is quantified using per-column null counts. To preserve clinical validity in downstream rule mining, records with missing glycemic core measurements are removed:
   - `dropna(subset=["LBXGH", "LBXGLU"])`  
   This ensures that transactions involving glycemic indicators are based on observed measurements.

5. **Blood pressure aggregation**  
   To reduce measurement variability, systolic and diastolic blood pressure are averaged across up to three recorded readings:
   - `sys_bp_mean = mean(BPXOSY1, BPXOSY2, BPXOSY3)`
   - `dia_bp_mean = mean(BPXODI1, BPXODI2, BPXODI3)`  
   Raw BP readings are dropped after aggregation.

6. **Categorical encoding**  
   Gender (`RIAGENDR`) is mapped to readable categories and then one-hot encoded. Race/ethnicity (`RIDRETH3`) is also one-hot encoded using `pd.get_dummies(..., drop_first=True)` to prevent multicollinearity in encoded categories.

7. **Feature engineering: clinical indicator variables**  
   Clinically meaningful binary indicators are generated using standard thresholds to support transaction-style rule mining, including:
   - `high_ba1c`: HbA1c ≥ 6.5  
   - `high_glucose`: Glucose ≥ 126  
   - `high_trig`: Triglycerides ≥ 150  
   - `low_hdl`: HDL < 40  
   - `high_bp`: systolic ≥ 130 or diastolic ≥ 80  
   - `obese`: BMI ≥ 30  
   Additional contextual indicators are included:
   - Age bins: `age_young_adult` (18–39), `age_middle_aged` (40–59), `age_senior` (60+)  
   - `healthy_bmi`: BMI 18.5–24.9  
   - `normal_Hba1c`: HbA1c < 5.7  

These steps produce a cleaned dataset and a set of binary clinical indicators that can be interpreted as items in association rule mining.

---

### 3.2 Exploratory Data Analysis

Exploratory data analysis (EDA) is performed to validate distributional behavior, check for expected clinical patterns, and inform downstream discretization and rule-mining thresholds. The EDA includes:

- **Univariate distributions** of key measures such as age, HbA1c, glucose, BMI, lipid biomarkers, and averaged blood pressure using histogram-based visualizations.
- **Clinical threshold referencing** in glycemic visualizations (e.g., HbA1c ≥ 6.5 and glucose ≥ 126) to contextualize risk tails in the population.
- **Correlation analysis** using heatmaps:
  - A correlation heatmap of continuous clinical variables to identify linear dependencies and co-movements.
  - A correlation heatmap of binary health indicators to identify co-activation patterns among engineered risk flags.

This EDA step serves as a quality check to ensure the dataset aligns with expected population-level metabolic behavior before association mining.

---

### 3.3 Apriori Algorithm Implementation

To discover co-occurring metabolic profiles, association rule mining is conducted using the Apriori algorithm.

1. **Transaction construction**  
   A transaction matrix is formed using the engineered binary indicator variables. Each row represents a participant, and each column represents the presence (1/True) or absence (0/False) of a clinical condition (e.g., `obese`, `high_glucose`, `high_ba1c`).

2. **Frequent itemset mining (Apriori)**  
   The Apriori algorithm is applied to the boolean transaction matrix with:
   - `min_support = 0.05`
   - `max_len = 3`  
   This configuration focuses on commonly occurring patterns and limits itemset complexity to improve interpretability.

3. **Association rule generation**  
   Rules are derived from frequent itemsets using:
   - `metric = "lift"`
   - `min_threshold = 1.0`  
   Rules are then sorted by lift and confidence, and “strong rules” are retained using conservative filters:
   - `confidence ≥ 0.60`
   - `support ≥ 0.05`

4. **Rule pruning (redundancy removal)**  
   To reduce redundant rules, pruning is applied such that a rule is removed if there exists a rule with a **subset antecedent**, the **same consequent**, and **greater or equal lift**. This step helps surface the most informative, non-duplicative associations.

5. **Targeted rule focus (glycemic outcomes)**  
   For interpretability, a targeted subset of rules is extracted where the consequent includes glycemic risk outcomes such as `high_ba1c` or `high_glucose`.

6. **Network visualization of rule relationships**  
   Strong rules are visualized as a directed network graph:
   - Nodes represent health indicators.
   - Directed edges represent rules (Antecedent → Consequent).
   - Edge thickness encodes lift (association strength).
   - Edge color encodes confidence (rule reliability).  
   This provides an intuitive view of “hub” risks and clustered metabolic profiles.

---

### 3.4 Evaluation Metrics

Because this project emphasizes **pattern discovery** rather than prediction, evaluation focuses on standard association rule metrics. Each rule is interpreted using:

- **Support**: proportion of participants where both antecedent and consequent occur.  
  Indicates how prevalent the pattern is in the population.

- **Confidence**: conditional probability of the consequent given the antecedent.  
  Measures the reliability of the rule.

- **Lift**: ratio of observed co-occurrence to expected co-occurrence under independence.  
  Lift > 1 indicates a positive association; higher values indicate stronger-than-chance co-occurrence.

- **Leverage**: absolute difference between observed and expected co-occurrence.  
  Helps identify rules with meaningful deviation from independence in absolute terms.

- **Conviction**: measures the degree of implication and penalizes frequent consequents.  
  Higher conviction suggests stronger directional dependency.

In addition to tabular rule metrics, interpretability is supported through:
- **Rule pruning** to reduce redundancy
- **Network-based summaries** to identify dominant hubs and clustered risk profiles


## Results

> **Read with Part II.** A later audit ([§10](#10-notebook-02--rigorous-association-rules)) found that the six strongest rules below link high HbA1c with high fasting glucose, which are both diagnostic tests for diabetes, so they are true by definition. The original results are kept as submitted; Part II re-mines the rules with that fixed.

### 4.1 Top Association Rules

The association rule mining process produced a set of high-confidence and high-lift rules that reveal meaningful co-occurring metabolic risk patterns in the NHANES 2021–2023 population. After applying conservative filtering thresholds (support ≥ 0.05, confidence ≥ 0.60, lift > 1.0) and pruning redundant rules, a smaller subset of dominant associations emerged. Below is the Top 6 with the highest association rules score. 

| #  | Antecedents                     | Consequents     | Antecedent Support | Consequent Support | Support | Confidence | Lift     | Representativity | Leverage | Conviction | Zhang’s Metric | Jaccard | Certainty | Kulczynski |
|----|---------------------------------|-----------------|--------------------|--------------------|---------|------------|----------|------------------|----------|------------|----------------|----------|-----------|-------------|
| 55 | high_glucose, obese              | high_ba1c       | 0.072210           | 0.120038           | 0.055642| 0.770563   | 6.419350 | 1.0              | 0.046974 | 3.835308   | 0.909927       | 0.407323 | 0.739265  | 0.617052    |
| 1  | high_ba1c                        | high_glucose    | 0.120038           | 0.124101           | 0.093779| 0.781250   | 6.295261 | 1.0              | 0.078882 | 4.004108   | 0.955893       | 0.623701 | 0.750257  | 0.768459    |
| 0  | high_glucose                     | high_ba1c       | 0.124101           | 0.120038           | 0.093779| 0.755668   | 6.295261 | 1.0              | 0.078882 | 3.601496   | 0.960328       | 0.623701 | 0.722338  | 0.768459    |
| 56 | high_ba1c, obese                 | high_glucose    | 0.071272           | 0.124101           | 0.055642| 0.780702   | 6.290844 | 1.0              | 0.046797 | 3.994098   | 0.905582       | 0.398210 | 0.749631  | 0.614532    |
| 60 | age_senior, high_glucose         | high_ba1c       | 0.077837           | 0.120038           | 0.057205| 0.734940   | 6.122584 | 1.0              | 0.047862 | 3.319858   | 0.907291       | 0.406667 | 0.698782  | 0.605751    |
| 61 | age_senior, high_ba1c            | high_glucose    | 0.075336           | 0.124101           | 0.057205| 0.759336   | 6.118681 | 1.0              | 0.047856 | 3.639510   | 0.904724       | 0.402198 | 0.725238  | 0.610147    |


The strongest rules are centered on glycemic indicators, particularly the interaction between elevated fasting glucose, obesity, and HbA1c. One of the most prominent patterns is the co-occurrence of high glucose and obesity leading to elevated HbA1c, exhibiting both high confidence and exceptionally high lift (>6). This “triple-threat” metabolic profile appears consistently across the dataset and represents a clinically intuitive high-risk cluster.

Bidirectional associations between high glucose and high HbA1c also rank among the top rules, indicating a tightly coupled glycemic relationship rather than isolated risk factors. Age-related rules further show that senior age groups are more frequently associated with adverse glycemic profiles, while younger adults with healthy BMI are strongly associated with normal HbA1c levels. These findings reinforce the presence of distinct risk and protective metabolic clusters within the population.

### 4.2 Key Visualizations

Several visualizations were used to support interpretation of the discovered association rules:

- __Distribution plots__ of HbA1c, fasting glucose, BMI, lipid markers, and averaged blood pressure confirm expected population-level patterns, including right-skewed risk tails beyond clinical thresholds.

![Distribution](results/02_distribution_hba1c_preview.png).    
*This plot shows the distribution of HbA1c values with most participants falling below the diagnostic threshold, while a smaller right-tail represents individuals with elevated glycemic risk.*      

![Clinical Measurement Distribution](results/03_keymetrics_preview.png).    
*This figure summarizes the distributions of key clinical measurements, highlighting right-skewed patterns for metabolic risk indicators and more stable distributions for blood pressure measures.*  

- __Correlation heatmaps__ illustrate co-movement among continuous clinical variables and co-activation among engineered binary indicators, providing context for observed associations.

![Clinical Variables Heatmap](results/04_heatmap_clinicalVar.png).    
*This heatmap illustrates correlations among continuous clinical measurements, showing expected positive relationships between related metabolic indicators such as glucose, HbA1c, and BMI.*   

![Binary Health Variables Heatmap](results/05_heatmap_binaryHealthIndicators.png).   
*This heatmap displays co-activation patterns among engineered binary health indicators, highlighting frequent co-occurrence of obesity, elevated glucose, and high HbA1c within high-risk metabolic profiles.*

- __Network graphs of association rules__ present a holistic view of metabolic risk structure. In these graphs, nodes represent health indicators and directed edges represent strong association rules. Obesity and elevated glucose consistently emerge as central hub nodes, while normal HbA1c is positioned within a protective cluster connected to younger age and healthy BMI.

![Health Association Lift Scatterplot](results/06_lift_healthAssociation.png).    
*This scatterplot ranks association rules by lift and confidence, highlighting a small number of exceptionally strong metabolic associations that occur far more frequently than expected by chance.*

![Network Indicators Association](results/06_network_indicatorAssociation.png).    
*This network visualization depicts strong association rules as directed connections between health indicators, revealing obesity and elevated glucose as central hubs within high-risk metabolic clusters.*

Together, these visualizations help translate numerical rule metrics into interpretable population-level insights.

### 4.3 Performance Metrics

Because this study focuses on unsupervised pattern discovery rather than predictive modeling, performance is evaluated using standard association rule quality metrics rather than classification accuracy or error rates.

Key metrics include:

- __Support__, which measures how frequently a rule occurs in the dataset and ensures that identified patterns are population-relevant.
- __Confidence__, which quantifies the reliability of a rule by estimating the probability of the consequent given the antecedent.
- __Lift__, the primary metric used for rule ranking, which measures how much more frequently an antecedent and consequent co-occur compared to random chance. The highest-ranking rules exhibit lift values exceeding 6, indicating very strong associations.
- __Leverage and conviction__, which provide additional insight into the strength and directionality of associations, particularly for rules involving frequent outcomes such as elevated HbA1c.

These metrics collectively confirm that the identified rules are not only frequent but also substantially stronger than chance-level associations, supporting their interpretability and relevance in metabolic risk analysis.

## Discussions

### 5.1 Business Insights

The discovered metabolic risk clusters offer actionable insights for health analytics, population health monitoring, and decision-support systems. Rather than evaluating individual risk factors in isolation, the association rules reveal how combinations of demographic and metabolic indicators frequently co-occur in the population. In particular, the strong clustering of obesity, elevated glucose, and high HbA1c highlights a small set of interacting variables that consistently define high-risk metabolic profiles.

From a business and analytics perspective, these findings suggest that rule-based segmentation can complement traditional score-based approaches. Health organizations, insurers, and public health agencies can use such clusters to identify population segments that may benefit from targeted interventions, education programs, or preventive screenings. Additionally, the network structure—where certain indicators act as central hubs—provides an intuitive way to prioritize monitoring efforts around key drivers of metabolic risk.

### 5.2 Actionable Recommendations

Based on the association patterns identified in this study, the following recommendations are proposed:

- __Adopt cluster-based risk stratification:__ Use combinations of indicators (e.g., obesity + high glucose) rather than single thresholds to flag elevated metabolic risk in population dashboards.
- __Prioritize hub indicators:__ Focus monitoring and intervention strategies on central hub variables such as obesity and fasting glucose, which consistently appear in high-risk clusters.
- __Enhance interpretability in analytics tools:__ Incorporate association rules and network visualizations into reporting systems to support transparent, rule-based decision-making.
- __Guide feature engineering for future models:__ Use the discovered clusters to inform interaction terms and feature selection if predictive modeling is later pursued.
- __Support preventive health strategies:__ Leverage protective clusters (e.g., younger age with healthy BMI and normal HbA1c) to benchmark low-risk profiles and inform health promotion efforts.

These recommendations emphasize interpretability and usability rather than automated decision-making.

### 5.3 Limitations

This study has several limitations that should be considered when interpreting the results. First, the analysis is descriptive and exploratory, and the association rules do not imply causal relationships between health indicators. Second, the findings depend on the discretization of continuous variables into categorical thresholds, which may influence rule formation and sensitivity. Third, NHANES data are cross-sectional and subject to survey design constraints, missingness, and self-reported biases.

Additionally, association rule mining tends to surface frequent patterns, which may underrepresent rare but clinically important profiles. While strict lift and confidence thresholds were applied to control rule explosion, some meaningful but less prevalent associations may have been excluded. Despite these limitations, the results provide a structured and interpretable view of metabolic risk clustering within a nationally representative population.

## Conclusion

This project examined metabolic health patterns in the NHANES 2021–2023 population using exploratory data analysis and association rule mining to uncover interpretable risk and protective clusters related to diabetes. Through systematic preprocessing and integration of multiple NHANES components, clinically meaningful metabolic indicators were derived and validated prior to pattern discovery.

The Apriori-based association analysis identified a small set of high-strength and high-confidence rules that consistently define metabolic risk at the population level. In particular, the co-occurrence of obesity, elevated fasting glucose, and high HbA1c emerged as the most dominant risk cluster, exhibiting exceptionally high lift values and reinforcing their combined role in adverse glycemic profiles. Bidirectional associations between elevated glucose and HbA1c further highlight the tight coupling of short-term and long-term glycemic indicators. In contrast, protective clusters—most notably those involving younger age, healthy BMI, and normal HbA1c—were characterized by high confidence but moderate lift, reflecting stable low-risk metabolic profiles.

Network-based visualization of the association rules provided additional insight by revealing hub-and-spoke structures, where obesity and glucose act as central hubs linking multiple adverse outcomes. These structures help translate numerical rule metrics into intuitive population-level patterns and emphasize the importance of interacting risk factors rather than isolated variables. Overall, the findings demonstrate that association rule mining, when combined with careful preprocessing and visualization, offers a transparent and effective approach for exploring metabolic risk structures in large-scale health survey data and lays a strong foundation for future analytical or public health applications.

---

# Part II · Extended analysis

## 6. Why the project was extended

Notebook 01 is a solid exploratory first pass. A closer review found four problems that changed how its results should be read:

| # | Problem | Why it matters |
|---|---|---|
| 1 | The strongest rules linked **high HbA1c** and **high fasting glucose** | Both are ADA diagnostic tests *for the same disease*. "People who fail one diabetes test usually fail the other" is true by definition, not a discovery. |
| 2 | **Survey weights were ignored** | NHANES deliberately over-samples some groups (for example older adults). Without weights, numbers describe the *sample*, not the U.S. population. |
| 3 | **No uncertainty or significance testing** | A rule based on 60 people looked as solid as one based on 600, and some rules pass any threshold by pure chance. |
| 4 | The conclusion mentioned future machine-learning models that **did not exist yet**, and the title promised "clusters" while the method found **rules** | The project did not yet deliver what it described. |

What was added to answer them:

| Addition | Objective |
|---|---|
| **Notebook 02 · rigorous rules** | Redo rule mining correctly: no rules that are true by definition, survey weights, confidence intervals, false-discovery control. |
| **Notebook 03 · screening model** | Build the promised ML model, aimed at a real problem: find people who have diabetes but don't know it, **without a blood test**. |
| **Notebook 04 · phenotypes** | Find the "risk clusters" the title promises, using real clustering on continuous measurements. |
| **Notebook 05 · Asian / Filipino subgroup** | Check whether the findings and model carry over to Asian adults, the closest proxy for Filipinos in NHANES. |
| **Shared code, pipeline, tests** | One definition of every indicator, one command to rebuild every result, and tests that check the statistics. |
| **Streamlit app** | Let anyone explore the rules, try the risk model and see the phenotypes, with a Filipino / Asian mode. |
| **Fixes to notebook 01** | Correct wrong numbers and labels without changing its results. |

---

## 7. Key ideas you need to know

### 7.1 Rule mining vocabulary

A rule has the form **{left side} → {right side}**, for example *{Age 60+, low HDL} → {diabetes}*.

| Term | Plain meaning | Example |
|---|---|---|
| **Support** | Share of people who match the whole rule | 0.03 = 3 % of adults are 60+, have low HDL **and** have diabetes |
| **Confidence** | Among people matching the left side, the share who also have the right side | 0.49 = 49 % of 60+ adults with low HDL have diabetes |
| **Lift** | How many times more common the right side is in that group than in everyone | Lift 3.2 = diabetes is 3.2× as common as in all adults. Lift 1 = no link |
| **Leverage, conviction** | Other ways to measure the gap between observed and "no link" | Reported in notebook 01 |
| **Productive rule** | A longer rule must beat every shorter rule inside it | If *A + B → Y* is no stronger than *A → Y*, B is a "passenger" and the long rule is dropped |
| **Definitional (tautological) rule** | A rule that is true because of how the outcome is defined | *high glucose → high HbA1c*, both define diabetes |

### 7.2 Survey statistics

NHANES does not pick people at random from the whole country. It samples in stages, and that changes how you must compute averages and uncertainty.

```mermaid
flowchart LR
    S["United States"] --> ST["15 strata<br/>(groups of similar regions)"]
    ST --> PSU["2 PSUs per stratum<br/>(counties or groups of counties)"]
    PSU --> SEG["Neighborhood segments"]
    SEG --> HH["Households"]
    HH --> P["Participants<br/>each carries a <b>survey weight</b>"]
```

| Term | Plain meaning |
|---|---|
| **Survey weight** | How many U.S. adults each participant "stands for" (for example 70,000). Weighted averages describe the U.S. population; unweighted ones describe the sample. |
| **Over-sampling** | NHANES deliberately includes more older adults and some minority groups so they can be studied. In the fasting cohort, 45 % of the sample is 60+, against 30 % of U.S. adults. |
| **Strata and PSUs** | Regions (strata) and the counties picked inside them (primary sampling units). People in the same county are more alike, so they carry less independent information than random strangers. |
| **Rao–Wu bootstrap** | Repeats the survey's own sampling: re-draws *counties* within each stratum (1,000 times) and recomputes every number. The spread across repeats gives honest confidence intervals. |
| **Design degrees of freedom** | Number of PSUs minus number of strata: 30 − 15 = 15. Survey-based intervals rest on this, not on the number of people. |
| **Domain estimation** | Estimating for a subgroup (for example Asian adults) while keeping the whole design, by zeroing other people's weights instead of dropping them. Used in notebook 05. |

### 7.3 Inference

| Term | Plain meaning |
|---|---|
| **95 % confidence interval (CI)** | The range of plausible values. A lift CI of 2.8–3.8 means the true lift is very likely in that range, and clearly above 1. |
| **p-value** | How surprising the result would be if there were no real link. |
| **Multiple testing** | Testing 511 rules at once makes about 25 look significant by luck at p < 0.05. |
| **q-value (Benjamini–Hochberg FDR)** | A p-value adjusted for multiple testing. Accepting rules with q < 0.05 means at most about 5 % of accepted rules are expected to be false. |
| **Permutation test** | Shuffle the outcome so it is random, mine rules again, and count how many pass. Anything found in shuffled data is noise. |

### 7.4 Machine learning

| Term | Plain meaning |
|---|---|
| **Logistic regression** | Predicts a probability from a weighted sum of inputs. Each weight converts to an **odds ratio**, which makes it easy to explain. |
| **XGBoost** | Many small decision trees added one after another, each fixing the previous ones' errors. Captures non-linear effects and interactions. |
| **Cross-validation (CV)** | Split the data into 5 parts; train on 4 and test on the 5th; rotate; repeat 5 times (25 tests). Every score comes from people the model never saw. |
| **Stratified** | Each fold keeps the same share of cases, important when cases are rare (3.8 %). |
| **Out-of-fold prediction** | The prediction for a person made by a model that did not train on them. |
| **ROC-AUC** | Chance that the model ranks a random person *with* the condition above a random person *without* it. 0.5 = coin flip, 1.0 = perfect. |
| **PR-AUC (average precision)** | Better for rare outcomes. A useless model scores the prevalence (≈ 0.04 here). |
| **Brier score** | Average squared error of the predicted probabilities. Lower is better. |
| **Calibration** | Whether a predicted 10 % risk really means about 10 % of such people have the condition. |
| **Sensitivity, PPV** | Sensitivity: share of real cases a rule catches. PPV: share of flagged people who really have it. |
| **Odds ratio (OR)** | OR 2 = twice the odds; OR 0.5 = half. "Adjusted" means the other inputs are held constant. |
| **SHAP** | Splits each prediction into how much each input pushed the risk up or down for that person. |

### 7.5 Clustering

| Term | Plain meaning |
|---|---|
| **k-means** | Groups people around k centers so each person is near their center. Here weighted by survey weight. |
| **Gaussian mixture, BIC** | A flexible probabilistic clustering model. Its BIC score (lower is better) is used to choose k. |
| **Silhouette** | How separated clusters are (−1 to 1). Low values mean the groups blend into each other. |
| **Adjusted Rand index (ARI)** | Agreement between two groupings (1 = identical, 0 = chance). Used to test whether clusters come back when the data is resampled. |
| **Phenotype** | A recognizable profile of measurements; here a metabolic "type" of person. |

---

## 8. Data, survey design and cohorts

### 8.1 NHANES files

All files are from the 2021–2023 cycle (suffix `_L`), downloaded from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/`. `python scripts/run_pipeline.py --download` fetches them into `data/raw/`.

| File | Component | Variables used |
|---|---|---|
| `DEMO_L.xpt` | Demographics | `RIDAGEYR` age, `RIAGENDR` sex, `RIDRETH3` race/ethnicity, `INDFMPIR` income-to-poverty ratio, `DMDEDUC2` education, `DMDBORN4` country of birth, `SDMVSTRA`/`SDMVPSU` survey design |
| `BMX_L.xpt` | Body measures | `BMXBMI` BMI, `BMXWAIST` waist, `BMXHT` height |
| `BPXO_L.xpt` | Blood pressure (oscillometric) | `BPXOSY1–3`, `BPXODI1–3`, `BPXOPLS1–3` (three readings) |
| `DIQ_L.xpt` | Diabetes questionnaire | `DIQ010` "ever told you have diabetes", `DIQ160` prediabetes |
| `GHB_L.xpt` | Glycohemoglobin | `LBXGH` HbA1c (%), `WTPH2YR` phlebotomy weight |
| `GLU_L.xpt` | Fasting plasma glucose | `LBXGLU` (mg/dL), `WTSAF2YR` fasting-subsample weight |
| `TCHOL_L.xpt` | Total cholesterol | `LBXTC` |
| `HDL_L.xpt` | HDL cholesterol | `LBDHDD` |
| `TRIGLY_L.xpt` | Triglycerides | `LBXTLG` |

The files are merged on `SEQN`. Before each merge, columns that already exist are dropped (for example `WTSAF2YR` appears in both the glucose and triglyceride files), so no column is duplicated.

### 8.2 Derived measures

`src/nhanes_ml/data.py::add_derived_measures` creates readable columns used everywhere:

| Column | Definition |
|---|---|
| `age`, `male`, `race` | `RIDAGEYR`; `RIAGENDR == 1`; `RIDRETH3` mapped to six labels |
| `sbp`, `dbp`, `pulse` | Mean of up to three readings |
| `bmi`, `waist`, `whtr` | `BMXBMI`; `BMXWAIST`; waist ÷ height |
| `a1c`, `fpg` | HbA1c (%), fasting plasma glucose (mg/dL) |
| `tchol`, `hdl`, `trig` | Lipids (mg/dL) |
| `income_ratio` | Family income ÷ federal poverty line (capped at 5 by NHANES) |
| `education` | 1 (less than 9th grade) to 5 (college graduate) |
| `us_born` | 1 if born in the 50 U.S. states or Washington DC |
| `told_diabetes` | 1 if `DIQ010 == 1` |

### 8.3 Clinical thresholds

Every cutoff lives in **one place**, `src/nhanes_ml/config.py`, so the notebooks, pipeline and app always agree.

| Measure | Threshold | Source |
|---|---|---|
| HbA1c, diabetes / prediabetes | ≥ 6.5 % / ≥ 5.7 % | American Diabetes Association (ADA) |
| Fasting glucose, diabetes / prediabetes | ≥ 126 / ≥ 100 mg/dL | ADA |
| BMI obese / overweight / healthy | ≥ 30 / 25–29.9 / 18.5–24.9 | CDC / WHO |
| High blood pressure | ≥ 130 systolic or ≥ 80 diastolic | ACC/AHA 2017 (stage 1) |
| High triglycerides | ≥ 150 mg/dL | NCEP ATP III |
| Low HDL | < 40 (men) / < 50 (women) mg/dL | NCEP ATP III |
| Large waist | ≥ 102 (men) / ≥ 88 (women) cm | NCEP ATP III |
| **Asian** BMI overweight / obese | ≥ 23 / ≥ 25 | WHO Asia-Pacific; ADA screens Asian Americans from BMI 23 |
| **Asian** large waist | ≥ 90 (men) / ≥ 80 (women) cm | International Diabetes Federation (IDF) |
| Low income | income-to-poverty ratio < 1.3 | U.S. SNAP eligibility line |

### 8.4 Cohorts

```mermaid
flowchart TD
    M["Merged NHANES 2021–2023 participants"] --> A["Adults 18+"]
    A -->|"in fasting subsample · HbA1c + glucose · valid diabetes answer"| FC["<b>Fasting cohort</b><br/>n = 3,326 · weight WTSAF2YR<br/>notebooks 01, 02, 04"]
    A -->|"never told they have diabetes · HbA1c measured"| SC["<b>Screening cohort</b><br/>n = 5,181 · weight WTPH2YR<br/>notebooks 03, 05"]
    FC --> PC["<b>Phenotype cohort</b><br/>all 9 measurements present<br/>n = 2,986 · notebook 04"]
```

| Cohort | Who | n | Weight | Used for |
|---|---|---|---|---|
| Fasting | Adults in the morning fasting subsample with HbA1c, fasting glucose and a valid `DIQ010` | 3,326 | `WTSAF2YR` | Rules (02), phenotypes (04) |
| Screening | Adults **never told** they have diabetes (`DIQ010` = no or borderline) with HbA1c | 5,181 | `WTPH2YR` | Screening model (03), Asian subgroup (05) |
| Phenotype | Fasting cohort with all nine cluster inputs | 2,986 | `WTSAF2YR` | Clustering (04) |

**Outcomes in the screening cohort** (lab values define the outcome only; they are never model inputs):

| Outcome | Definition | Cases | Weighted prevalence |
|---|---|---|---|
| Undiagnosed diabetes (primary) | HbA1c ≥ 6.5 % or fasting glucose ≥ 126 | 233 | 3.8 % |
| Undiagnosed prediabetes or diabetes | HbA1c ≥ 5.7 % or fasting glucose ≥ 100 | 2,347 | 41.3 % |

### 8.5 Items for rule mining

`src/nhanes_ml/features.py::build_items` turns each person into yes/no **items**. Risk factors may only appear on the left of a rule and glycemic outcomes only on the right.

| Side | Items |
|---|---|
| Left (risk factors) | Age 18–39 / 40–59 / 60+ · male / female · six race/ethnicity groups · healthy BMI / overweight / obese · large waist · high BP · high triglycerides · low HDL · low income |
| Right (one outcome) | Diabetes (told **or** lab-confirmed) · prediabetes range · normal glycemia · undiagnosed diabetes (lab-confirmed but never told) |

Items in the same group (two age bands, two BMI classes, both sexes) are never combined in one rule, and the three glycemic statuses are mutually exclusive by construction.

---

## 9. Fixes to notebook 01

The goal was to correct errors **without changing any result**, so the original report and video stay valid.

| Fix | Before | After |
|---|---|---|
| Wrong number | "Lift 6.41" | 6.42 (the actual value is 6.419) |
| Wrong math | "641 % increase" | "6.4 times as likely" (a lift of 6.42 is a **542 %** increase) |
| Wrong label | Table "Before/After Imputation" | "Before/After Feature Engineering" (no imputation happens) |
| Duplicated code | Data merged twice | Second step reuses the first merge |
| Non-reproducible charts | Random colors changed every run | `random.seed(42)` |
| Zhang's metric | "0.96" for the top rule | 0.91–0.96 (0.91 belongs to the top rule) |
| Missing context | none | Closing cell linking to notebooks 02–05 |

The notebook was re-run; every rule and every number is the same as before.

---

## 10. Notebook 02 · Rigorous association rules

[`notebooks/02_rigorous_association_rules.ipynb`](notebooks/02_rigorous_association_rules.ipynb)

**Objective:** find out which rules survive once tautologies, the sampling design and chance are dealt with.

### Process

```mermaid
flowchart LR
    A["Fasting cohort<br/>3,326 adults"] --> B["Audit notebook 01's<br/>top 25 rules"]
    A --> C["Build items<br/>risk factors | outcomes"]
    C --> D["Weighted mining<br/>support ≥ 2 %, ≤ 3 items<br/>511 candidate rules"]
    D --> E["Rao–Wu bootstrap<br/>1,000 replicates → CIs"]
    E --> F["Benjamini–Hochberg<br/>q < 0.05"]
    F --> G["Productive test<br/>beats every sub-rule in ≥ 95 %<br/>of replicates"]
    G --> H["<b>59 significant,<br/>productive rules</b>"]
    D --> N["Permutation test<br/>200 shuffles"]
```

1. **Weighted vs unweighted prevalence** shows how far the sample is from the population.
2. **Audit:** each of notebook 01's top 25 rules is labelled *definitional*, *reversed*, *no glycemic outcome* or *valid form*.
3. **Constrained, weighted mining** (`rules.py::mine_rules`): support, confidence and lift use `WTSAF2YR`; mutually exclusive items are never combined.
4. **Uncertainty** (`rules.py::bootstrap_rules`): 1,000 Rao–Wu replicate weight sets give a CI for every rule's lift and confidence, a t-test on log-lift with 15 design degrees of freedom gives p-values, and BH gives q-values. **Stability** is the share of replicates where the rule still passes support.
5. **Productive rules** (`rules.py::flag_productive`, after Webb 2007): keep a rule only if its confidence beats every sub-rule (including the empty one, the base rate) in at least 95 % of replicates.
6. **Noise check** (`rules.py::permutation_null`): shuffle outcomes 200 times and count how many rules pass the classic filter.

### Findings

**1. Only 8 of the original top 25 rules have a usable form.**

| Verdict | Rules | Example |
|---|---|---|
| Definitional | 6 | *high glucose → high HbA1c*: all six of the strongest rules (lift 6.1–6.4) |
| No glycemic outcome | 6 | *senior → Non-Hispanic White* (only reflects who was sampled) |
| Reversed | 5 | *high HbA1c → senior* (HbA1c doesn't cause age) |
| Valid form | 8 | *young adult + healthy BMI → normal HbA1c* (lift 1.13–1.53) |

**2. Survey weights matter, mostly through age.** 45.3 % of the sample is 60+, against 30.1 % of U.S. adults, so the unweighted sample overstates diabetes (18.9 % vs **15.1 %**) and understates normal glycemia (36.4 % vs 41.7 %). Weighting changed the lift of the significant rules by 0.20 on average.

![Weighted vs unweighted prevalence](results/figures/07_weighted_vs_unweighted_prevalence.png)

**3. Plain thresholds let noise through.** With outcomes shuffled, the classic filter (support ≥ 2 %, lift ≥ 1.2) still accepts **about 20 rules on average (up to 47)**. On real data it accepts 210, so roughly **1 in 10 is noise**, and nothing marks which ones.

![Permutation null](results/figures/08_permutation_null.png)

**4. From 511 candidates to 59 trustworthy rules.** 305 rules had lift ≠ 1 at q < 0.05, but only **59 were also productive**. Example passenger: *Age 60+ + obese + large waist → diabetes* (lift 2.37) is weaker than *Age 60+ + obese* (lift 2.47), because nearly everyone with obesity also has a large waist.

**5. The real risk pattern is age combined with poor lipids, not glucose with glucose.**

| Rule (→ diabetes) | Share with diabetes | Lift (95 % CI) |
|---|---|---|
| Age 60+ + low HDL | 48.8 % | **3.23** (2.77–3.77) |
| Age 60+ + high triglycerides | 42.8 % | 2.83 (2.31–3.48) |
| Male + large waist + low HDL | 41.3 % | 2.74 (1.92–3.91) |
| Age 60+ + male + obese | 40.0 % | 2.65 (2.40–2.94) |
| Age 40–59 + large waist + low HDL | 37.4 % | 2.48 (1.91–3.21) |

Large waist, low HDL and high triglycerides are the classic signs of **insulin resistance**, so the rules now point at real physiology instead of restating a diagnosis.

![Forest plot, diabetes rules](results/figures/09_forest_diabetes.png)

**6. Undiagnosed diabetes:** obese (lift 1.79), large waist (1.59) and age 60+ (1.58) each raise the chance of having diabetes *without knowing it*. The age rule is less stable (it holds in 59 % of replicates).

**7. Most protective profile:** *Age 18–39 + female + healthy BMI*: 86.5 % have normal glycemia (lift 2.07).

---

## 11. Notebook 03 · Undiagnosed diabetes screening model

[`notebooks/03_undiagnosed_diabetes_screening.ipynb`](notebooks/03_undiagnosed_diabetes_screening.ipynb)

**Objective:** among adults never told they have diabetes, predict who actually has it using only information collected **without a blood test**. A cheap pre-screen (tape measure, scale, BP cuff, a few questions) could decide who should get a blood test.

### Process

```mermaid
flowchart LR
    A["Screening cohort<br/>5,181 never-diagnosed adults"] --> X["Inputs (no labs)<br/>age, sex, race, BMI, waist,<br/>waist-to-height, BP, pulse,<br/>income, education, US-born"]
    A --> Y["Outcome from labs<br/>HbA1c ≥ 6.5 % or FPG ≥ 126"]
    X --> M1["ADA-style points score"]
    X --> M2["Logistic regression"]
    X --> M3["XGBoost"]
    M1 --> CV["Repeated stratified 5-fold CV<br/>25 splits · weighted metrics"]
    M2 --> CV
    M3 --> CV
    CV --> R["AUC · PR-AUC · Brier ·<br/>calibration · screening yield ·<br/>odds ratios · SHAP"]
```

### Models in detail

| Model | Details |
|---|---|
| **ADA-style score** (baseline) | Points adapted from the ADA risk test: age (40–49: 1, 50–59: 2, 60+: 3), male (1), BP ≥ 140/90 (1), BMI (25–29.9: 1, 30–39.9: 2, 40+: 3). Range 0–8. **Partial**: the full test (0–11) also uses family history, physical activity and gestational diabetes, which are not in these files. A logistic fit maps points to probability. |
| **Logistic regression** | Numeric inputs: median imputation + standardization. Binary inputs: most-frequent imputation. Race: one-hot with Non-Hispanic White as reference. `LogisticRegression(C=1.0)`. |
| **XGBoost** | 300 trees, depth 3, learning rate 0.03, subsample 0.8, column sample 0.8, min child weight 5, L2 = 2. Missing values handled natively; race one-hot encoded. |

Models are trained unweighted and **evaluated weighted** (test-fold survey weights), so scores estimate performance in the U.S. population.

### Findings

**1. About 23 % of U.S. adults with diabetes don't know it** (22.8 %, ≈ 8.4 million people; 3.3 % of all adults). This matches the CDC's published estimate, a sign the data handling is right.

**2. The ML models clearly beat the clinical baseline.**

| Model | ROC-AUC | ROC-AUC (weighted) | PR-AUC (weighted) | Brier |
|---|---|---|---|---|
| ADA-style score | 0.735 ± 0.027 | 0.765 ± 0.026 | 0.099 ± 0.012 | 0.042 |
| Logistic regression | 0.806 ± 0.024 | **0.835 ± 0.027** | 0.164 ± 0.032 | 0.041 |
| XGBoost | 0.807 ± 0.026 | 0.838 ± 0.032 | 0.173 ± 0.037 | 0.041 |

*Mean ± SD over 25 folds. No-skill PR-AUC = prevalence = 0.038.* Logistic regression beats the ADA-style score in **all 25 folds** (+0.071 AUC).

![Screening AUC by model](results/figures/12_screening_auc.png)

**3. XGBoost is not better than logistic regression** (+0.001 AUC; wins only 44 % of folds). With about 230 cases and mostly straightforward risk factors, the **simpler, explainable model is preferred**.

**4. Practical screening value (survey-weighted):**

| Refer the top… | Logistic regression finds | ADA-style score finds | Tests per case found (LR) |
|---|---|---|---|
| 20 % | 64 % of cases | 54 % | 8.4 |
| 30 % | **78 %** | 65 % | 10.2 |
| 50 % | 96 % | 82 % | 14.0 |

**5. What drives risk (adjusted odds ratios, logistic regression):**

| Factor | OR (95 % CI) | Meaning |
|---|---|---|
| Non-Hispanic Asian (vs White) | **2.16** (1.09–3.72) | Asian adults develop diabetes at lower BMI (see §13) |
| Age, per 18 years | 2.00 (1.63–2.44) | Strongest continuous factor |
| Non-Hispanic Black (vs White) | 1.84 (1.21–2.80) | |
| Mexican American (vs White) | 1.71 (1.10–2.88) | |
| Resting pulse, per 12 bpm | 1.39 (1.23–1.58) | Higher resting heart rate is linked to insulin resistance |
| Systolic BP, per 18 mmHg | 1.31 (1.11–1.56) | |
| **Born in the U.S.** | **0.48** (0.31–0.70) | People born abroad have about **2× the odds** of *undiagnosed* diabetes, likely reflecting access to care |

Waist, waist-to-height ratio and BMI have wide intervals individually because they measure almost the same thing (collinearity), but together they carry strong signal.

![Odds ratios](results/figures/15_odds_ratios_undx_diabetes.png)

**6. SHAP ranks waist-to-height ratio first**, ahead of age, systolic BP, waist and pulse; BMI ranks lower. **Measuring the waist is more informative than BMI** for screening.

![SHAP beeswarm](results/figures/16_shap_beeswarm_undx_diabetes.png)

**7. Calibration is good:** predicted risks match observed rates up to about 10 %; the top decile is slightly over-predicted.

![Calibration](results/figures/14_calibration_undx_diabetes.png)

---

## 12. Notebook 04 · Metabolic phenotypes

[`notebooks/04_metabolic_phenotypes.ipynb`](notebooks/04_metabolic_phenotypes.ipynb)

**Objective:** find the "metabolic risk clusters" the title promises, using real clustering on **continuous** values, and connect them back to the rules.

### Process

```mermaid
flowchart LR
    A["Phenotype cohort<br/>2,986 adults"] --> B["9 inputs: BMI, waist, SBP, DBP,<br/>HbA1c, FPG, triglycerides, HDL,<br/>total cholesterol"]
    B --> C["Log-transform skewed<br/>(HbA1c, FPG, TG) + standardize"]
    C --> D["Choose k with<br/>Gaussian-mixture BIC → k = 4"]
    D --> E["Survey-weighted k-means<br/>25 starts"]
    E --> F["Name phenotypes<br/>from their centers"]
    E --> G["Stability: 50 survey<br/>bootstraps → ARI"]
    F --> H["Describe with age, sex, race,<br/>diagnosis + item enrichment (lift)"]
```

Age, sex, race and diagnosis are **not** used to form clusters, only to describe them, so the groups reflect metabolism rather than demographics.

### Findings

**1. Four phenotypes:**

| Phenotype | % of U.S. adults | Profile | Diabetes | Undiagnosed |
|---|---|---|---|---|
| **Lean, low-risk** | 39.5 % | Below average on everything; youngest (mean age 41) | 3.6 % | 1.1 % |
| **Hypertensive** | 20.4 % | BP 137/83 but **high HDL** (66) and normal glucose; older (57) | 6.2 % | 2.2 % |
| **Obese, dyslipidemic** | 34.7 % | BMI 35, waist 115 cm, high triglycerides, low HDL, glucose only slightly up | 17.8 % | 6.7 % |
| **Hyperglycemic** | 5.4 % | HbA1c 9.3 %, glucose 225; 84 % already know they have diabetes | 100 % | 16.3 % |

![Phenotype centers](results/figures/18_phenotype_centers.png)

**2. Most undiagnosed diabetes is in the obese, dyslipidemic group, not the hyperglycemic one.**

| Phenotype | Share of all undiagnosed cases |
|---|---|
| Lean, low-risk | 10 % |
| Hypertensive | 11 % |
| **Obese, dyslipidemic** | **57 %** |
| Hyperglycemic | 22 % |

This group's *average* blood sugar looks nearly normal, but it is large (35 % of adults) and 6–7 % of it has hidden diabetes, so it holds most undiagnosed cases. This is the key public-health finding of the extended analysis.

![Phenotype outcomes](results/figures/20_phenotype_outcomes.png)

**3. High blood pressure alone is not a diabetes phenotype.** The Hypertensive group has high BP but good lipids and little diabetes. In the rules, high BP looked like a risk factor mainly because it often comes *together* with obesity.

![Phenotype enrichment](results/figures/21_phenotype_enrichment.png)

**4. The phenotypes are reproducible:** median ARI 0.89 (5th–95th percentile 0.66–0.95). **5. But they are regions of a continuum:** the silhouette is low (≈ 0.18), so people blend gradually from one profile to the next, which is normal for biological measurements.

---

## 13. Notebook 05 · Does it work for Filipinos?

[`notebooks/05_asian_filipino_subgroup.ipynb`](notebooks/05_asian_filipino_subgroup.ipynb)

**Objective:** check whether the findings and the screening model apply to Filipinos, as far as U.S. data allows.

**The catch.** NHANES does not survey the Philippines, and its public files do not identify Filipinos separately. Filipino Americans are counted in the **Non-Hispanic Asian** group (291 adults in the screening cohort, 19 with undiagnosed diabetes; three in four born outside the U.S.). This group is the closest available **proxy**.

### Process

```mermaid
flowchart LR
    A["Screening cohort"] --> B["Prevalence by group<br/>(domain-estimation CIs)"]
    A --> C["BMI of people with<br/>undiagnosed diabetes"]
    A --> D["Standard vs Asian<br/>BMI / waist cutoffs:<br/>sensitivity, flagged, PPV"]
    A --> E["Out-of-fold model AUC +<br/>calibration per group<br/>(replicate-weight CIs)"]
```

### Findings

| Finding | Asian adults | White adults |
|---|---|---|
| Undiagnosed diabetes (weighted) | 5.3 % | 3.2 % |
| Median BMI of people with undiagnosed diabetes | **25.1** | 34.0 |
| Cases flagged by standard BMI ≥ 25 | **53 %** | 94 % |
| Cases flagged by Asian BMI ≥ 23 | 65 % | 98 % |
| Cases flagged by Asian waist cutoff (90 / 80 cm) | **87 %** | 94 % |
| Model AUC (95 % CI) | 0.82 (0.67–0.93) | 0.83 |
| Predicted vs actual rate | 4.5 % vs 5.3 % | 3.4 % vs 3.2 % |
| Adjusted odds ratio vs White | **2.16**, the highest of any group | 1 |

![BMI among people with undiagnosed diabetes](results/figures/24_bmi_among_cases.png)

The typical Asian adult with undiagnosed diabetes has a **BMI of about 25**, against 33–35 in every other group; close to half have a "normal" BMI. That is why the standard BMI cutoff misses about half of them.

![Cutoff sensitivity](results/figures/25_cutoff_sensitivity.png)

The Asian waist cutoff recovers most of the missed cases. The price is flagging more people (57 % of Asian adults instead of 22 %), which is usually acceptable for a cheap test like HbA1c.

![Model AUC by group](results/figures/26_auc_by_group.png)

**Practical message for Filipinos:** a "normal" BMI does not rule out diabetes, and a waist measurement with Asian cutoffs is a better first check.

**How to validate this in the Philippines:** the DOST-FNRI **Expanded National Nutrition Survey (ENNS)** measures height, weight, waist, blood pressure and fasting blood sugar in a nationally representative sample of Filipinos. Its individual-level data can be requested from FNRI and run through the same pipeline.

---

## 14. How the pieces fit together

```mermaid
flowchart TD
    A["01 · 'Obesity + glucose → HbA1c' (lift 6.4)"] -->|"audit: definitional"| B["02 · Age + low HDL / high TG / large waist → diabetes<br/>Obese & large waist → undiagnosed diabetes"]
    B -->|"rules can't use continuous values or rare signals"| C["03 · No-blood-test model, AUC 0.84<br/>waist-to-height, age, BP, pulse, birthplace, ethnicity"]
    C -->|"who are these people?"| D["04 · 57 % of hidden diabetes is in the<br/>obese, dyslipidemic phenotype"]
    C -->|"does it work for Filipinos?"| E["05 · Asian adults: diabetes at lower BMI;<br/>Asian waist cutoffs catch 87 %"]
    D --> F["<b>One story:</b> central obesity + poor lipids (insulin resistance)<br/>marks the people most at risk, and most hidden diabetes<br/>looks 'ordinary' on glucose alone"]
    E --> F
```

### The most significant findings

1. **The original top rules were true by definition.** The six strongest rules (lift 6.1–6.4) only restate that the two ADA diabetes tests agree. Only 8 of the top 25 rules had a usable form.
2. **Classic rule thresholds accept noise.** About 1 in 10 rules passing support/lift thresholds would appear even in random data. FDR control plus the productive-rule test reduced 511 candidates to 59 trustworthy rules.
3. **The strongest valid diabetes profile is age 60+ with low HDL:** 49 % have diabetes, lift 3.2 (95 % CI 2.8–3.8).
4. **About 23 % of U.S. adults with diabetes are undiagnosed** (≈ 8.4 million).
5. **A no-blood-test model detects undiagnosed diabetes with AUC 0.84**, against 0.77 for an ADA-style score. Testing the top 30 % by risk finds about 78 % of cases.
6. **Simple beats complex here:** logistic regression performs as well as XGBoost.
7. **Waist-to-height ratio is the strongest single screening signal**, ahead of BMI.
8. **Equity signals:** adults born outside the U.S. have about 2× the odds of undiagnosed diabetes, and Asian adults about 2.2× the odds of White adults.
9. **Four reproducible metabolic phenotypes**, and **57 % of undiagnosed diabetes is in the obese, dyslipidemic phenotype.**
10. **High blood pressure without obesity and poor lipids carries little diabetes risk.**
11. **Standard BMI cutoffs miss about half of Asian adults (incl. Filipino Americans) with undiagnosed diabetes**; Asian waist cutoffs catch 87 %.

---

## 15. The interactive app

[`app/streamlit_app.py`](app/streamlit_app.py) · live at [nhanes-metabolic-risk.streamlit.app](https://nhanes-metabolic-risk.streamlit.app)

### 15.1 Who it is written for

The app is written for **ordinary adults, roughly in their 40s to 60s**, not for statisticians. This is the age when diabetes screening starts to matter, and many people in this group find dense charts and jargon off-putting. So the app:

- uses **larger text** (17 px base) and full-strength text colors instead of faded grays;
- asks questions in **numbered steps**, one topic at a time, with plain labels ("Top number" instead of "Systolic BP");
- works on **phones** as well as computers (see the design notes);
- accepts **feet, inches and pounds** or **centimeters and kilograms** (the Filipino / Asian version starts in metric);
- lets people **skip** what they do not know (blood pressure, income, schooling) and fills in a typical value;
- shows results as **"N in 100 people like you"** with a grid of 100 squares, which is easier to picture than a percentage;
- explains the result in **plain words** ("Raising your chance: your age, a lot") instead of a chart in log-odds;
- keeps every technical number, but inside a **"Details for the curious"** panel at the bottom of each tab.

### 15.2 What it does

| Tab | What you can do |
|---|---|
| **Check my risk** | Four short steps: (1) age, sex, background; (2) height, weight and waist; (3) blood pressure, or skip it; (4) income and schooling, optional. Press **See my result**. You get a one-line verdict ("Lower than average"), two "N in 100" cards with 100-square grids, *What should I do?*, *Why did I get this result?* (what raises and lowers your chance), *Your numbers* (BMI, waist and blood pressure in plain words), and the details panel. |
| **Who's at risk?** | The verified association rules written as sentences: "People who are *aged 60 or older + low "good" cholesterol*: 49 in 100 have diabetes, 3.2× the usual rate." Pick the outcome and, optionally, traits the group must include. The full rule table with confidence intervals and q-values is in the details panel. |
| **Health types** | The four phenotypes with plain names (*Lean and healthy*, *High blood pressure*, *Heavier, with cholesterol problems*, *High blood sugar*), how common each is, and "Which type am I closest to?" using lab results in **mg/dL or mmol/L** (Philippine labs usually report mmol/L). Body size and blood pressure are reused from the first tab. The enrichment heatmap is in the details panel. |
| **Accuracy** | AUC explained as "right about 84 times out of 100 pairs, against 50 for guessing", a comparison with the simple points checklist, accuracy for each group, and how many Asian adults with hidden diabetes the usual and the Asian weight and waist limits would flag. The cross-validation tables are in the details panel. |

| | |
|---|---|
| ![Form](docs/images/app_form.png) | ![Results, US version](docs/images/app_results_us.png) |
| *The form: four numbered steps.* | *The result: verdict, "N in 100" cards, next step and reasons.* |
| ![Who's at risk](docs/images/app_rules.png) | ![Accuracy](docs/images/app_performance.png) |
| *Who's at risk: rules as plain sentences.* | *Accuracy: AUC as "right out of 100".* |
| ![Health types](docs/images/app_phenotypes.png) | ![Dark mode](docs/images/app_dark.png) |
| *The health types.* | *Dark mode (button at the top right), Filipino / Asian version.* |

### 15.3 How the numbers are calculated

```mermaid
flowchart LR
    I["Your answers<br/>(any units)"] --> D["Converted to cm / kg;<br/>BMI, waist ÷ height,<br/>income ÷ poverty line"]
    D --> M["Saved model<br/>models/screening_*.joblib"]
    M --> P["Estimated chance p"]
    B["Average for comparison group<br/>(all adults or Asian adults)"] --> R["Ratio = p ÷ average"]
    P --> R
    R --> S["Verdict + next step"]
    M --> X["Reasons: grouped<br/>per-factor contributions"]
```

- **Model:** logistic regression. It is as accurate as XGBoost here (AUC 0.835 vs 0.838) and its reasons can be explained, so the app no longer asks people to choose a model.
- **"N in 100":** the predicted probability × 100, rounded. Below 1 in 100 it switches to "N in 1,000". The grid colors that many of 100 squares.
- **Verdict:** your estimate divided by the comparison-group average: **Lower than average** (< 0.75×), **About average** (0.75–1.5×), **Higher than average** (1.5–3×), **Much higher than average** (≥ 3×). Each label has an icon and text, never color alone.
- **Next step:** higher or much higher → ask for an HbA1c or fasting blood sugar test; otherwise the ADA advice to test all adults from age 35 every 3 years.
- **Reasons:** each answer's contribution to the log-odds (coefficient × standardized value), compared with a typical adult in the survey. Related measures are **added together** (BMI + waist + waist-to-height = "body size"; top + bottom number = "blood pressure"), because correlated measures can get opposite-signed coefficients that would look contradictory on their own. Yes/no answers are measured against the most common answer (female, born in the US), the same way race is measured against White. Size words: *a lot* (≥ 0.6), *somewhat* (≥ 0.25), *a little* (≥ 0.1); smaller effects are not listed.
- **Skipped answers:** blood pressure, income and schooling can be skipped; resting pulse is no longer asked. The model fills each in with the survey median, and skipped answers are left out of the reasons.
- **Income (US version):** household size and a yearly income range are converted to the income-to-poverty ratio with the 2023 HHS poverty guideline: line = $14,580 + $5,140 × (household size − 1); ratio = range midpoint ÷ line, capped at 5.

### 15.4 Filipino / Asian version

The **United States / Filipino / Asian** switch in the header changes the screener. The version shows as a badge next to the title and is kept in the URL (`?mode=filipino`).

| | US version | Filipino / Asian version |
|---|---|---|
| Race / ethnicity | Chosen from six groups | Fixed to Asian (model's "Non-Hispanic Asian" group) |
| Birthplace question | "Were you born in the US?" | "Where were you born?" (Philippines / outside the US, or in the US) |
| Starting units | Feet, inches, pounds | Centimeters, kilograms |
| Income | Yearly, U.S. dollars, ÷ HHS poverty line | **Monthly, pesos**, ÷ **PSA poverty line** (₱13,873 a month for a family of five, 2023, so ₱2,775 per person) |
| Lab units (health types tab) | mg/dL | mmol/L |
| Body-size labels | BMI 25 / 30; waist 102 / 88 cm | **BMI 23 / 25; waist 90 / 80 cm** |
| Comparison average | All never-diagnosed adults (3.8 %) | **Never-diagnosed Asian adults (5.3 %)** |
| Extra advice | none | If BMI ≥ 23: doctors test Asians from BMI 23, so an FBS or HbA1c test is a good idea |

> The peso income is converted to "multiple of the national poverty line", which plays the same role as the U.S. ratio the model learned from. It is an approximation, and the version is labelled **not yet tested on people living in the Philippines**.

### 15.5 Design notes

- **One clear button:** results appear only after pressing **See my result**, followed by a short loading message and an automatic scroll to the result. Changing an answer afterwards shows a reminder to press it again.
- **Colors:** dodger blue (`#1E90FF`) as the main accent, with lively secondary accents so each part is easy to tell apart: each form step has its own color (blue, teal `#14b8a6`, rose `#e5487a`, amber `#f5a524`), the header mark and main buttons use a blue-to-violet gradient, the verdict box is tinted with its status color, and each health type has its own color. Charts keep the validated lilac and orange pair, and status colors (green, gray, orange, red) are reserved for the four verdicts.
- **Square design, with a few round accents:** the two main buttons (**See my result**, **Find my type**) are pill-shaped, the step numbers and section icons are circles, and the small labels (verdict chips, "a lot / somewhat" tags, "× the usual rate" tags, the version badge) are pills. Everything else, including cards, boxes, inputs, other buttons, tables and charts, stays square.
- **Light mode by default**, even on a device set to dark mode (Streamlit would otherwise follow the device). The labelled **Dark mode / Light mode** button switches themes, and the choice is remembered. Themes are in `.streamlit/config.toml`.
- **Phones:** below 640 px wide the layout tightens. The tabs wrap onto two rows as tappable chips instead of scrolling sideways, feet + inches and the two blood-pressure numbers stay side by side, the two 100-square grids shrink to fit next to each other, the header buttons move to the left, and chart labels are kept short so the bars stay readable. Checked at 390 px (a typical phone).
- Line icons, and a content width of about 60 % on large screens.
- **Privacy:** answers stay in the browser session; nothing is stored or sent anywhere.

---

## 16. Code architecture

### 16.1 Modules

```mermaid
flowchart TD
    CFG["config.py<br/>paths · thresholds"] --> DATA["data.py<br/>load · merge · cohorts"]
    CFG --> FEAT["features.py<br/>yes/no items"]
    DATA --> FEAT
    FEAT --> RULES["rules.py<br/>weighted mining · bootstrap ·<br/>FDR · productive · permutation"]
    DATA --> MOD["modeling.py<br/>ADA score · LR · XGBoost · CV"]
    DATA --> CLU["clustering.py<br/>weighted k-means · k selection ·<br/>stability · profiles"]
    MOD --> SUB["subgroups.py<br/>per-group AUC · cutoffs"]
    RULES --> SUB
    PLOTS["plots.py<br/>shared chart style"]
    RULES --> PIPE["scripts/run_pipeline.py"]
    MOD --> PIPE
    CLU --> PIPE
    SUB --> PIPE
    PIPE --> OUT["results/*.csv<br/>models/*.joblib"]
    OUT --> APP["app/streamlit_app.py"]
    OUT --> NB["notebooks 02–05"]
    PLOTS --> NB
```

| Module | Key functions |
|---|---|
| `config.py` | `NHANES_FILES`, `RACE_LABELS`, every clinical threshold, `RANDOM_STATE = 42` |
| `data.py` | `download_raw()`, `load_merged()`, `add_derived_measures()`, `fasting_cohort()`, `screening_cohort()` |
| `features.py` | `build_items()`, `RISK_ITEMS`, `OUTCOME_ITEMS`, `EXCLUSIVE_GROUPS`, `label()` |
| `rules.py` | `mine_rules()`, `rao_wu_replicate_weights()`, `bootstrap_rules()`, `benjamini_hochberg()`, `flag_productive()`, `permutation_null()` |
| `modeling.py` | `ada_style_score()`, `make_logistic()`, `XGBWithRace`, `cross_validate()`, `summarize_cv()`, `screening_table()`, `calibration()` |
| `clustering.py` | `PhenotypeModel`, `select_k()`, `bootstrap_stability()`, `weighted_profile()`, `item_enrichment()` |
| `subgroups.py` | `subgroup_performance()`, `bmi_cutoff_table()`, `bmi_among_cases()`, `weighted_quantile()` |
| `plots.py` | `set_style()`, `forest()`, `savefig()`, shared palettes |

### 16.2 The pipeline

`python scripts/run_pipeline.py` rebuilds every table and model the notebooks and app read (about 45 seconds). `--download` fetches raw data first; `--fast` uses fewer bootstrap and CV repeats for quick testing (do not keep its outputs).

| Output | Contents |
|---|---|
| `results/rules_weighted.csv` | All 511 candidate rules: weighted support, confidence, lift, CIs, p and q values, stability, productive flag |
| `results/rules_significant.csv` | The 59 rules with q < 0.05 that are productive |
| `results/rules_permutation_null.csv` | Rules passing the classic filter in each of 200 shuffles |
| `results/screening_cv_folds.csv`, `screening_cv_summary.csv` | Per-fold and summarized CV metrics for every model and outcome |
| `results/screening_subgroups.csv` | AUC (95 % CI), prevalence and mean prediction per race/ethnicity group |
| `results/asian_bmi_cutoffs.csv`, `bmi_among_cases.csv` | Cutoff sensitivity / flagged / PPV; BMI of people with undiagnosed diabetes |
| `results/cluster_selection.csv`, `cluster_profiles.csv`, `cluster_enrichment.csv` | BIC and silhouette by k; weighted phenotype profiles; item lift per phenotype |
| `results/cohorts.json` | Cohort sizes |
| `models/screening_undx_diabetes.joblib`, `screening_undx_dysglycemia.joblib` | Final logistic regression and XGBoost models with metadata (prevalence overall and by race) |
| `models/phenotypes.joblib` | Fitted phenotype model |

### 16.3 Tests

`python -m pytest -q` runs 11 tests on **synthetic data** (no NHANES files needed):

| Test | Checks that… |
|---|---|
| `test_unit_weights_match_mlxtend` | With equal weights, the custom miner gives exactly mlxtend's support, confidence and lift |
| `test_weights_change_support` | Weights actually change support |
| `test_exclusive_groups_never_combined` | Two age bands never appear in one rule |
| `test_benjamini_hochberg_known_values` | BH q-values match hand-computed values |
| `test_rao_wu_two_psu_strata` | Replicate weights behave correctly with 2 PSUs per stratum |
| `test_productive_flags_passenger_items` | A pure-noise item is flagged as a passenger |
| `test_outcome_items_are_mutually_exclusive` | Each person has exactly one glycemic status |
| `test_ada_style_score` | The points score matches the published rules |
| `test_cluster_names_unique` | Phenotype names are unique |
| `test_weighted_quantile_and_cutoff_yield` | Weighted median, sensitivity and PPV are correct |
| `test_asian_cutoffs_are_lower` | Asian BMI and waist cutoffs are below the standard ones |

---

## 17. Reproducing the project step by step

### 17.1 Set up the environment (Python 3.12)

```bash
git clone https://github.com/magneofico/CSC172-AssociationMining-Senyahan.git
cd CSC172-AssociationMining-Senyahan
python3.12 -m venv ml_nhnes
source ml_nhnes/bin/activate          # Windows: ml_nhnes\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name nhnes-ml --display-name "Python (nhnes-ml)"
```

### 17.2 Build everything

```bash
python scripts/run_pipeline.py --download   # downloads 9 NHANES files, rebuilds results/ and models/
python -m pytest -q                         # 11 tests
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```

### 17.3 Read the notebooks

Open `notebooks/01` → `05` in order with the **Python (nhnes-ml)** kernel (already set in each notebook). Notebooks 02–05 read the pipeline's outputs, so run the pipeline first.

### 17.4 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` tries to **build pyreadstat** and fails | The terminal is using a different Python (for example Anaconda's) because the virtual environment was moved and its activate script points to the old folder | Recreate the venv in the current folder, or run `deactivate; source ml_nhnes/bin/activate; hash -r` and check `which python` |
| `ModuleNotFoundError: No module named 'xgboost'` | Same: the wrong Python is running | Run `ml_nhnes/bin/python scripts/run_pipeline.py`; the script also prints which interpreter it is using |
| Notebook can't import `xgboost` / `nhanes_ml` | The notebook is using another kernel | Select **Python (nhnes-ml)** in the kernel picker |
| App says model or result files are missing | The pipeline hasn't been run | `python scripts/run_pipeline.py` |
| App theme or layout looks old | Streamlit reads `.streamlit/config.toml` only at startup | Stop and restart `streamlit run` from the project root |
| Numbers differ slightly from this README | A `--fast` run overwrote the outputs | Run the full pipeline again |

---

## 18. Deploying the app for free

The app runs on **Streamlit Community Cloud** (free; public link; the app sleeps after a few days without visitors and wakes in about 30 seconds).

```mermaid
flowchart LR
    G["GitHub repo<br/>(app/, src/, models/, results/)"] --> C["share.streamlit.io<br/>sign in with GitHub"]
    C --> D["Create app<br/>main file: app/streamlit_app.py<br/>Python 3.12"]
    D --> U["Public link<br/>*.streamlit.app"]
```

1. Make sure `app/`, `src/`, `models/`, `results/` and `.streamlit/` are on GitHub. The raw NHANES data is **not** needed; the app reads only the saved models and result tables.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **Create app** → choose this repository, the branch (`main`), and main file `app/streamlit_app.py`.
4. Set the app URL to `nhanes-metabolic-risk` (or any free name) and, under **Advanced settings**, choose **Python 3.12**.
5. Click **Deploy**. Dependencies come from [`app/requirements.txt`](app/requirements.txt), which pins the exact package versions used to train the saved models; saved scikit-learn and XGBoost models only load reliably with the same versions.

After pushing new commits to the branch, the app redeploys automatically. If you retrain models with newer packages, update the pins in `app/requirements.txt` too.

---

## 19. Questions a reviewer might ask

**"Why not just use mlxtend like before?"**
mlxtend cannot apply survey weights, restrict items to one side of a rule, or compute confidence intervals. The custom miner gives identical numbers to mlxtend when weights are equal (a unit test checks this) and adds those features.

**"Why did you drop the confidence ≥ 0.6 threshold?"**
Diabetes affects about 15 % of adults, so even a group with *three times* the normal rate rarely reaches 60 %. That threshold only lets through common outcomes, which is why the original list was dominated by normal HbA1c and demographic rules. Lift plus a significance test is the fairer criterion.

**"Why is the ADA baseline called 'partial'?"**
The full ADA risk test also uses family history, physical activity and gestational diabetes, which are not in the selected NHANES files. The comparison is slightly unfair to the ADA score, and the notebook says so.

**"Why weight the evaluation but not the training?"**
Weighted metrics answer "how well would this work in the U.S. population?" Training unweighted is common practice and more stable with few cases. Weighted training is listed as future work.

**"Why logistic regression over XGBoost if XGBoost has a higher AUC?"**
The difference (+0.001) is far smaller than the fold-to-fold variation (± 0.03), XGBoost wins only 44 % of folds, and logistic regression gives odds ratios that can be explained to a patient or clinician.

**"Are the clusters real?"**
They are reproducible (ARI 0.89 under resampling) and clinically interpretable, but the low silhouette shows they are regions of a continuum, not distinct diseases. That is why they are called *phenotypes*.

**"Can this be used for Filipinos?"**
Only with care. NHANES has no Philippine data and does not separate Filipinos from other Asian Americans, so notebook 05 uses U.S. Asian adults as a proxy. The model works about as well for them as for everyone, and the app's Filipino / Asian mode applies Asian cutoffs and an Asian comparison group, but it has not been validated in the Philippines. The FNRI ENNS data would allow that.

**"Does any of this prove causation?"**
No. NHANES is cross-sectional (one snapshot in time), so every result describes co-occurrence or prediction, not cause and effect.

---

## 20. Limitations

- **Single lab test:** "lab-confirmed diabetes" uses one HbA1c or glucose result; a clinical diagnosis needs confirmation, so some cases are false positives.
- **No medication data:** treated people look healthier than they would untreated; the Hyperglycemic group's HbA1c is measured *under* treatment.
- **Missing risk factors:** no family history or physical activity.
- **Internal validation only:** cross-validated within NHANES 2021–2023, not tested on another survey cycle or population.
- **Few design degrees of freedom:** 15, so survey-based intervals are wider than the sample size suggests.
- **Self-reported diagnosis:** being "told" about diabetes depends on access to healthcare.
- **Discretization:** rules depend on where continuous values are cut into categories.
- **Filipinos are not identified:** the Asian subgroup (291 adults, 19 cases) is a proxy; peso income is converted to the U.S. income measure only approximately.
- **Cross-sectional design:** no causal conclusions.

---

## 21. Future work

1. **Validate in the Philippines** with DOST-FNRI ENNS data, and retrain a Filipino-specific screening model.
2. **External validation** on the next NHANES cycle.
3. **Survey-weighted training** and a comparison with the current unweighted training.
4. **Add family history and physical activity** (NHANES `MCQ` and `PAQ` files) to complete the ADA baseline.
5. **Medication-adjusted phenotypes** using the prescription-medication file.
6. **Waist-first screening rule** for Asian adults, tested prospectively.

---

## 22. Project structure

```
.
├── README.md / README.html        this document (Markdown and formatted HTML)
├── requirements.txt               full environment (notebooks, pipeline, app, tests)
├── .streamlit/config.toml         app theme (light + dark)
├── app/
│   ├── streamlit_app.py           interactive app
│   └── requirements.txt           pinned packages for Streamlit Community Cloud
├── data/
│   ├── raw/                       NHANES .xpt files (git-ignored; --download fetches them)
│   └── processed/                 cleaned CSVs from notebook 01
├── docs/images/                   app screenshots used in this README
├── models/                        fitted screening and phenotype models (.joblib)
├── notebooks/
│   ├── 01_nhanes_overview.ipynb                 original study: EDA + Apriori
│   ├── 02_rigorous_association_rules.ipynb      weighted, tested rules
│   ├── 03_undiagnosed_diabetes_screening.ipynb  no-blood-test screening model
│   ├── 04_metabolic_phenotypes.ipynb            clustering into 4 phenotypes
│   └── 05_asian_filipino_subgroup.ipynb         Asian / Filipino subgroup
├── results/
│   ├── *.csv                      rule tables, CV metrics, subgroup and phenotype tables
│   ├── *.png                      notebook 01 figures
│   └── figures/                   notebooks 02–05 figures (07–26)
├── scripts/
│   ├── run_pipeline.py            rebuilds results/ and models/
│   └── build_readme_html.py       regenerates README.html from README.md
├── src/nhanes_ml/                 shared code (config, data, features, rules, modeling,
│                                  clustering, subgroups, plots)
└── tests/test_core.py             11 unit tests on synthetic data
```

---

## Video Presentation

[Watch the video presentation. **Click Here**.](https://youtu.be/LsGlNTCdXCc)

---

## Appendix

### A. Results files

- **Original top rules:** [results/top_25_metabolic_rules.csv](results/top_25_metabolic_rules.csv)
- Weighted rules with CIs, q-values and stability: [results/rules_weighted.csv](results/rules_weighted.csv) · significant subset: [results/rules_significant.csv](results/rules_significant.csv) · permutation null: [results/rules_permutation_null.csv](results/rules_permutation_null.csv)
- Screening cross-validation: [results/screening_cv_summary.csv](results/screening_cv_summary.csv) · per fold: [results/screening_cv_folds.csv](results/screening_cv_folds.csv)
- Subgroup performance: [results/screening_subgroups.csv](results/screening_subgroups.csv) · body-size cutoffs: [results/asian_bmi_cutoffs.csv](results/asian_bmi_cutoffs.csv) · BMI of cases: [results/bmi_among_cases.csv](results/bmi_among_cases.csv)
- Phenotypes: [selection](results/cluster_selection.csv) · [profiles](results/cluster_profiles.csv) · [enrichment](results/cluster_enrichment.csv)

### B. Figure index

| # | Figure | Notebook |
|---|---|---|
| 07 | [Weighted vs unweighted prevalence](results/figures/07_weighted_vs_unweighted_prevalence.png) | 02 |
| 08 | [Permutation null](results/figures/08_permutation_null.png) | 02 |
| 09 | [Forest plot, diabetes rules](results/figures/09_forest_diabetes.png) | 02 |
| 10 | [Forest plot, normal-glycemia rules](results/figures/10_forest_normal.png) | 02 |
| 11 | [Weighted vs unweighted lift](results/figures/11_weighted_vs_unweighted_lift.png) | 02 |
| 12 | [AUC by model](results/figures/12_screening_auc.png) | 03 |
| 13 | [ROC and PR curves](results/figures/13_roc_pr_undx_diabetes.png) | 03 |
| 14 | [Calibration](results/figures/14_calibration_undx_diabetes.png) | 03 |
| 15 | [Odds ratios](results/figures/15_odds_ratios_undx_diabetes.png) | 03 |
| 16 | [SHAP beeswarm](results/figures/16_shap_beeswarm_undx_diabetes.png) | 03 |
| 17 | [Choosing k](results/figures/17_cluster_selection.png) | 04 |
| 18 | [Phenotype centers](results/figures/18_phenotype_centers.png) | 04 |
| 19 | [Phenotypes in PCA space](results/figures/19_phenotypes_pca.png) | 04 |
| 20 | [Phenotype outcomes](results/figures/20_phenotype_outcomes.png) | 04 |
| 21 | [Phenotype enrichment](results/figures/21_phenotype_enrichment.png) | 04 |
| 22 | [Phenotype stability](results/figures/22_phenotype_stability.png) | 04 |
| 23 | [Prevalence by group](results/figures/23_prevalence_by_group.png) | 05 |
| 24 | [BMI among undiagnosed cases](results/figures/24_bmi_among_cases.png) | 05 |
| 25 | [Cutoff sensitivity](results/figures/25_cutoff_sensitivity.png) | 05 |
| 26 | [AUC by group](results/figures/26_auc_by_group.png) | 05 |

### C. References

- Centers for Disease Control and Prevention, National Center for Health Statistics. *National Health and Nutrition Examination Survey 2021–2023* data and documentation. https://wwwn.cdc.gov/nchs/nhanes/
- American Diabetes Association. *Standards of Care in Diabetes*: Classification and Diagnosis; Screening for Type 2 Diabetes (including BMI ≥ 23 for Asian Americans).
- WHO Expert Consultation (2004). Appropriate body-mass index for Asian populations and its implications for policy and intervention strategies. *The Lancet*, 363, 157–163.
- International Diabetes Federation (2006). *The IDF consensus worldwide definition of the metabolic syndrome* (ethnicity-specific waist cutoffs).
- NCEP Expert Panel (2001). Third Report of the National Cholesterol Education Program Adult Treatment Panel (ATP III).
- Whelton, P. K., et al. (2018). 2017 ACC/AHA Guideline for the Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults. *Hypertension*, 71, e13–e115.
- U.S. Department of Health and Human Services. *2023 Poverty Guidelines*.
- Philippine Statistics Authority. *2023 Full-Year Official Poverty Statistics of the Philippines*.
- Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proc. VLDB*.
- Webb, G. I. (2007). Discovering significant patterns. *Machine Learning*, 68, 1–33.
- Rao, J. N. K., & Wu, C. F. J. (1988). Resampling inference with complex survey data. *JASA*, 83, 231–241.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B*, 57, 289–300.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
