## Discovering Metabolic Risk Clusters in the NHANES 2021–2023 Population: An Association Rule Mining Approach    

*Population-level exploratory analysis using NHANES health survey data*    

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


## Video Presentation

[Watch the video presentation. **Click Here**.](https://youtu.be/LsGlNTCdXCc)


## Appendix Full Results
**Complete rules CSV:** [results/top_25_metabolic_rules.csv](results/top_25_metabolic_rules.csv)