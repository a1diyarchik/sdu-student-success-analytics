
# 🎓 SDU Student Success Analytics

### Academic Decision Support System

An end-to-end educational analytics project combining
data engineering, advanced SQL, statistical analysis,
machine learning, business intelligence, and interactive
data visualization.

Developed by **Aldiyar Nassyrov**,
Computer Science student at SDU University, Kazakhstan.

![Python](https://img.shields.io/badge/Python-4D6080?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-F4721E)
![Power BI](https://img.shields.io/badge/Power_BI-E9D9CA?logo=powerbi&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-4D6080?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Machine_Learning-F4721E?logo=scikitlearn&logoColor=white)

---

## 📌 Project Overview

The SDU Academic Decision Support System is an independent
portfolio project designed to demonstrate how educational
data analytics can support academic decision-making.

The project explores relationships between academic
performance, study habits, attendance, academic workload,
wellbeing, AI usage, and university experience.

It integrates descriptive analytics, statistical
hypothesis testing, predictive modeling, and interactive
dashboards within a unified analytical system.

> **Data Transparency:** This project uses a reproducible
> synthetic dataset of 300 student scenarios.
> No real student responses were collected.
> Results are not official SDU University statistics
> and must not be used for real student decisions.

---

## 🎯 Project Objectives

- Develop an end-to-end educational analytics pipeline.
- Explore factors associated with simulated academic performance.
- Apply statistical hypothesis testing and ordinal regression.
- Develop and evaluate machine learning classification models.
- Create interactive business intelligence dashboards.
- Build an academic scenario simulation tool.
- Demonstrate reproducible and responsible data analytics.

---

## 📊 Project Highlights

| Component | Result |
|---|---:|
| Synthetic Student Records | 300 |
| Original Variables | 24 |
| Processed Variables | 60 |
| Engineered ML Features | 4 |
| Total Predictive Features | 18 |
| Advanced SQL Queries | 25 |
| SQL Analytical Views | 5 |
| Database Indexes | 6 |
| Statistical Tests | 32 |
| ML Models Compared | 5 |
| ML Experiments | 9 |
| Hyperparameter Configurations | 161 |
| Python Visualizations | 35 |
| Power BI Pages | 5 |
| Streamlit Pages | 8 |

---

## 📈 Executive Overview

| Academic Indicator | Result |
|---|---:|
| High GPA Rate (≥ 3.00) | 43.00% |
| Low GPA Rate (Below 2.50) | 19.00% |
| High Attendance Rate | 62.67% |
| Employment Rate | 53.67% |
| Frequent AI Usage | 50.67% |
| High Academic Stress | 40.00% |
| High Academic Workload | 44.33% |
| Academic Satisfaction | 3.24 / 5 |
| University Satisfaction | 2.90 / 5 |

All indicators describe the synthetic demonstration
dataset rather than the actual university population.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Survey and Research Design] --> B[Synthetic Data Generation]
    B --> C[Data Inspection]
    C --> D[Data Cleaning and Preprocessing]
    D --> E[SQLite Database]
    E --> F[Advanced SQL Analysis]
    F --> G[Exploratory Data Analysis]
    D --> H[Statistical Analysis]
    D --> I[Feature Engineering]
    I --> J[Machine Learning]
    J --> K[Model Evaluation]
    G --> L[Power BI Dashboard]
    H --> M[Streamlit Application]
    K --> M
    F --> M
    M --> N[Academic Scenario Simulator]
```

---

## 🔍 Data Engineering

The data preprocessing pipeline includes:

- Dataset inspection and quality validation
- Duplicate detection
- Missing value handling
- Text standardization
- Ordinal variable encoding
- Multiple-response feature encoding
- Analytical indicator generation
- Feature engineering
- Target leakage checks

All 300 records were retained during preprocessing,
and the final dataset contains 60 variables.

Structural missing values in AI helpfulness were
preserved for scenarios that do not use AI tools.

---

## 🗄️ SQL Analytics

A SQLite database was developed to support structured
academic analysis.

The project contains 25 analytical SQL queries using:

- GROUP BY and aggregate functions
- CASE WHEN expressions
- Common Table Expressions (CTEs)
- INNER JOIN and CROSS JOIN
- Subqueries
- Window functions
- DENSE_RANK
- HAVING clauses
- Analytical views and indexes

**SQL execution success rate: 100%.**

[View SQL Analysis](sql/analysis.sql)

---

## 📉 Exploratory Data Analysis

### GPA Distribution

![GPA Distribution](visualizations/03_gpa_distribution.png)

### Study Hours and Academic Performance

![Study Hours](visualizations/07_study_hours_vs_gpa.png)

### Academic Workload and Stress

![Workload](visualizations/10_workload_vs_stress.png)

### Correlation Analysis

![Correlation Matrix](visualizations/19_correlation_heatmap.png)

The project includes 35 visualizations covering
descriptive analytics, statistical relationships,
and machine learning performance.

---

## 📐 Statistical Analysis

The following statistical methods were applied:

- Spearman rank correlation
- Chi-square test of independence
- Cramér's V
- Mann–Whitney U test
- Kruskal–Wallis test
- Ordinal logistic regression
- Benjamini–Hochberg FDR correction
- Effect size estimation

### Statistical Results

| Factor | Spearman Correlation with GPA |
|---|---:|
| Study Hours | +0.2907 |
| Deadline Completion | +0.2149 |
| Attendance | +0.1502 |
| Academic Workload | -0.2390 |
| Academic Stress | -0.1903 |
| AI Usage Frequency | +0.0299 |

A total of 32 statistical tests were performed.
Twelve tests remained statistically significant
after FDR correction.

### Ordinal Logistic Regression

| Predictor | Odds Ratio | Significant |
|---|---:|---|
| Study Hours | 1.4576 | Yes |
| Attendance | 1.4188 | Yes |
| Academic Workload | 0.6984 | Yes |
| Employment Hours | 0.9844 | No |
| Sleep Duration | 0.9892 | No |
| AI Frequency | 1.0536 | No |
| Academic Support | 1.0033 | No |

![Odds Ratios](visualizations/23_ordinal_regression_odds_ratios.png)

These associations reflect the simulation design
and do not establish real-world relationships
or causal effects.

---

## 🤖 Machine Learning

The predictive analytics component demonstrates
binary classification of simulated academic outcomes.

### Target Variable

- Class 0: GPA 2.50 or above
- Class 1: GPA below 2.50

The GPA threshold is a demonstration assumption,
not an official university academic policy.

### Models Evaluated

1. Dummy Classifier
2. Logistic Regression
3. Random Forest
4. Gradient Boosting
5. Support Vector Machine

### Training Methodology

- Stratified 80/20 train-test split
- 240 training records
- 60 testing records
- Five-fold stratified cross-validation
- GridSearchCV hyperparameter optimization
- Base versus extended feature comparison
- Average Precision-based model selection
- Out-of-fold threshold optimization

### Selected Model

**Gradient Boosting — Extended Feature Set**

| Evaluation Metric | Test Result |
|---|---:|
| ROC-AUC | 0.7115 |
| Average Precision | 0.4154 |
| Recall | 81.82% |
| Precision | 23.68% |
| Balanced Accuracy | 61.32% |
| Accuracy | 48.33% |
| F1-score | 0.3673 |
| F2-score | 0.5488 |
| Optimized Threshold | 0.1362 |

### Model Comparison

![Model Comparison](visualizations/26_cv_model_comparison.png)

### Confusion Matrix

![Confusion Matrix](visualizations/28_confusion_matrix_optimized.png)

### ROC Curve

![ROC Curve](visualizations/29_roc_curve.png)

### Precision-Recall Curve

![PR Curve](visualizations/30_precision_recall_curve.png)

### Feature Importance

![Feature Importance](visualizations/32_feature_importance.png)

The optimized model identified 9 of 11 positive
test scenarios but produced 29 false positives.

Threshold optimization improved recall at the expense
of precision and overall accuracy.

The model is a methodological demonstration and
is not validated for real-world student assessment.

---

## 🖥️ Power BI Dashboard

The Power BI report contains five dashboard pages:

1. Executive Overview
2. Academic Performance
3. Faculty Comparison
4. Student Risk Analysis
5. Recommendations & Insights

The report uses static dashboard designs to present
educational analytics concepts. Interactive filtering
is implemented separately in the Streamlit application.

[Power BI Report](dashboards/SDU_Student_Success_Analytics.pbix)

---

## 🌐 Streamlit Application

The interactive web application includes eight sections:

- Executive Overview
- Academic Performance
- Study Habits & Wellbeing
- AI & University Experience
- Statistical Analysis
- Machine Learning
- Scenario Simulator
- About the Project

### Application Features

- Interactive faculty and study-year filters
- Dynamic KPI calculations
- Interactive Plotly charts
- Statistical analysis reports
- Machine learning evaluation
- Fictional academic scenario simulation
- Synthetic dataset download

### Live Demo

[![Streamlit App](https://img.shields.io/badge/Live_Dashboard-2C5530?logo=streamlit&logoColor=white)](https://sdu-student-success-analytics.streamlit.app/)

Explore the interactive academic analytics dashboard,
statistical results, machine learning evaluation,
and scenario simulator.

[Launch Interactive Dashboard](https://sdu-student-success-analytics.streamlit.app/)

### Application Preview

![Streamlit Dashboard](screenshots/streamlit_overview.png)


## 🎨 Design System

| Color | HEX |
|---|---|
| Golden Brown | `#99621E` |
| Raw Sienna | `#D38B5D` |
| Lemon Yellow | `#F3FFB6` |
| Russian Green | `#739E82` |
| Hunter Green | `#2C5530` |

## 📄 Research Report

The research report documents the project's methodology,
statistical results, machine learning experiments,
evaluation outcomes, and methodological limitations.

[Download Research Report](research/SDU_Research_Report.docx)

---

## 🛠️ Technologies

### Data Processing

Python, Pandas, NumPy

### Database

SQLite, SQL

### Statistical Analysis

SciPy, Statsmodels

### Machine Learning

Scikit-learn, Joblib

### Data Visualization

Matplotlib, Seaborn, Plotly

### Business Intelligence

Power BI

### Web Application

Streamlit

### Development

Git, GitHub, IntelliJ IDEA

---

## 📁 Project Structure

```text
sdu-student-success-analytics/
│
├── .streamlit/
│   └── config.toml
├── app_data/
├── dashboards/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   ├── sql_analysis/
│   ├── statistical_analysis/
│   └── machine_learning/
├── research/
├── screenshots/
├── sql/
│   └── analysis.sql
├── src/
│   ├── generate_synthetic_data.py
│   ├── data_inspection.py
│   ├── data_cleaning.py
│   ├── database_setup.py
│   ├── sql_analysis.py
│   ├── eda.py
│   ├── statistical_analysis.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── prepare_app_data.py
├── visualizations/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Run Locally

### Clone the Repository

```bash
git clone https://github.com/a1diyarchik/sdu-student-success-analytics.git
cd sdu-student-success-analytics
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch the Application

```bash
python -m streamlit run app.py
```

### Reproduce the Full Analytical Pipeline

```bash
python src/generate_synthetic_data.py
python src/data_inspection.py
python src/data_cleaning.py
python src/database_setup.py
python src/sql_analysis.py
python src/eda.py
python src/statistical_analysis.py
python src/feature_engineering.py
python src/model_training.py
python src/model_evaluation.py
python src/prepare_app_data.py
```

---

## ⚠️ Limitations

- The dataset is entirely synthetic.
- No real student survey responses were collected.
- Several statistical relationships reflect the
  assumptions of the data generator.
- The test dataset is small and contains only
  11 positive cases.
- The model has not been externally validated.
- The full dataset was explored before model development.
- Composite scores are not validated educational instruments.
- The proportional odds assumption was not independently tested.
- Predictive scores must not be used for real academic decisions.

---

## 🔮 Future Improvements

- Collect anonymous real-world data with appropriate approval.
- Validate findings using representative samples.
- Expand the dataset across academic semesters.
- Introduce longitudinal analysis.
- Evaluate model calibration and fairness.
- Develop fully interactive Power BI reports.
- Conduct external model validation.

---

## 👨‍💻 Author

**Aldiyar Nassyrov**

Computer Science Student  
SDU University, Kazakhstan

Interested in Data Analytics, Business Intelligence,
Statistical Modeling, and Machine Learning.

- [GitHub](https://github.com/a1diyarchik)
- [Portfolio Website](https://a1diyarchik.github.io/)

---

*Independent educational analytics portfolio project.
Not an official SDU University system.*
