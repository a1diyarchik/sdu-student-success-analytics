
from pathlib import Path
import json
import shutil

import pandas as pd
import joblib

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
SQL_DIR = REPORT_DIR / "sql_analysis"
STAT_DIR = REPORT_DIR / "statistical_analysis"
ML_DIR = REPORT_DIR / "machine_learning"
MODEL_DIR = ROOT / "models"

APP_DIR = ROOT / "app_data"

APP_DIR.mkdir(parents=True, exist_ok=True)

generated_files = []

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("STREAMLIT DATA PREPARATION")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def save_csv(dataframe, filename):

    path = APP_DIR / filename

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    generated_files.append(filename)

    print(
        f"Created: {filename} "
        f"({len(dataframe)} rows)"
    )


def save_json(data, filename):

    path = APP_DIR / filename

    with path.open(
            "w",
            encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    generated_files.append(filename)

    print(f"Created: {filename}")


def copy_file(source, filename=None):

    if not source.exists():

        raise FileNotFoundError(
            f"Required file not found: {source}"
        )

    filename = filename or source.name

    destination = APP_DIR / filename

    shutil.copy2(
        source,
        destination
    )

    generated_files.append(filename)

    print(f"Copied: {filename}")


# ==========================================
# 1. LOAD CLEAN STUDENT DATA
# ==========================================

print("\n1. LOADING CLEAN STUDENT DATA")
print("-" * 65)

df = pd.read_csv(
    DATA_DIR / "clean_student_data.csv",
    encoding="utf-8-sig"
)

assert df["synthetic_id"].is_unique
assert df["data_source"].eq("synthetic").all()
assert len(df) == 300

print(f"Records: {len(df)}")
print(f"Columns: {len(df.columns)}")

save_csv(
    df,
    "student_records.csv"
)

# ==========================================
# 2. BUSINESS METRICS
# ==========================================

print("\n2. PREPARING EXECUTIVE METRICS")
print("-" * 65)

metrics = {

    "total_records": int(len(df)),

    "total_faculties": int(
        df["faculty"].nunique()
    ),

    "total_study_years": int(
        df["study_year"].nunique()
    ),

    "high_gpa_count": int(
        df["high_gpa"].sum()
    ),

    "high_gpa_rate": round(
        float(df["high_gpa"].mean() * 100),
        2
    ),

    "academic_risk_count": int(
        df["low_gpa"].sum()
    ),

    "academic_risk_rate": round(
        float(df["low_gpa"].mean() * 100),
        2
    ),

    "high_attendance_rate": round(
        float(df["high_attendance"].mean() * 100),
        2
    ),

    "employment_rate": round(
        float(df["employed"].mean() * 100),
        2
    ),

    "ai_users": int(
        df["ai_user"].sum()
    ),

    "ai_usage_rate": round(
        float(df["ai_user"].mean() * 100),
        2
    ),

    "frequent_ai_usage_rate": round(
        float(df["frequent_ai_usage"].mean() * 100),
        2
    ),

    "high_stress_rate": round(
        float(df["high_stress"].mean() * 100),
        2
    ),

    "high_workload_rate": round(
        float(df["high_workload"].mean() * 100),
        2
    ),

    "academic_satisfaction": round(
        float(df["academic_satisfaction"].mean()),
        2
    ),

    "university_satisfaction": round(
        float(df["university_satisfaction"].mean()),
        2
    ),

    "academic_support": round(
        float(df["academic_support"].mean()),
        2
    ),

    "study_environment": round(
        float(df["study_environment"].mean()),
        2
    ),

    "time_management": round(
        float(df["time_management"].mean()),
        2
    ),

    "ai_helpfulness": round(
        float(df["ai_helpfulness_score"].mean()),
        2
    ),

    "sleep_7_to_8_hours_rate": round(
        float(df["sleep_7_to_8_hours"].mean() * 100),
        2
    ),

    "improvements_provided": int(
        df["improvements_provided"].sum()
    ),

    "data_source": "synthetic"
}

save_json(
    metrics,
    "business_metrics.json"
)

# ==========================================
# 3. SQL ANALYTICS REPORTS
# ==========================================

print("\n3. PREPARING SQL ANALYTICS")
print("-" * 65)

sql_files = {

    "01_executive_overview.csv":
        "executive_overview.csv",

    "02_faculty_distribution.csv":
        "faculty_distribution.csv",

    "03_study_year_distribution.csv":
        "study_year_distribution.csv",

    "04_gpa_distribution.csv":
        "gpa_distribution.csv",

    "05_faculty_performance.csv":
        "faculty_performance.csv",

    "06_study_year_performance.csv":
        "study_year_performance.csv",

    "07_attendance_performance.csv":
        "attendance_performance.csv",

    "08_study_hours_performance.csv":
        "study_hours_performance.csv",

    "09_employment_performance.csv":
        "employment_performance.csv",

    "10_employment_hours_analysis.csv":
        "employment_hours_analysis.csv",

    "11_sleep_duration_analysis.csv":
        "sleep_duration_analysis.csv",

    "12_workload_analysis.csv":
        "workload_analysis.csv",

    "13_academic_stress_analysis.csv":
        "academic_stress_analysis.csv",

    "14_time_management_analysis.csv":
        "time_management_analysis.csv",

    "15_ai_usage_frequency.csv":
        "ai_usage_frequency.csv",

    "16_ai_users_comparison.csv":
        "ai_users_comparison.csv",

    "17_ai_usage_purposes.csv":
        "ai_usage_purposes.csv",

    "18_academic_challenges.csv":
        "academic_challenges.csv",

    "19_library_usage_analysis.csv":
        "library_usage_analysis.csv",

    "20_academic_support_analysis.csv":
        "academic_support_analysis.csv",

    "21_improvement_suggestions.csv":
        "improvement_suggestions.csv",

    "22_faculty_ranking.csv":
        "faculty_ranking.csv",

    "23_faculty_overall_comparison.csv":
        "faculty_overall_comparison.csv",

    "24_study_habits_segmentation.csv":
        "study_habits_segmentation.csv",

    "25_faculty_year_comparison.csv":
        "faculty_year_comparison.csv"
}

for source_name, output_name in sql_files.items():

    copy_file(
        SQL_DIR / source_name,
        output_name
    )

# ==========================================
# 4. STATISTICAL ANALYSIS
# ==========================================

print("\n4. PREPARING STATISTICAL REPORTS")
print("-" * 65)

statistical_files = [

    "spearman_correlations.csv",

    "chi_square_tests.csv",

    "mann_whitney_tests.csv",

    "kruskal_wallis_tests.csv",

    "hypothesis_testing_results.csv",

    "ordinal_logistic_regression.csv",

    "ordinal_model_summary.txt",

    "ordinal_model_fit.csv",

    "statistical_analysis_summary.csv"
]

for filename in statistical_files:

    copy_file(
        STAT_DIR / filename
    )

copy_file(
    REPORT_DIR / "spearman_correlation_matrix.csv"
)

# ==========================================
# 5. MACHINE LEARNING REPORTS
# ==========================================

print("\n5. PREPARING MACHINE LEARNING REPORTS")
print("-" * 65)

ml_files = [

    "class_distribution.csv",

    "feature_dictionary.csv",

    "feature_config.json",

    "model_comparison.csv",

    "feature_set_comparison.csv",

    "threshold_optimization.csv",

    "oof_predictions.csv",

    "model_training_summary.csv",

    "test_evaluation_metrics.csv",

    "classification_report_default.csv",

    "classification_report_optimized.csv",

    "test_predictions.csv",

    "feature_importance.csv",

    "bootstrap_confidence_intervals.csv",

    "model_evaluation_summary.json"
]

for filename in ml_files:

    copy_file(
        ML_DIR / filename
    )

# ==========================================
# 6. COPY TRAINED MODEL
# ==========================================

print("\n6. PREPARING MODEL ARTIFACT")
print("-" * 65)

copy_file(
    MODEL_DIR / "best_model.joblib"
)

copy_file(
    MODEL_DIR / "model_metadata.json"
)

# Load only the trusted model created
# locally by our own training pipeline.

artifact = joblib.load(
    APP_DIR / "best_model.joblib"
)

assert artifact["data_source"] == "synthetic"

assert artifact["deployment_approved"] is False

print(f"Selected model: {artifact['model_name']}")

print(f"Feature set: {artifact['feature_set']}")

print(f"Features: {len(artifact['features'])}")

print(
    f"Classification threshold: "
    f"{artifact['threshold']:.4f}"
)

# ==========================================
# 7. PREPARE SCENARIO SIMULATOR
# ==========================================

print("\n7. PREPARING SCENARIO SIMULATOR")
print("-" * 65)

scenario_options = {

    "study_year_code": {
        "1st year": 1,
        "2nd year": 2,
        "3rd year": 3,
        "4th year": 4
    },

    "study_hours_code": {
        "0-5 hours": 0,
        "6-10 hours": 1,
        "11-15 hours": 2,
        "16-20 hours": 3,
        "21+ hours": 4
    },

    "attendance_code": {
        "Below 50%": 0,
        "50-69%": 1,
        "70-84%": 2,
        "85-94%": 3,
        "95-100%": 4
    },

    "deadline_completion_code": {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Always": 4
    },

    "sleep_hours_code": {
        "Below 5 hours": 0,
        "5-6 hours": 1,
        "7-8 hours": 2,
        "9+ hours": 3
    },

    "employment_hours_code": {
        "Not employed": 0,
        "1-10 hours": 1,
        "11-20 hours": 2,
        "21-30 hours": 3,
        "31+ hours": 4
    },

    "academic_stress_code": {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Always": 4
    },

    "ai_frequency_code": {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Daily": 4
    },

    "online_resources_code": {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Daily": 4
    },

    "library_usage_code": {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Daily": 4
    }
}

save_json(
    scenario_options,
    "scenario_options.json"
)

# ==========================================
# 8. PROJECT INFORMATION
# ==========================================

print("\n8. PREPARING PROJECT INFORMATION")
print("-" * 65)

project_info = {

    "project_name":
        "SDU Student Success Analytics",

    "subtitle":
        "Academic Decision Support System",

    "author":
        "Aldiyar Nassyrov",

    "project_type":
        "Independent Educational Analytics Portfolio Project",

    "institution_context":
        "SDU University, Kazakhstan",

    "data_source":
        "Synthetic demonstration data",

    "total_records":
        len(df),

    "raw_columns":
        24,

    "cleaned_columns":
        len(df.columns),

    "sql_queries":
        len(sql_files),

    "statistical_tests":
        len(pd.read_csv(
            STAT_DIR
            / "hypothesis_testing_results.csv"
        )),

    "models_compared":
        int(pd.read_csv(
            ML_DIR / "model_comparison.csv"
        )["model"].nunique()),

    "visualizations":
        len(list(
            (ROOT / "visualizations").glob("*.png")
        )),

    "technologies": [
        "Python",
        "Pandas",
        "NumPy",
        "SQLite",
        "SQL",
        "SciPy",
        "Statsmodels",
        "Scikit-learn",
        "Matplotlib",
        "Seaborn",
        "Plotly",
        "Power BI",
        "Streamlit"
    ],

    "limitations": [
        "All student records are synthetic.",
        "Results are not official SDU statistics.",
        "No real student responses were collected.",
        "The model demonstrates analytical methods.",
        "The model is not validated for real student decisions.",
        "Statistical associations do not establish causality."
    ]
}

save_json(
    project_info,
    "project_info.json"
)

# ==========================================
# 9. FINAL VALIDATION
# ==========================================

print("\n9. FINAL VALIDATION")
print("-" * 65)

with (
        APP_DIR / "model_evaluation_summary.json"
).open("r", encoding="utf-8") as file:

    evaluation = json.load(file)

with (
        APP_DIR / "model_metadata.json"
).open("r", encoding="utf-8") as file:

    model_metadata = json.load(file)

sql_execution = pd.read_csv(
    SQL_DIR / "sql_execution_report.csv"
)

checks = {

    "Expected student records":
        len(df) == 300,

    "Unique record IDs":
        df["synthetic_id"].is_unique,

    "Synthetic data preserved":
        df["data_source"].eq("synthetic").all(),

    "All SQL queries successful":
        len(sql_execution) == 25
        and sql_execution["status"].eq("PASSED").all(),

    "All SQL reports prepared":
        len(sql_files) == 25
        and all(
            (APP_DIR / name).exists()
            for name in sql_files.values()
        ),

    "Model evaluation completed":
        model_metadata["test_evaluation_completed"] is True,

    "Model and evaluation match":
        artifact["experiment_id"] == evaluation["experiment_id"],

    "All generated files exist":
        all(
            (APP_DIR / filename).exists()
            for filename in generated_files
        ),

    "No real-world deployment approval":
        artifact["deployment_approved"] is False
}

for name, passed in checks.items():

    status = "PASSED" if passed else "FAILED"

    print(f"{name}: {status}")

if not all(checks.values()):

    raise ValueError(
        "Application data validation failed."
    )

# ==========================================
# 10. SAVE APPLICATION MANIFEST
# ==========================================

manifest_rows = []

for filename in generated_files:

    path = APP_DIR / filename

    manifest_rows.append({

        "filename": filename,

        "size_bytes": path.stat().st_size,

        "data_source": "synthetic"
    })

manifest = pd.DataFrame(
    manifest_rows
)

save_csv(
    manifest,
    "app_data_manifest.csv"
)

total_size = sum(
    (APP_DIR / name).stat().st_size
    for name in generated_files
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("STREAMLIT DATA PREPARATION SUMMARY")
print("=" * 65)

print(f"Student records: {len(df)}")
print(f"Data columns: {len(df.columns)}")
print(f"SQL reports: {len(sql_files)}")
print(f"Statistical reports: {len(statistical_files) + 1}")
print(f"Machine learning reports: {len(ml_files)}")
print(f"Selected model: {artifact['model_name']}")
print(f"Files prepared: {len(generated_files)}")

print(
    f"Total application data size: "
    f"{total_size / (1024 ** 2):.2f} MB"
)

print(
    f"Quality checks: "
    f"{sum(checks.values())}/{len(checks)}"
)

print("Data source: Synthetic")

print(f"\nApplication data saved to:\n{APP_DIR}")

print("\n" + "=" * 65)
print("STREAMLIT DATA PREPARATION COMPLETED")
print("=" * 65)
