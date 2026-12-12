
from pathlib import Path
import pandas as pd

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
        ROOT_DIR
        / "data"
        / "raw"
        / "synthetic_student_responses.csv"
)

REPORT_DIR = ROOT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

assert df["data_source"].eq("synthetic").all()

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("DATA INSPECTION - SYNTHETIC DATASET")
print("=" * 65)

# ==========================================
# DATASET OVERVIEW
# ==========================================

print("\n1. DATASET SHAPE")

print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\n2. FIRST FIVE RECORDS")

print(df.head().to_string())

print("\n3. COLUMN NAMES")

for index, column in enumerate(df.columns, start=1):
    print(f"{index:02d}. {column}")

print("\n4. DATA TYPES")

print(df.dtypes)

print("\n5. DATASET INFORMATION")

df.info()

# ==========================================
# MISSING VALUES
# ==========================================

print("\n6. MISSING VALUES")

missing_values = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": (
            df.isna().mean() * 100
    ).round(2)
})

print(missing_values.to_string())

# ==========================================
# DUPLICATE RECORDS
# ==========================================

print("\n7. DUPLICATE RECORDS")

print(f"Duplicate rows: {df.duplicated().sum()}")

print(
    f"Duplicate IDs: "
    f"{df['synthetic_id'].duplicated().sum()}"
)

# ==========================================
# UNIQUE VALUES
# ==========================================

print("\n8. UNIQUE VALUES")

for column in df.columns:
    print(f"{column}: {df[column].nunique()}")

# ==========================================
# CATEGORICAL DISTRIBUTIONS
# ==========================================

categorical_columns = [
    "faculty",
    "study_year",
    "gpa_range",
    "study_hours",
    "attendance",
    "sleep_hours",
    "employment_hours",
    "academic_stress",
    "ai_frequency",
    "library_usage"
]

distribution_reports = []

print("\n9. CATEGORICAL DISTRIBUTIONS")

for column in categorical_columns:

    print("\n" + "-" * 45)
    print(column.upper())
    print("-" * 45)

    counts = df[column].value_counts(dropna=False)

    percentages = (
            df[column].value_counts(
                normalize=True,
                dropna=False
            ) * 100
    ).round(2)

    distribution = pd.DataFrame({
        "count": counts,
        "percentage": percentages
    })

    print(distribution.to_string())

    distribution = (
        distribution
        .rename_axis("category")
        .reset_index()
    )

    distribution.insert(0, "variable", column)

    distribution_reports.append(distribution)

# ==========================================
# NUMERICAL VARIABLES
# ==========================================

numerical_columns = [
    "academic_satisfaction",
    "time_management",
    "workload_difficulty",
    "study_environment",
    "academic_support",
    "university_satisfaction"
]

print("\n10. NUMERICAL STATISTICS")

numerical_summary = (
    df[numerical_columns]
    .describe()
    .transpose()
    .round(2)
)

print(numerical_summary.to_string())

# ==========================================
# DATA QUALITY VALIDATION
# ==========================================

print("\n11. DATA QUALITY VALIDATION")

quality_checks = {
    "Expected row count": len(df) == 300,
    "Expected column count": len(df.columns) == 24,
    "Unique record IDs": df["synthetic_id"].is_unique,
    "Synthetic data source": (
        df["data_source"].eq("synthetic").all()
    ),
    "Valid rating scales": (
        df[numerical_columns]
        .isin([1, 2, 3, 4, 5])
        .all()
        .all()
    )
}

for name, result in quality_checks.items():

    status = "PASSED" if result else "FAILED"

    print(f"{name}: {status}")

# ==========================================
# COLUMN SUMMARY
# ==========================================

column_summary = pd.DataFrame({
    "column": df.columns,
    "data_type": df.dtypes.astype(str).values,
    "non_null_count": df.notna().sum().values,
    "missing_count": df.isna().sum().values,
    "unique_values": df.nunique().values
})

# ==========================================
# SAVE REPORTS
# ==========================================

column_summary.to_csv(
    REPORT_DIR / "synthetic_column_summary.csv",
    index=False
)

missing_values.to_csv(
    REPORT_DIR / "synthetic_missing_values_report.csv",
    index_label="column"
)

df.describe(include="all").transpose().to_csv(
    REPORT_DIR / "synthetic_descriptive_statistics.csv",
    index_label="column"
)

pd.concat(
    distribution_reports,
    ignore_index=True
).to_csv(
    REPORT_DIR / "synthetic_categorical_distributions.csv",
    index=False
)

numerical_summary.to_csv(
    REPORT_DIR / "synthetic_numerical_statistics.csv",
    index_label="variable"
)

pd.DataFrame([
    {
        "check": name,
        "passed": result
    }
    for name, result in quality_checks.items()
]).to_csv(
    REPORT_DIR / "synthetic_data_quality_report.csv",
    index=False
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("DATA INSPECTION SUMMARY")
print("=" * 65)

print(f"Total records: {len(df)}")
print(f"Total variables: {len(df.columns)}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicate records: {df.duplicated().sum()}")

print(
    f"Quality checks passed: "
    f"{sum(quality_checks.values())}"
    f"/{len(quality_checks)}"
)

print("\nGenerated reports: 6")
print(f"Reports directory: {REPORT_DIR}")

print("\n" + "=" * 65)
print("DATA INSPECTION COMPLETED SUCCESSFULLY")
print("=" * 65)
