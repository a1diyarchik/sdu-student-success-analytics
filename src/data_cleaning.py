
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = (
        ROOT_DIR / "data" / "raw"
        / "synthetic_student_responses.csv"
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = (
        PROCESSED_DIR / "clean_student_data.csv"
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

original_rows = len(df)
original_columns = len(df.columns)

assert df["data_source"].eq("synthetic").all()

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("DATA CLEANING AND PREPROCESSING")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

print(f"\nOriginal rows: {original_rows}")
print(f"Original columns: {original_columns}")

# ==========================================
# 1. STANDARDIZE TEXT
# ==========================================

print("\n1. STANDARDIZING TEXT VALUES")

text_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in text_columns:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

print("Text standardization completed.")

# ==========================================
# 2. REMOVE DUPLICATE RECORDS
# ==========================================

print("\n2. CHECKING DUPLICATES")

duplicate_rows = int(df.duplicated().sum())

df = df.drop_duplicates().copy()

if df["synthetic_id"].duplicated().any():
    raise ValueError("Conflicting record IDs detected.")

print(f"Duplicate rows removed: {duplicate_rows}")
print(f"Remaining records: {len(df)}")

# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

print("\n3. HANDLING MISSING VALUES")

missing_before = int(df.isna().sum().sum())

missing_improvements = int(
    df["improvements"].isna().sum()
)

df["improvements_provided"] = (
    df["improvements"].notna().astype(int)
)

df["improvements"] = (
    df["improvements"].fillna("No response")
)

print(f"Missing values before: {missing_before}")

print(
    f"Optional improvement responses missing: "
    f"{missing_improvements}"
)

unexpected_missing = df.isna().sum()
unexpected_missing = unexpected_missing[
    unexpected_missing > 0
    ]

if not unexpected_missing.empty:
    raise ValueError(
        f"Unexpected missing values:\n{unexpected_missing}"
    )

# ==========================================
# 4. VALIDATE RATING SCALES
# ==========================================

print("\n4. VALIDATING RATING SCALES")

rating_columns = [
    "academic_satisfaction",
    "time_management",
    "workload_difficulty",
    "study_environment",
    "academic_support",
    "university_satisfaction"
]

for column in rating_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="raise"
    )

    if not df[column].isin(range(1, 6)).all():
        raise ValueError(
            f"Invalid rating detected in {column}"
        )

    df[column] = df[column].astype(int)

print("All rating scales are valid (1-5).")

# ==========================================
# 5. ORDINAL ENCODING
# ==========================================

print("\n5. ENCODING ORDINAL VARIABLES")

def ordinal_encode(source, target, categories):

    mapping = {
        value: index
        for index, value in enumerate(categories)
    }

    encoded = df[source].map(mapping)

    if encoded.isna().any():

        unknown = df.loc[
            encoded.isna(), source
        ].unique()

        raise ValueError(
            f"Unknown categories in {source}: {unknown}"
        )

    df[target] = encoded.astype(int)

    print(f"Created: {target}")


ordinal_encode(
    "study_year",
    "study_year_code",
    ["1st", "2nd", "3rd", "4th"]
)

# Use 1-4 for study year
df["study_year_code"] += 1

ordinal_encode(
    "gpa_range",
    "gpa_category",
    [
        "Below 2.00",
        "2.00–2.49",
        "2.50–2.99",
        "3.00–3.49",
        "3.50–4.00"
    ]
)

ordinal_encode(
    "study_hours",
    "study_hours_code",
    [
        "0–5",
        "6–10",
        "11–15",
        "16–20",
        "21+"
    ]
)

ordinal_encode(
    "attendance",
    "attendance_code",
    [
        "Below 50%",
        "50–69%",
        "70–84%",
        "85–94%",
        "95–100%"
    ]
)

ordinal_encode(
    "sleep_hours",
    "sleep_hours_code",
    [
        "Below 5",
        "5–6",
        "7–8",
        "9+"
    ]
)

ordinal_encode(
    "employment_hours",
    "employment_hours_code",
    [
        "0",
        "1–10",
        "11–20",
        "21–30",
        "31+"
    ]
)

frequency_scale = [
    "Never",
    "Rarely",
    "Sometimes",
    "Often",
    "Always"
]

usage_scale = [
    "Never",
    "Rarely",
    "Sometimes",
    "Often",
    "Daily"
]

ordinal_encode(
    "deadline_completion",
    "deadline_completion_code",
    frequency_scale
)

ordinal_encode(
    "academic_stress",
    "academic_stress_code",
    frequency_scale
)

ordinal_encode(
    "ai_frequency",
    "ai_frequency_code",
    usage_scale
)

ordinal_encode(
    "online_resources",
    "online_resources_code",
    usage_scale
)

ordinal_encode(
    "library_usage",
    "library_usage_code",
    usage_scale
)

# ==========================================
# 6. AI HELPFULNESS
# ==========================================

print("\n6. PROCESSING AI HELPFULNESS")

df["ai_user"] = (
        df["ai_frequency"] != "Never"
).astype(int)

df["ai_helpfulness_score"] = pd.to_numeric(
    df["ai_helpfulness"].replace(
        "Not applicable",
        pd.NA
    ),
    errors="raise"
).astype("Int64")

ai_users = df["ai_user"].eq(1)
non_ai_users = df["ai_user"].eq(0)

assert df.loc[
    ai_users, "ai_helpfulness_score"
].isin(range(1, 6)).all()

assert df.loc[
    non_ai_users, "ai_helpfulness_score"
].isna().all()

print(f"AI users: {int(df['ai_user'].sum())}")

print(
    f"Non-AI users: "
    f"{int(non_ai_users.sum())}"
)

# ==========================================
# 7. MULTIPLE RESPONSE ENCODING
# ==========================================

print("\n7. ENCODING MULTIPLE RESPONSE QUESTIONS")

ai_purpose_mapping = {
    "Understanding topics": "ai_understanding",
    "Coding": "ai_coding",
    "Writing": "ai_writing",
    "Exam preparation": "ai_exam_preparation",
    "Research": "ai_research"
}

challenge_mapping = {
    "Time management": "challenge_time_management",
    "Difficult subjects": "challenge_difficult_subjects",
    "Workload": "challenge_workload",
    "Motivation": "challenge_motivation",
    "Language barriers": "challenge_language",
    "Limited resources": "challenge_resources"
}



def encode_multiple_responses(
        source_column,
        option_mapping,
        allowed_extra=None):

    # Parse multiple-choice responses
    parsed = [
        {
            item.strip()
            for item in str(value).split(";")
            if item.strip()
        }
        for value in df[source_column]
    ]

    # Define allowed responses
    allowed = set(option_mapping.keys())

    if allowed_extra:
        allowed.update(allowed_extra)

    # Validate all responses
    unknown_options = set()

    for items in parsed:
        unknown_options.update(items - allowed)

    if unknown_options:
        raise ValueError(
            f"Unknown responses in {source_column}: "
            f"{unknown_options}"
        )

    # Create binary analytical columns
    for option, new_column in option_mapping.items():

        df[new_column] = [
            int(option in items)
            for items in parsed
        ]

        print(f"Created: {new_column}")

encode_multiple_responses(
    "ai_purposes",
    ai_purpose_mapping,
    allowed_extra={"I do not use AI"}
)

encode_multiple_responses(
    "academic_challenges",
    challenge_mapping
)

ai_columns = list(ai_purpose_mapping.values())

challenge_columns = list(
    challenge_mapping.values()
)

df["ai_purpose_count"] = (
    df[ai_columns].sum(axis=1)
)

df["academic_challenge_count"] = (
    df[challenge_columns].sum(axis=1)
)

assert df.loc[
    non_ai_users, "ai_purpose_count"
].eq(0).all()

assert df.loc[
    ai_users, "ai_purpose_count"
].between(1, 3).all()

# ==========================================
# 8. ANALYTICAL INDICATORS
# ==========================================

print("\n8. CREATING ANALYTICAL INDICATORS")

# GPA category of 3.00 or above

df["high_gpa"] = (
        df["gpa_category"] >= 3
).astype(int)

# GPA below 2.50

df["low_gpa"] = (
        df["gpa_category"] <= 1
).astype(int)

# Attendance of 85% or above

df["high_attendance"] = (
        df["attendance_code"] >= 3
).astype(int)

# Paid employment

df["employed"] = (
        df["employment_hours_code"] > 0
).astype(int)

# Frequent AI usage

df["frequent_ai_usage"] = (
        df["ai_frequency_code"] >= 3
).astype(int)

# Frequent academic stress

df["high_stress"] = (
        df["academic_stress_code"] >= 3
).astype(int)

# High perceived workload

df["high_workload"] = (
        df["workload_difficulty"] >= 4
).astype(int)

# High university satisfaction

df["high_university_satisfaction"] = (
        df["university_satisfaction"] >= 4
).astype(int)

# Sleep duration category of 7-8 hours

df["sleep_7_to_8_hours"] = (
        df["sleep_hours"] == "7–8"
).astype(int)

print("Analytical indicators created.")

# ==========================================
# 9. FINAL DATA VALIDATION
# ==========================================

print("\n9. FINAL DATA VALIDATION")

expected_missing = int(non_ai_users.sum())

quality_checks = {
    "Unique record IDs":
        df["synthetic_id"].is_unique,

    "All records retained":
        len(df) == original_rows,

    "No duplicate rows":
        df.duplicated().sum() == 0,

    "Synthetic source preserved":
        df["data_source"].eq("synthetic").all(),

    "Valid GPA categories":
        df["gpa_category"].between(0, 4).all(),

    "Valid attendance categories":
        df["attendance_code"].between(0, 4).all(),

    "Valid challenge counts":
        df["academic_challenge_count"]
        .between(1, 3).all(),

    "Only structural missing values":
        df.isna().sum().sum() == expected_missing
}

for name, result in quality_checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if result else 'FAILED'}"
    )

if not all(quality_checks.values()):

    raise ValueError(
        "One or more quality checks failed."
    )

# ==========================================
# 10. SAVE CLEAN DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 11. CREATE CLEANING REPORT
# ==========================================

cleaning_summary = pd.DataFrame([
    {
        "metric": "Data source",
        "value": "Synthetic"
    },
    {
        "metric": "Original records",
        "value": original_rows
    },
    {
        "metric": "Clean records",
        "value": len(df)
    },
    {
        "metric": "Original columns",
        "value": original_columns
    },
    {
        "metric": "Final columns",
        "value": len(df.columns)
    },
    {
        "metric": "Duplicate rows removed",
        "value": duplicate_rows
    },
    {
        "metric": "Missing values before",
        "value": missing_before
    },
    {
        "metric": "Optional responses handled",
        "value": missing_improvements
    },
    {
        "metric": "Structural missing values",
        "value": expected_missing
    },
    {
        "metric": "Quality checks passed",
        "value": sum(quality_checks.values())
    }
])

cleaning_summary.to_csv(
    REPORT_DIR / "data_cleaning_summary.csv",
    index=False
)

pd.DataFrame([
    {
        "check": name,
        "passed": result
    }
    for name, result in quality_checks.items()
]).to_csv(
    REPORT_DIR / "clean_data_validation.csv",
    index=False
)

# ==========================================
# 12. FINAL RESULTS
# ==========================================

print("\n" + "=" * 65)
print("DATA CLEANING SUMMARY")
print("=" * 65)

print(f"\nOriginal shape: ({original_rows}, {original_columns})")
print(f"Final shape: {df.shape}")

print(
    f"New analytical columns: "
    f"{len(df.columns) - original_columns}"
)

print(f"Records retained: {len(df)}")

print(
    f"Missing values remaining: "
    f"{df.isna().sum().sum()}"
)

print(
    f"Quality checks: "
    f"{sum(quality_checks.values())}"
    f"/{len(quality_checks)}"
)

print("\nKEY ANALYTICAL INDICATORS")

indicators = [
    "high_gpa",
    "low_gpa",
    "high_attendance",
    "employed",
    "frequent_ai_usage",
    "high_stress",
    "high_workload",
    "high_university_satisfaction",
    "sleep_7_to_8_hours"
]

for column in indicators:

    count = int(df[column].sum())
    percentage = df[column].mean() * 100

    print(
        f"{column}: "
        f"{count} ({percentage:.2f}%)"
    )

print(f"\nClean dataset saved to:\n{OUTPUT_PATH}")

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED SUCCESSFULLY")
print("=" * 65)
