
from pathlib import Path
import json

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
        ROOT / "data" / "processed"
        / "clean_student_data.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

REPORT_DIR = ROOT / "reports" / "machine_learning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "academic_risk"

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("FEATURE ENGINEERING")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

# ==========================================
# 1. LOAD CLEAN DATASET
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

assert df["synthetic_id"].is_unique
assert df["data_source"].eq("synthetic").all()

print("\n1. LOADING CLEAN DATASET")

print(f"Records: {len(df)}")
print(f"Original columns: {len(df.columns)}")

# ==========================================
# 2. DEFINE TARGET VARIABLE
# ==========================================

print("\n2. DEFINING TARGET VARIABLE")

# Academic risk is defined as GPA below 2.50.
# This is a demonstration threshold,
# not an official SDU academic policy.

df[TARGET] = (
        df["gpa_category"] <= 1
).astype(int)

assert df[TARGET].equals(
    df["low_gpa"].astype(int)
)

print("Target: academic_risk")
print("Class 0: GPA 2.50 or above")
print("Class 1: GPA below 2.50")

target_distribution = (
    df[TARGET]
    .value_counts()
    .sort_index()
)

for label, count in target_distribution.items():

    percentage = count / len(df) * 100

    print(
        f"Class {label}: "
        f"{count} ({percentage:.2f}%)"
    )

# ==========================================
# 3. SELECT BASE FEATURES
# ==========================================

print("\n3. SELECTING BASE FEATURES")

base_features = [
    "study_year_code",
    "study_hours_code",
    "attendance_code",
    "deadline_completion_code",
    "time_management",
    "workload_difficulty",
    "sleep_hours_code",
    "employment_hours_code",
    "academic_stress_code",
    "study_environment",
    "ai_frequency_code",
    "online_resources_code",
    "library_usage_code",
    "academic_support"
]

print(f"Base features: {len(base_features)}")

for feature in base_features:

    print(f"Selected: {feature}")

# ==========================================
# 4. CREATE ENGINEERED FEATURES
# ==========================================

print("\n4. CREATING ENGINEERED FEATURES")

# Composite scores use predefined rules.
# They are not validated psychological
# or educational assessment instruments.

# ------------------------------------------
# Study engagement score: 0-100
# ------------------------------------------

df["study_engagement_score"] = (

        (
                df["study_hours_code"] / 4
                + df["attendance_code"] / 4
                + df["deadline_completion_code"] / 4
                + (df["time_management"] - 1) / 4
        ) / 4 * 100

).round(2)

# ------------------------------------------
# Academic pressure score: 0-100
# ------------------------------------------

df["academic_pressure_score"] = (

        (
                (df["workload_difficulty"] - 1) / 4
                + df["academic_stress_code"] / 4
                + df["employment_hours_code"] / 4
        ) / 3 * 100

).round(2)

# ------------------------------------------
# Resource engagement score: 0-100
# ------------------------------------------

df["resource_engagement_score"] = (

        (
                df["online_resources_code"] / 4
                + df["library_usage_code"] / 4
                + df["ai_frequency_code"] / 4
        ) / 3 * 100

).round(2)

# ------------------------------------------
# Academic support environment: 0-100
# ------------------------------------------

df["support_environment_score"] = (

        (
                (df["academic_support"] - 1) / 4
                + (df["study_environment"] - 1) / 4
        ) / 2 * 100

).round(2)

engineered_features = [
    "study_engagement_score",
    "academic_pressure_score",
    "resource_engagement_score",
    "support_environment_score"
]

for feature in engineered_features:

    print(f"Created: {feature}")

    assert df[feature].between(
        0, 100
    ).all()

# ==========================================
# 5. PREPARE FEATURE SET
# ==========================================

print("\n5. PREPARING FEATURE SET")

all_features = (
        base_features
        + engineered_features
)

# Faculty scenario is retained for reporting
# but excluded from predictive features.

metadata_columns = [
    "synthetic_id",
    "data_source",
    "faculty"
]

# ==========================================
# 6. PREVENT TARGET LEAKAGE
# ==========================================

print("\n6. CHECKING TARGET LEAKAGE")

excluded_features = [
    "gpa_range",
    "gpa_category",
    "high_gpa",
    "low_gpa",
    "academic_satisfaction",
    "university_satisfaction",
    "high_university_satisfaction",
    "academic_risk",
    "synthetic_id",
    "data_source",
    "faculty",
    "improvements",
    "improvements_provided",
    "ai_helpfulness_score"
]

leaked_features = set(
    all_features
).intersection(
    excluded_features
)

if leaked_features:

    raise ValueError(
        f"Target leakage detected: "
        f"{leaked_features}"
    )

print("GPA-derived variables excluded.")
print("Academic satisfaction excluded.")
print("Record identifiers excluded.")
print("Target leakage name check: PASSED")

# ==========================================
# 7. VALIDATE FEATURES
# ==========================================

print("\n7. VALIDATING FEATURES")

X = df[all_features].copy()
y = df[TARGET].copy()

quality_checks = {
    "No missing features":
        X.notna().all().all(),

    "All features numeric":
        all(
            pd.api.types.is_numeric_dtype(
                X[column]
            )
            for column in X.columns
        ),

    "All features finite":
        np.isfinite(
            X.to_numpy(dtype=float)
        ).all(),

    "Unique feature names":
        X.columns.is_unique,

    "Valid binary target":
        set(y.unique()) == {0, 1},

    "Matching row counts":
        len(X) == len(y),

    "No excluded variables":
        not leaked_features,

    "Synthetic source preserved":
        df["data_source"].eq(
            "synthetic"
        ).all()
}

for name, result in quality_checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if result else 'FAILED'}"
    )

if not all(quality_checks.values()):

    raise ValueError(
        "Feature validation failed."
    )

# ==========================================
# 8. TRAIN-TEST SPLIT
# ==========================================

print("\n8. STRATIFIED TRAIN-TEST SPLIT")

# Split before fitting transformations.
# Scaling and resampling, if used,
# must be fitted only on training data.

train_df, test_df = train_test_split(
    df[
        metadata_columns
        + all_features
        + [TARGET]
        ],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

train_df = train_df.reset_index(
    drop=True
)

test_df = test_df.reset_index(
    drop=True
)

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

# Verify that records do not overlap.

train_ids = set(
    train_df["synthetic_id"]
)

test_ids = set(
    test_df["synthetic_id"]
)

assert train_ids.isdisjoint(test_ids)

assert len(train_df) + len(test_df) == len(df)

print("Train-test overlap: 0")

# ==========================================
# 9. CLASS DISTRIBUTION
# ==========================================

print("\n9. CLASS DISTRIBUTION")

distribution_rows = []

datasets = {
    "Full dataset": df,
    "Training dataset": train_df,
    "Testing dataset": test_df
}

for dataset_name, dataset in datasets.items():

    print(f"\n{dataset_name}")

    counts = dataset[TARGET].value_counts(
        normalize=False
    ).sort_index()

    for label, count in counts.items():

        percentage = count / len(dataset) * 100

        distribution_rows.append({
            "dataset": dataset_name,
            "class": int(label),
            "records": int(count),
            "percentage": round(
                percentage, 2
            ),
            "data_source": "synthetic"
        })

        print(
            f"Class {label}: "
            f"{count} ({percentage:.2f}%)"
        )

distribution_df = pd.DataFrame(
    distribution_rows
)

distribution_df.to_csv(
    REPORT_DIR / "class_distribution.csv",
    index=False
)

# ==========================================
# 10. SAVE MACHINE LEARNING DATASETS
# ==========================================

print("\n10. SAVING MACHINE LEARNING DATASETS")

ml_df = df[
    metadata_columns
    + all_features
    + [TARGET]
    ].copy()

ml_df.to_csv(
    OUTPUT_DIR / "ml_student_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

train_df.to_csv(
    OUTPUT_DIR / "train_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    OUTPUT_DIR / "test_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Created: ml_student_dataset.csv")
print("Created: train_dataset.csv")
print("Created: test_dataset.csv")

# ==========================================
# 11. FEATURE DICTIONARY
# ==========================================

print("\n11. CREATING FEATURE DICTIONARY")

feature_descriptions = {

    "study_year_code":
        "Study year encoded from 1 to 4",

    "study_hours_code":
        "Weekly independent study category",

    "attendance_code":
        "Attendance percentage category",

    "deadline_completion_code":
        "Assignment deadline completion frequency",

    "time_management":
        "Time management rating from 1 to 5",

    "workload_difficulty":
        "Perceived academic workload rating",

    "sleep_hours_code":
        "Ordered sleep duration category",

    "employment_hours_code":
        "Weekly paid employment category",

    "academic_stress_code":
        "Academic stress frequency",

    "study_environment":
        "Study environment rating",

    "ai_frequency_code":
        "Frequency of AI tool usage",

    "online_resources_code":
        "Frequency of online resource usage",

    "library_usage_code":
        "Frequency of library resource usage",

    "academic_support":
        "Academic support rating",

    "study_engagement_score":
        "Composite study engagement score",

    "academic_pressure_score":
        "Composite academic pressure score",

    "resource_engagement_score":
        "Composite educational resource score",

    "support_environment_score":
        "Composite support environment score"
}

dictionary_rows = []

for feature in all_features:

    dictionary_rows.append({

        "feature": feature,

        "description":
            feature_descriptions[feature],

        "feature_type": (
            "Engineered"
            if feature in engineered_features
            else "Base"
        ),

        "minimum": float(
            X[feature].min()
        ),

        "maximum": float(
            X[feature].max()
        ),

        "missing_values": int(
            X[feature].isna().sum()
        )
    })

feature_dictionary = pd.DataFrame(
    dictionary_rows
)

feature_dictionary.to_csv(
    REPORT_DIR / "feature_dictionary.csv",
    index=False
)

# ==========================================
# 12. SAVE CONFIGURATION
# ==========================================

config = {
    "project":
        "SDU Academic Decision Support System",

    "data_source": "synthetic",

    "target": TARGET,

    "target_definition":
        "GPA below 2.50",

    "class_labels": {
        "0": "GPA 2.50 or above",
        "1": "Academic risk scenario"
    },

    "base_features": base_features,

    "engineered_features":
        engineered_features,

    "all_features": all_features,

    "excluded_features":
        excluded_features,

    "random_state": RANDOM_STATE,

    "test_size": TEST_SIZE,

    "training_records": len(train_df),

    "testing_records": len(test_df),

    "limitations": [
        "Synthetic demonstration dataset",
        "No real student predictions",
        "Composite scores are not validated",
        "Target threshold is a scenario assumption",
        "No temporal validation is possible"
    ]
}

with (
        REPORT_DIR / "feature_config.json"
).open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

# ==========================================
# 13. SAVE VALIDATION REPORT
# ==========================================

validation_df = pd.DataFrame([

    {
        "check": name,
        "passed": bool(result)
    }

    for name, result
    in quality_checks.items()

])

validation_df.to_csv(
    REPORT_DIR / "feature_validation.csv",
    index=False
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 65)

print(f"Total records: {len(df)}")

print(
    f"Base features: "
    f"{len(base_features)}"
)

print(
    f"Engineered features: "
    f"{len(engineered_features)}"
)

print(
    f"Total predictive features: "
    f"{len(all_features)}"
)

print(f"Target variable: {TARGET}")

print(
    f"Training records: "
    f"{len(train_df)}"
)

print(
    f"Testing records: "
    f"{len(test_df)}"
)

print(
    f"Missing feature values: "
    f"{X.isna().sum().sum()}"
)

print(
    f"Quality checks: "
    f"{sum(quality_checks.values())}"
    f"/{len(quality_checks)}"
)

print("Random state: 42")
print("Data source: Synthetic")

print(f"\nDatasets saved to:\n{OUTPUT_DIR}")
print(f"\nReports saved to:\n{REPORT_DIR}")

print("\n" + "=" * 65)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 65)
