
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "machine_learning"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

start_time = time.perf_counter()

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("MACHINE LEARNING MODEL TRAINING")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

# ==========================================
# 1. LOAD TRAINING DATA
# ==========================================

print("\n1. LOADING TRAINING DATA")

train_df = pd.read_csv(
    DATA_DIR / "train_dataset.csv",
    encoding="utf-8-sig"
)

with (
        REPORT_DIR / "feature_config.json"
).open("r", encoding="utf-8") as file:

    config = json.load(file)

TARGET = config["target"]

base_features = config["base_features"]
all_features = config["all_features"]

assert train_df["data_source"].eq("synthetic").all()
assert train_df["synthetic_id"].is_unique

assert not set(all_features).intersection(
    config["excluded_features"]
)

y_train = train_df[TARGET].astype(int)

assert set(y_train.unique()) == {0, 1}

print(f"Training records: {len(train_df)}")
print(f"Base features: {len(base_features)}")
print(f"Extended features: {len(all_features)}")

print("\nTarget distribution:")

print(y_train.value_counts().sort_index())

# ==========================================
# 2. FEATURE SETS
# ==========================================

feature_sets = {
    "base": base_features,
    "extended": all_features
}

# ==========================================
# 3. CROSS-VALIDATION
# ==========================================

print("\n2. CONFIGURING CROSS-VALIDATION")

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

print(f"CV folds: {N_SPLITS}")
print("Primary metric: Average Precision")
print("Random state: 42")

# ==========================================
# 4. DEFINE MODELS
# ==========================================

print("\n3. DEFINING MACHINE LEARNING MODELS")

models = {

    "dummy_classifier": {

        "estimator": DummyClassifier(
            strategy="prior"
        ),

        "params": {}
    },

    "logistic_regression": {

        "estimator": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "params": {

            "model__C": [
                0.01, 0.1, 1.0, 10.0
            ],

            "model__class_weight": [
                None,
                "balanced"
            ]
        }
    },

    "random_forest": {

        "estimator": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "params": {

            "n_estimators": [
                100, 200
            ],

            "max_depth": [
                3, 5, None
            ],

            "min_samples_leaf": [
                2, 5
            ],

            "class_weight": [
                None,
                "balanced"
            ]
        }
    },

    "gradient_boosting": {

        "estimator": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

        "params": {

            "n_estimators": [
                50, 100, 150
            ],

            "learning_rate": [
                0.03, 0.1
            ],

            "max_depth": [
                1, 2, 3
            ],

            "min_samples_leaf": [
                5, 10
            ]
        }
    },

    "support_vector_machine": {

        "estimator": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                SVC(
                    probability=True,
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "params": {

            "model__C": [
                0.1, 1.0, 10.0
            ],

            "model__kernel": [
                "linear",
                "rbf"
            ],

            "model__class_weight": [
                None,
                "balanced"
            ]
        }
    }
}

print(f"Models configured: {len(models)}")

# ==========================================
# 5. TRAIN MODELS AND SEARCH PARAMETERS
# ==========================================

print("\n4. TRAINING AND HYPERPARAMETER SEARCH")

comparison_rows = []
search_reports = []
trained_models = {}

for feature_set_name, features in feature_sets.items():

    X_train = train_df[features].astype(float)

    assert X_train.notna().all().all()

    assert np.isfinite(
        X_train.to_numpy()
    ).all()

    print("\n" + "=" * 65)

    print(
        f"FEATURE SET: {feature_set_name.upper()}"
    )

    print(f"Number of features: {len(features)}")

    for model_name, specification in models.items():

        # Dummy baseline does not need
        # two identical feature experiments.

        if (
                model_name == "dummy_classifier"
                and feature_set_name == "extended"
        ):
            continue

        experiment_id = (
            f"{model_name}_{feature_set_name}"
        )

        print("\n" + "-" * 65)
        print(f"Training: {experiment_id}")

        model_start = time.perf_counter()

        search = GridSearchCV(

            estimator=specification["estimator"],

            param_grid=specification["params"],

            scoring=scoring,

            refit="average_precision",

            cv=cv,

            n_jobs=-1,

            return_train_score=True,

            error_score="raise"
        )

        search.fit(
            X_train,
            y_train
        )

        training_time = (
                time.perf_counter() - model_start
        )

        best_index = search.best_index_

        results = search.cv_results_

        row = {
            "experiment_id": experiment_id,
            "model": model_name,
            "feature_set": feature_set_name,
            "number_of_features": len(features),
            "parameter_combinations": len(
                results["params"]
            ),
            "training_time_seconds": round(
                training_time, 4
            ),
            "best_parameters": json.dumps(
                search.best_params_
            ),
            "data_source": "synthetic"
        }

        for metric_name in scoring:

            row[f"cv_{metric_name}"] = float(
                results[
                    f"mean_test_{metric_name}"
                ][best_index]
            )

            row[f"cv_{metric_name}_std"] = float(
                results[
                    f"std_test_{metric_name}"
                ][best_index]
            )

        row["train_average_precision"] = float(
            results[
                "mean_train_average_precision"
            ][best_index]
        )

        row["average_precision_gap"] = (

                row["train_average_precision"]

                - row["cv_average_precision"]
        )

        comparison_rows.append(row)

        # Save full hyperparameter search results

        search_df = pd.DataFrame(
            results
        )

        search_df.insert(
            0,
            "experiment_id",
            experiment_id
        )

        search_df.insert(
            1,
            "data_source",
            "synthetic"
        )

        search_reports.append(
            search_df
        )

        # Keep trained model and feature names

        trained_models[experiment_id] = {
            "model": search.best_estimator_,
            "features": features,
            "parameters": search.best_params_
        }

        # Save model artifact

        model_path = (
                MODEL_DIR / f"{experiment_id}.joblib"
        )

        joblib.dump(
            trained_models[experiment_id],
            model_path
        )

        print(
            f"Best parameters: "
            f"{search.best_params_}"
        )

        print(
            f"CV Accuracy: "
            f"{row['cv_accuracy']:.4f}"
        )

        print(
            f"CV Balanced Accuracy: "
            f"{row['cv_balanced_accuracy']:.4f}"
        )

        print(
            f"CV Precision: "
            f"{row['cv_precision']:.4f}"
        )

        print(
            f"CV Recall: "
            f"{row['cv_recall']:.4f}"
        )

        print(
            f"CV F1-score: "
            f"{row['cv_f1']:.4f}"
        )

        print(
            f"CV ROC-AUC: "
            f"{row['cv_roc_auc']:.4f}"
        )

        print(
            f"CV Average Precision: "
            f"{row['cv_average_precision']:.4f}"
        )

        print(
            f"Train-CV AP gap: "
            f"{row['average_precision_gap']:.4f}"
        )

        print(
            f"Training time: "
            f"{training_time:.2f} seconds"
        )

        print(f"Saved: {model_path.name}")

# ==========================================
# 6. MODEL COMPARISON
# ==========================================

print("\n5. MODEL COMPARISON")

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df = comparison_df.sort_values(

    [
        "cv_average_precision",
        "cv_roc_auc"
    ],

    ascending=False

).reset_index(drop=True)

comparison_df.insert(
    0,
    "rank",
    range(1, len(comparison_df) + 1)
)

comparison_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

display_columns = [
    "rank",
    "model",
    "feature_set",
    "cv_accuracy",
    "cv_recall",
    "cv_f1",
    "cv_roc_auc",
    "cv_average_precision"
]

print(
    comparison_df[display_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 7. SAVE HYPERPARAMETER SEARCH
# ==========================================

all_search_results = pd.concat(
    search_reports,
    ignore_index=True
)

all_search_results.to_csv(
    REPORT_DIR / "hyperparameter_search_results.csv",
    index=False
)

print(
    "\nTotal parameter combinations: "
    f"{len(all_search_results)}"
)

# ==========================================
# 8. FEATURE SET COMPARISON
# ==========================================

print("\n6. BASE VS EXTENDED FEATURES")

feature_comparison = (

    comparison_df[
        comparison_df["model"]
        != "dummy_classifier"
        ]

    .pivot(
        index="model",
        columns="feature_set",
        values="cv_average_precision"
    )

    .reset_index()
)

feature_comparison["extended_improvement"] = (

        feature_comparison["extended"]

        - feature_comparison["base"]
)

feature_comparison["preferred_feature_set"] = (
    np.where(
        feature_comparison["extended_improvement"] > 0,
        "extended",
        "base"
    )
)

feature_comparison["data_source"] = "synthetic"

feature_comparison.to_csv(
    REPORT_DIR / "feature_set_comparison.csv",
    index=False
)

print(
    feature_comparison
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 9. SELECT BEST CANDIDATE MODEL
# ==========================================

print("\n7. SELECTING BEST CANDIDATE")

candidates = comparison_df[
    comparison_df["model"] != "dummy_classifier"
    ]

best_row = candidates.iloc[0]

best_experiment = best_row["experiment_id"]

best_artifact = trained_models[
    best_experiment
]

best_model = best_artifact["model"]
best_features = best_artifact["features"]

baseline_ap = float(
    comparison_df.loc[
        comparison_df["model"] == "dummy_classifier",
        "cv_average_precision"
    ].iloc[0]
)

beats_baseline = bool(
    best_row["cv_average_precision"] > baseline_ap
)

print(f"Best candidate: {best_experiment}")

print(
    f"CV Average Precision: "
    f"{best_row['cv_average_precision']:.4f}"
)

print(
    f"Baseline Average Precision: "
    f"{baseline_ap:.4f}"
)

print(f"Beats baseline: {beats_baseline}")

print(f"Feature set: {best_row['feature_set']}")
print(f"Number of features: {len(best_features)}")

# ==========================================
# 10. OUT-OF-FOLD PROBABILITIES
# ==========================================

print("\n8. OUT-OF-FOLD PREDICTIONS")

X_best = train_df[
    best_features
].astype(float)

# Each prediction is produced by a model
# fitted without that particular record.
#
# Hyperparameters were selected using the
# training CV data, so these results can
# still contain model-selection optimism.

oof_probabilities = cross_val_predict(

    best_model,

    X_best,

    y_train,

    cv=cv,

    method="predict_proba",

    n_jobs=-1

)[:, 1]

oof_ap = average_precision_score(
    y_train,
    oof_probabilities
)

print(
    f"OOF Average Precision: {oof_ap:.4f}"
)

# ==========================================
# 11. CLASSIFICATION THRESHOLD
# ==========================================

print("\n9. CLASSIFICATION THRESHOLD OPTIMIZATION")

precision, recall, thresholds = (
    precision_recall_curve(
        y_train,
        oof_probabilities
    )
)

# F2-score gives greater weight to recall.

beta = 2

precision_values = precision[:-1]
recall_values = recall[:-1]

denominator = (

        beta ** 2 * precision_values

        + recall_values
)

f2_scores = np.divide(

    (1 + beta ** 2)
    * precision_values
    * recall_values,

    denominator,

    out=np.zeros_like(denominator),

    where=denominator > 0
)

best_threshold_index = int(
    np.argmax(f2_scores)
)

optimal_threshold = float(
    thresholds[best_threshold_index]
)

threshold_df = pd.DataFrame({

    "threshold": thresholds,

    "precision": precision_values,

    "recall": recall_values,

    "f2_score": f2_scores,

    "data_source": "synthetic"
})

threshold_df.to_csv(
    REPORT_DIR / "threshold_optimization.csv",
    index=False
)

print("Default threshold: 0.5000")

print(
    f"Selected threshold: "
    f"{optimal_threshold:.4f}"
)

print(
    f"OOF Precision: "
    f"{precision_values[best_threshold_index]:.4f}"
)

print(
    f"OOF Recall: "
    f"{recall_values[best_threshold_index]:.4f}"
)

print(
    f"OOF F2-score: "
    f"{f2_scores[best_threshold_index]:.4f}"
)

# ==========================================
# 12. SAVE OUT-OF-FOLD PREDICTIONS
# ==========================================

oof_df = pd.DataFrame({

    "synthetic_id": train_df["synthetic_id"],

    "actual_class": y_train,

    "risk_probability": oof_probabilities,

    "default_prediction": (
            oof_probabilities >= 0.5
    ).astype(int),

    "optimized_prediction": (
            oof_probabilities >= optimal_threshold
    ).astype(int),

    "data_source": "synthetic"
})

oof_df.to_csv(
    REPORT_DIR / "oof_predictions.csv",
    index=False
)

# ==========================================
# 13. SAVE FINAL MODEL ARTIFACT
# ==========================================

print("\n10. SAVING BEST MODEL")

final_artifact = {

    "model": best_model,

    "model_name": best_row["model"],

    "experiment_id": best_experiment,

    "feature_set": best_row["feature_set"],

    "features": best_features,

    "target": TARGET,

    "threshold": optimal_threshold,

    "data_source": "synthetic",

    "deployment_approved": False
}

joblib.dump(
    final_artifact,
    MODEL_DIR / "best_model.joblib"
)

# ==========================================
# 14. SAVE MODEL METADATA
# ==========================================

metadata = {

    "project":
        "SDU Academic Decision Support System",

    "data_source": "synthetic",

    "model": best_row["model"],

    "experiment_id": best_experiment,

    "feature_set": best_row["feature_set"],

    "features": best_features,

    "number_of_features": len(best_features),

    "target": TARGET,

    "target_definition": "GPA below 2.50",

    "training_records": len(train_df),

    "cross_validation_folds": N_SPLITS,

    "random_state": RANDOM_STATE,

    "selection_metric": "average_precision",

    "cv_average_precision": float(
        best_row["cv_average_precision"]
    ),

    "cv_roc_auc": float(
        best_row["cv_roc_auc"]
    ),

    "baseline_average_precision": baseline_ap,

    "beats_baseline": beats_baseline,

    "oof_average_precision": float(oof_ap),

    "default_threshold": 0.5,

    "optimized_threshold": optimal_threshold,

    "threshold_selection_metric": "F2-score",

    "best_parameters": best_artifact["parameters"],

    "test_evaluation_completed": False,

    "deployment_approved": False,

    "limitations": [

        "Synthetic demonstration data only",

        "Small sample size",

        "No external validation",

        "Full dataset previously explored",

        "CV model selection may be optimistic",

        "Threshold tuned on training OOF predictions",

        "No real student risk decisions"
    ]
}

with (
        MODEL_DIR / "model_metadata.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

# ==========================================
# 15. FINAL VALIDATION
# ==========================================

checks = {

    "Expected experiments":
        len(comparison_df) == 9,

    "All CV scores finite":
        np.isfinite(
            comparison_df[
                "cv_average_precision"
            ]
        ).all(),

    "Valid probabilities":
        np.all(
            (oof_probabilities >= 0)
            & (oof_probabilities <= 1)
        ),

    "Valid optimized threshold":
        0 <= optimal_threshold <= 1,

    "Final model saved":
        (MODEL_DIR / "best_model.joblib").exists(),

    "Metadata saved":
        (MODEL_DIR / "model_metadata.json").exists()
}

print("\n11. FINAL VALIDATION")

for name, passed in checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'}"
    )

if not all(checks.values()):
    raise ValueError("Model validation failed.")

# ==========================================
# 16. SAVE TRAINING SUMMARY
# ==========================================

total_time = time.perf_counter() - start_time

summary = pd.DataFrame([{

    "training_records": len(train_df),

    "models_compared": len(models),

    "experiments": len(comparison_df),

    "parameter_combinations": len(
        all_search_results
    ),

    "best_model": best_row["model"],

    "best_feature_set": best_row["feature_set"],

    "cv_average_precision": float(
        best_row["cv_average_precision"]
    ),

    "cv_roc_auc": float(
        best_row["cv_roc_auc"]
    ),

    "baseline_average_precision": baseline_ap,

    "beats_baseline": beats_baseline,

    "optimized_threshold": optimal_threshold,

    "training_time_seconds": round(total_time, 2),

    "quality_checks_passed": sum(checks.values()),

    "data_source": "synthetic"
}])

summary.to_csv(
    REPORT_DIR / "model_training_summary.csv",
    index=False
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("MACHINE LEARNING TRAINING SUMMARY")
print("=" * 65)

print(f"Training records: {len(train_df)}")
print(f"Models compared: {len(models)}")
print(f"Experiments: {len(comparison_df)}")

print(
    f"Parameter combinations: "
    f"{len(all_search_results)}"
)

print(f"Best model: {best_row['model']}")

print(
    f"Best feature set: "
    f"{best_row['feature_set']}"
)

print(
    f"CV Average Precision: "
    f"{best_row['cv_average_precision']:.4f}"
)

print(
    f"CV ROC-AUC: "
    f"{best_row['cv_roc_auc']:.4f}"
)

print(
    f"Baseline Average Precision: "
    f"{baseline_ap:.4f}"
)

print(f"Beats baseline: {beats_baseline}")

print(
    f"Optimized threshold: "
    f"{optimal_threshold:.4f}"
)

print(
    f"Quality checks: "
    f"{sum(checks.values())}/{len(checks)}"
)

print(
    f"Total training time: "
    f"{total_time:.2f} seconds"
)

print("Test dataset used for training: NO")

print(f"\nModels saved to:\n{MODEL_DIR}")
print(f"\nReports saved to:\n{REPORT_DIR}")

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)
