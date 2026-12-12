
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from sklearn.inspection import permutation_importance

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import LinearSegmentedColormap

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "machine_learning"
VIS_DIR = ROOT / "visualizations"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ==========================================
# COLOR PALETTE
# ==========================================

GOLDEN_BROWN = "#99621E"
RAW_SIENNA = "#D38B5D"
LEMON_YELLOW = "#F3FFB6"
RUSSIAN_GREEN = "#739E82"
HUNTER_GREEN = "#2C5530"

BACKGROUND = "#F8FAF0"

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "axes.labelcolor": HUNTER_GREEN,
    "axes.titlecolor": HUNTER_GREEN,
    "xtick.color": HUNTER_GREEN,
    "ytick.color": HUNTER_GREEN,
    "text.color": HUNTER_GREEN,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.18,
    "savefig.dpi": 200
})

generated_charts = []

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("MACHINE LEARNING MODEL EVALUATION")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

# ==========================================
# 1. LOAD MODEL AND TEST DATA
# ==========================================

print("\n1. LOADING MODEL AND TEST DATA")

artifact = joblib.load(
    MODEL_DIR / "best_model.joblib"
)

model = artifact["model"]

model_name = artifact["model_name"]
features = artifact["features"]
target = artifact["target"]

optimized_threshold = float(
    artifact["threshold"]
)

test_df = pd.read_csv(
    DATA_DIR / "test_dataset.csv",
    encoding="utf-8-sig"
)

train_df = pd.read_csv(
    DATA_DIR / "train_dataset.csv",
    encoding="utf-8-sig"
)

assert artifact["data_source"] == "synthetic"

assert test_df["data_source"].eq(
    "synthetic"
).all()

assert test_df["synthetic_id"].is_unique

assert set(
    train_df["synthetic_id"]
).isdisjoint(
    test_df["synthetic_id"]
)

X_test = test_df[features].astype(float)

y_test = test_df[target].astype(int)

assert X_test.notna().all().all()
assert set(y_test.unique()) == {0, 1}

print(f"Selected model: {model_name}")
print(f"Feature set: {artifact['feature_set']}")
print(f"Predictive features: {len(features)}")
print(f"Testing records: {len(test_df)}")
print(f"Optimized threshold: {optimized_threshold:.4f}")

print("\nTest class distribution:")

print(y_test.value_counts().sort_index())

# ==========================================
# 2. GENERATE TEST PREDICTIONS
# ==========================================

print("\n2. GENERATING TEST PREDICTIONS")

probabilities = model.predict_proba(
    X_test
)[:, 1]

assert np.isfinite(probabilities).all()

assert (
        (probabilities >= 0)
        & (probabilities <= 1)
).all()

default_predictions = (
        probabilities >= 0.5
).astype(int)

optimized_predictions = (
        probabilities >= optimized_threshold
).astype(int)

print("Default threshold predictions created.")
print("Optimized threshold predictions created.")

# ==========================================
# 3. EVALUATION FUNCTION
# ==========================================

def evaluate_predictions(
        name,
        predictions,
        threshold):

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "configuration": name,

        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "specificity": (
            tn / (tn + fp)
            if tn + fp > 0 else 0
        ),

        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "f2_score": fbeta_score(
            y_test,
            predictions,
            beta=2,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        ),

        "average_precision": average_precision_score(
            y_test,
            probabilities
        ),

        "brier_score": brier_score_loss(
            y_test,
            probabilities
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "data_source": "synthetic"
    }


# ==========================================
# 4. EVALUATE BOTH THRESHOLDS
# ==========================================

print("\n3. EVALUATING CLASSIFICATION THRESHOLDS")

default_metrics = evaluate_predictions(
    "Default threshold",
    default_predictions,
    0.5
)

optimized_metrics = evaluate_predictions(
    "Optimized threshold",
    optimized_predictions,
    optimized_threshold
)

metrics_df = pd.DataFrame([
    default_metrics,
    optimized_metrics
])

metrics_df.to_csv(
    REPORT_DIR / "test_evaluation_metrics.csv",
    index=False
)

display_columns = [
    "configuration",
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "f2_score",
    "roc_auc",
    "average_precision"
]

print(
    metrics_df[display_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 5. CLASSIFICATION REPORTS
# ==========================================

print("\n4. CLASSIFICATION REPORT")

class_names = [
    "GPA 2.50 or above",
    "Academic risk scenario"
]

report_text = classification_report(
    y_test,
    optimized_predictions,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
)

print(report_text)

for name, predictions in [
    ("default", default_predictions),
    ("optimized", optimized_predictions)
]:

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR
        / f"classification_report_{name}.csv"
    )

# ==========================================
# 6. SAVE TEST PREDICTIONS
# ==========================================

print("\n5. SAVING TEST PREDICTIONS")

predictions_df = pd.DataFrame({

    "synthetic_id": test_df["synthetic_id"],

    "faculty": test_df["faculty"],

    "actual_class": y_test,

    "risk_probability": probabilities,

    "default_prediction": default_predictions,

    "optimized_prediction": optimized_predictions,

    "data_source": "synthetic"
})

predictions_df["prediction_correct"] = (
        predictions_df["actual_class"]
        == predictions_df["optimized_prediction"]
).astype(int)

predictions_df["prediction_result"] = np.select(

    [
        (y_test == 1) & (optimized_predictions == 1),

        (y_test == 0) & (optimized_predictions == 0),

        (y_test == 0) & (optimized_predictions == 1),

        (y_test == 1) & (optimized_predictions == 0)
    ],

    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative"
    ],

    default="Unknown"
)

predictions_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

print("Test predictions saved.")

# ==========================================
# 7. FEATURE IMPORTANCE
# ==========================================

print("\n6. PERMUTATION FEATURE IMPORTANCE")

# Use training data for exploratory importance.
# Do not use importance results to retune the
# model after viewing test performance.

X_train = train_df[features].astype(float)

y_train = train_df[target].astype(int)

importance = permutation_importance(

    model,

    X_train,

    y_train,

    scoring="average_precision",

    n_repeats=30,

    random_state=RANDOM_STATE,

    n_jobs=-1
)

importance_df = pd.DataFrame({

    "feature": features,

    "importance_mean": importance.importances_mean,

    "importance_std": importance.importances_std,

    "evaluation_dataset": "training",

    "data_source": "synthetic"
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

print(
    importance_df.head(10)
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 8. BOOTSTRAP CONFIDENCE INTERVALS
# ==========================================

print("\n7. BOOTSTRAP CONFIDENCE INTERVALS")

rng = np.random.default_rng(
    RANDOM_STATE
)

bootstrap_results = []

y_array = y_test.to_numpy()

for iteration in range(2000):

    indices = rng.integers(
        0,
        len(y_array),
        size=len(y_array)
    )

    sampled_y = y_array[indices]

    sampled_probabilities = probabilities[indices]

    if len(np.unique(sampled_y)) < 2:
        continue

    sampled_predictions = (
            sampled_probabilities
            >= optimized_threshold
    ).astype(int)

    bootstrap_results.append({

        "roc_auc": roc_auc_score(
            sampled_y,
            sampled_probabilities
        ),

        "average_precision": average_precision_score(
            sampled_y,
            sampled_probabilities
        ),

        "recall": recall_score(
            sampled_y,
            sampled_predictions,
            zero_division=0
        ),

        "f2_score": fbeta_score(
            sampled_y,
            sampled_predictions,
            beta=2,
            zero_division=0
        )
    })

bootstrap_df = pd.DataFrame(
    bootstrap_results
)

interval_rows = []

for metric in bootstrap_df.columns:

    interval_rows.append({

        "metric": metric,

        "estimate": optimized_metrics[metric],

        "ci_lower_95": bootstrap_df[metric].quantile(
            0.025
        ),

        "ci_upper_95": bootstrap_df[metric].quantile(
            0.975
        ),

        "bootstrap_samples": len(bootstrap_df),

        "data_source": "synthetic"
    })

interval_df = pd.DataFrame(
    interval_rows
)

interval_df.to_csv(
    REPORT_DIR / "bootstrap_confidence_intervals.csv",
    index=False
)

print(
    interval_df.round(4)
    .to_string(index=False)
)

# ==========================================
# VISUALIZATION HELPER
# ==========================================

def save_chart(fig, filename):

    fig.text(

        0.02,
        0.02,

        "SDU Academic Decision Support System | "
        "Synthetic demonstration data",

        fontsize=8,

        color=HUNTER_GREEN
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 1]
    )

    fig.savefig(

        VIS_DIR / filename,

        bbox_inches="tight",

        facecolor=BACKGROUND
    )

    plt.close(fig)

    generated_charts.append(filename)

    print(f"Created: {filename}")


print("\n8. CREATING MODEL VISUALIZATIONS")

# ==========================================
# 26. CV MODEL COMPARISON
# ==========================================

comparison = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

comparison = comparison.sort_values(
    "cv_average_precision"
)

labels = (
        comparison["model"]
        .str.replace("_", " ")
        .str.title()
        + " ("
        + comparison["feature_set"]
        + ")"
)

fig, ax = plt.subplots(
    figsize=(13, 8)
)

bars = ax.barh(

    labels,

    comparison["cv_average_precision"],

    color=[
        HUNTER_GREEN
        if experiment == artifact["experiment_id"]
        else RUSSIAN_GREEN
        for experiment
        in comparison["experiment_id"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=5
)

ax.set_xlim(0, 1.1)

ax.set_title(
    "Cross-Validation Model Comparison",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Cross-validation Average Precision"
)

save_chart(
    fig,
    "26_cv_model_comparison.png"
)

# ==========================================
# 27. CONFUSION MATRIX - DEFAULT
# ==========================================

cmap = LinearSegmentedColormap.from_list(

    "sdu_confusion",

    [
        BACKGROUND,
        RUSSIAN_GREEN,
        HUNTER_GREEN
    ]
)

def plot_confusion(
        predictions,
        title,
        filename):

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    sns.heatmap(

        matrix,

        annot=True,

        fmt="d",

        cmap=cmap,

        vmin=0,

        vmax=len(y_test),

        square=True,

        cbar=False,

        linewidths=2,

        linecolor=BACKGROUND,

        annot_kws={
            "size": 22,
            "weight": "bold"
        },

        xticklabels=[
            "Class 0",
            "Class 1"
        ],

        yticklabels=[
            "Class 0",
            "Class 1"
        ],

        ax=ax
    )

    ax.set_title(
        title,
        loc="left",
        pad=20
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    save_chart(fig, filename)


plot_confusion(

    default_predictions,

    "Confusion Matrix: Default Threshold",

    "27_confusion_matrix_default.png"
)

# ==========================================
# 28. CONFUSION MATRIX - OPTIMIZED
# ==========================================

plot_confusion(

    optimized_predictions,

    "Confusion Matrix: Optimized Threshold",

    "28_confusion_matrix_optimized.png"
)

# ==========================================
# 29. ROC CURVE
# ==========================================

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

roc_auc = optimized_metrics["roc_auc"]

fig, ax = plt.subplots(
    figsize=(9, 7)
)

ax.plot(

    fpr,

    tpr,

    color=HUNTER_GREEN,

    linewidth=3,

    label=f"ROC-AUC = {roc_auc:.3f}"
)

ax.fill_between(

    fpr,

    0,

    tpr,

    color=RUSSIAN_GREEN,

    alpha=0.15
)

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color=GOLDEN_BROWN,

    label="Random baseline"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")

ax.set_title(
    "Receiver Operating Characteristic",
    loc="left",
    pad=20
)

ax.legend(frameon=False)

save_chart(
    fig,
    "29_roc_curve.png"
)

# ==========================================
# 30. PRECISION-RECALL CURVE
# ==========================================

precision, recall, _ = precision_recall_curve(
    y_test,
    probabilities
)

average_precision = (
    optimized_metrics["average_precision"]
)

fig, ax = plt.subplots(
    figsize=(9, 7)
)

ax.step(

    recall,

    precision,

    where="post",

    linewidth=2.8,

    color=HUNTER_GREEN,

    label=f"AP = {average_precision:.3f}"
)

ax.axhline(

    y_test.mean(),

    linestyle="--",

    color=GOLDEN_BROWN,

    label=f"Baseline = {y_test.mean():.3f}"
)

ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Precision-Recall Curve",
    loc="left",
    pad=20
)

ax.legend(frameon=False)

save_chart(
    fig,
    "30_precision_recall_curve.png"
)

# ==========================================
# 31. THRESHOLD OPTIMIZATION
# ==========================================

threshold_df = pd.read_csv(

    REPORT_DIR
    / "threshold_optimization.csv"
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

for column, color, label in [

    ("precision", GOLDEN_BROWN, "Precision"),

    ("recall", RUSSIAN_GREEN, "Recall"),

    ("f2_score", HUNTER_GREEN, "F2-score")

]:

    ax.plot(

        threshold_df["threshold"],

        threshold_df[column],

        linewidth=2.5,

        color=color,

        label=label
    )

ax.axvline(

    optimized_threshold,

    color=RAW_SIENNA,

    linestyle="--",

    linewidth=2,

    label=(
        f"Selected threshold: "
        f"{optimized_threshold:.3f}"
    )
)

ax.set_xlabel("Classification threshold")
ax.set_ylabel("Score")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

ax.set_title(
    "Training OOF Threshold Optimization",
    loc="left",
    pad=20
)

ax.legend(frameon=False)

save_chart(
    fig,
    "31_threshold_optimization.png"
)

# ==========================================
# 32. FEATURE IMPORTANCE
# ==========================================

plot_df = (
    importance_df.head(12)
    .sort_values("importance_mean")
)

fig, ax = plt.subplots(
    figsize=(12, 8)
)

labels = (
    plot_df["feature"]
    .str.replace("_code", "")
    .str.replace("_", " ")
    .str.title()
)

ax.barh(

    labels,

    plot_df["importance_mean"],

    xerr=plot_df["importance_std"],

    color=[
        HUNTER_GREEN
        if value >= 0
        else RAW_SIENNA
        for value
        in plot_df["importance_mean"]
    ],

    capsize=4
)

ax.axvline(
    0,
    color=GOLDEN_BROWN,
    linewidth=1
)

ax.set_title(
    "Training Permutation Feature Importance",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Mean decrease in Average Precision"
)

save_chart(
    fig,
    "32_feature_importance.png"
)

# ==========================================
# 33. DEFAULT VS OPTIMIZED THRESHOLD
# ==========================================

metric_names = [

    "accuracy",

    "balanced_accuracy",

    "precision",

    "recall",

    "f1_score",

    "f2_score"
]

labels = [

    "Accuracy",

    "Balanced\nAccuracy",

    "Precision",

    "Recall",

    "F1-score",

    "F2-score"
]

x = np.arange(len(metric_names))

width = 0.35

fig, ax = plt.subplots(
    figsize=(13, 7)
)

bars1 = ax.bar(

    x - width / 2,

    [
        default_metrics[name]
        for name in metric_names
    ],

    width,

    label="Default threshold",

    color=RUSSIAN_GREEN
)

bars2 = ax.bar(

    x + width / 2,

    [
        optimized_metrics[name]
        for name in metric_names
    ],

    width,

    label="Optimized threshold",

    color=HUNTER_GREEN
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=4,
    fontsize=9
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=4,
    fontsize=9
)

ax.set_xticks(x)
ax.set_xticklabels(labels)

ax.set_ylim(0, 1.15)

ax.set_title(
    "Default vs Optimized Threshold Performance",
    loc="left",
    pad=20
)

ax.set_ylabel("Evaluation score")

ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2
)

save_chart(
    fig,
    "33_threshold_comparison.png"
)

# ==========================================
# 34. PROBABILITY DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(
    figsize=(11, 7)
)

bins = np.linspace(0, 1, 16)

ax.hist(

    probabilities[y_array == 0],

    bins=bins,

    alpha=0.65,

    color=RUSSIAN_GREEN,

    label="Actual Class 0"
)

ax.hist(

    probabilities[y_array == 1],

    bins=bins,

    alpha=0.75,

    color=RAW_SIENNA,

    label="Actual Class 1"
)

ax.axvline(

    optimized_threshold,

    color=HUNTER_GREEN,

    linestyle="--",

    linewidth=2,

    label="Optimized threshold"
)

ax.set_title(
    "Predicted Risk Probability Distribution",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Predicted probability of Class 1"
)

ax.set_ylabel("Number of test records")

ax.legend(frameon=False)

save_chart(
    fig,
    "34_probability_distribution.png"
)

# ==========================================
# 35. BOOTSTRAP CONFIDENCE INTERVALS
# ==========================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)

positions = np.arange(
    len(interval_df)
)

for position, (_, row) in zip(
        positions,
        interval_df.iterrows()):

    ax.hlines(

        position,

        row["ci_lower_95"],

        row["ci_upper_95"],

        color=RUSSIAN_GREEN,

        linewidth=3
    )

    ax.scatter(

        row["estimate"],

        position,

        color=HUNTER_GREEN,

        s=75,

        zorder=3
    )

ax.set_yticks(positions)

ax.set_yticklabels(

    interval_df["metric"]
    .str.replace("_", " ")
    .str.title()
)

ax.set_xlim(0, 1.05)

ax.set_title(
    "Test Metrics with Bootstrap Confidence Intervals",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Estimate and approximate 95% interval"
)

save_chart(
    fig,
    "35_bootstrap_confidence_intervals.png"
)

# ==========================================
# 9. SAVE EVALUATION SUMMARY
# ==========================================

summary = {

    "model": model_name,

    "experiment_id": artifact["experiment_id"],

    "feature_set": artifact["feature_set"],

    "training_records": len(train_df),

    "testing_records": len(test_df),

    "positive_test_records": int(y_test.sum()),

    "optimized_threshold": optimized_threshold,

    "default_metrics": default_metrics,

    "optimized_metrics": optimized_metrics,

    "new_visualizations": len(generated_charts),

    "data_source": "synthetic",

    "deployment_approved": False,

    "limitations": [

        "Synthetic student scenarios",

        "Small test dataset",

        "Only 11 positive test records",

        "No external validation",

        "Full dataset previously explored",

        "Bootstrap intervals are conditional on the fitted model",

        "Not validated for real student decisions"
    ]
}

with (

        REPORT_DIR / "model_evaluation_summary.json"

).open(

    "w",
    encoding="utf-8"

) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

# ==========================================
# 10. UPDATE MODEL METADATA
# ==========================================

metadata_path = (
        MODEL_DIR / "model_metadata.json"
)

with metadata_path.open(
        "r",
        encoding="utf-8"
) as file:

    metadata = json.load(file)

metadata["test_evaluation_completed"] = True

metadata["test_metrics"] = optimized_metrics

metadata["deployment_approved"] = False

with metadata_path.open(
        "w",
        encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

# ==========================================
# 11. FINAL VALIDATION
# ==========================================

print("\n9. FINAL VALIDATION")

checks = {

    "Expected test records":
        len(test_df) == 60,

    "No train-test overlap":
        set(train_df["synthetic_id"]).isdisjoint(
            test_df["synthetic_id"]
        ),

    "All predictions generated":
        len(predictions_df) == len(test_df),

    "Valid prediction probabilities":
        np.isfinite(probabilities).all()
        and (
                (probabilities >= 0)
                & (probabilities <= 1)
        ).all(),

    "Confusion matrix total":
        sum(
            optimized_metrics[name]
            for name in [
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives"
            ]
        ) == len(test_df),

    "Expected visualizations":
        len(generated_charts) == 10,

    "All chart files exist":
        all(
            (VIS_DIR / filename).exists()
            for filename in generated_charts
        ),

    "Synthetic source preserved":
        predictions_df["data_source"].eq(
            "synthetic"
        ).all()
}

for name, passed in checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'}"
    )

if not all(checks.values()):
    raise ValueError("Evaluation validation failed.")

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("MODEL EVALUATION SUMMARY")
print("=" * 65)

print(f"Selected model: {model_name}")

print(f"Feature set: {artifact['feature_set']}")

print(f"Testing records: {len(test_df)}")

print(f"Positive records: {int(y_test.sum())}")

print(
    f"Optimized threshold: "
    f"{optimized_threshold:.4f}"
)

print("\nOPTIMIZED THRESHOLD METRICS")

for metric in [

    "accuracy",

    "balanced_accuracy",

    "precision",

    "recall",

    "specificity",

    "f1_score",

    "f2_score",

    "roc_auc",

    "average_precision",

    "brier_score"
]:

    print(
        f"{metric:25s}: "
        f"{optimized_metrics[metric]:.4f}"
    )

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        y_test,
        optimized_predictions,
        labels=[0, 1]
    )
)

print("\nTHRESHOLD COMPARISON")

print(
    f"Default recall: "
    f"{default_metrics['recall']:.4f}"
)

print(
    f"Optimized recall: "
    f"{optimized_metrics['recall']:.4f}"
)

print(
    f"Default F2-score: "
    f"{default_metrics['f2_score']:.4f}"
)

print(
    f"Optimized F2-score: "
    f"{optimized_metrics['f2_score']:.4f}"
)

print(
    f"\nNew visualizations: "
    f"{len(generated_charts)}"
)

print(
    f"Quality checks: "
    f"{sum(checks.values())}/{len(checks)}"
)

print("Data source: Synthetic")
print("Real-world deployment approved: NO")

print(f"\nReports saved to:\n{REPORT_DIR}")

print(f"\nCharts saved to:\n{VIS_DIR}")

print("\n" + "=" * 65)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 65)
