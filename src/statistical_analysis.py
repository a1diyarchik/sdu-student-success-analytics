
from pathlib import Path
import warnings

import pandas as pd
import numpy as np

from scipy.stats import (
    spearmanr,
    chi2_contingency,
    mannwhitneyu,
    kruskal
)

from statsmodels.stats.multitest import multipletests
from statsmodels.miscmodels.ordinal_model import OrderedModel

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
        ROOT / "data" / "processed"
        / "clean_student_data.csv"
)

REPORT_DIR = (
        ROOT / "reports" / "statistical_analysis"
)

VIS_DIR = ROOT / "visualizations"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

# ==========================================
# COLOR PALETTE
# ==========================================

GOLDEN_BROWN = "#99621E"
RAW_SIENNA = "#D38B5D"
LEMON_YELLOW = "#F3FFB6"
RUSSIAN_GREEN = "#739E82"
HUNTER_GREEN = "#2C5530"

BACKGROUND = "#F8FAF0"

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

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

assert df["data_source"].eq("synthetic").all()
assert df["synthetic_id"].is_unique

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("STATISTICAL ANALYSIS")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

print(f"\nRecords: {len(df)}")
print(f"Significance level: {ALPHA}")

test_results = []
generated_charts = []

# ==========================================
# HELPER FUNCTIONS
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
        rect=[0, 0.06, 1, 1]
    )

    fig.savefig(
        VIS_DIR / filename,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    generated_charts.append(filename)

    print(f"Created: {filename}")


def significance_label(p_value):

    if pd.isna(p_value):
        return "Not evaluated"

    if p_value < ALPHA:
        return "Statistically significant"

    return "Not statistically significant"


def correlation_strength(value):

    value = abs(value)

    if value < 0.10:
        return "Negligible"

    if value < 0.30:
        return "Weak"

    if value < 0.50:
        return "Moderate"

    if value < 0.70:
        return "Strong"

    return "Very strong"


def add_test(
        test_name,
        variable,
        outcome,
        statistic,
        p_value,
        effect_size,
        effect_type):

    test_results.append({
        "test": test_name,
        "variable": variable,
        "outcome": outcome,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size": float(effect_size),
        "effect_type": effect_type,
        "data_source": "synthetic"
    })


# ==========================================
# 1. SPEARMAN CORRELATION
# ==========================================

print("\n1. SPEARMAN CORRELATION")
print("-" * 65)

spearman_variables = {
    "study_hours_code": "Study hours",
    "attendance_code": "Attendance",
    "time_management": "Time management",
    "workload_difficulty": "Academic workload",
    "sleep_hours_code": "Sleep duration",
    "employment_hours_code": "Employment hours",
    "academic_stress_code": "Academic stress",
    "ai_frequency_code": "AI frequency",
    "academic_support": "Academic support",
    "study_environment": "Study environment",
    "library_usage_code": "Library usage",
    "online_resources_code": "Online resources",
    "deadline_completion_code": "Deadline completion"
}

spearman_rows = []

for column, label in spearman_variables.items():

    rho, p_value = spearmanr(
        df[column],
        df["gpa_category"],
        nan_policy="omit"
    )

    spearman_rows.append({
        "variable": column,
        "label": label,
        "spearman_rho": rho,
        "p_value": p_value,
        "strength": correlation_strength(rho),
        "direction": (
            "Positive" if rho > 0
            else "Negative" if rho < 0
            else "None"
        )
    })

    add_test(
        "Spearman correlation",
        column,
        "gpa_category",
        rho,
        p_value,
        rho,
        "Spearman rho"
    )

    print(
        f"{label:25s} "
        f"rho={rho:7.4f} "
        f"p={p_value:.6f}"
    )

# Academic support and satisfaction

support_rho, support_p = spearmanr(
    df["academic_support"],
    df["university_satisfaction"]
)

add_test(
    "Spearman correlation",
    "academic_support",
    "university_satisfaction",
    support_rho,
    support_p,
    support_rho,
    "Spearman rho"
)

print(
    "\nAcademic support vs "
    "university satisfaction:"
)

print(
    f"rho={support_rho:.4f}, "
    f"p={support_p:.6f}"
)

spearman_df = pd.DataFrame(
    spearman_rows
)

spearman_df = spearman_df.sort_values(
    "spearman_rho",
    ascending=False
)

spearman_df.to_csv(
    REPORT_DIR / "spearman_correlations.csv",
    index=False
)

# ==========================================
# 2. CHI-SQUARE TEST AND CRAMER'S V
# ==========================================

print("\n2. CHI-SQUARE TEST")
print("-" * 65)

chi_variables = [
    "faculty",
    "study_year",
    "high_attendance",
    "employed",
    "frequent_ai_usage",
    "high_stress",
    "high_workload"
]

chi_rows = []

for column in chi_variables:

    contingency = pd.crosstab(
        df[column],
        df["high_gpa"]
    )

    chi2, p_value, dof, expected = (
        chi2_contingency(
            contingency,
            correction=False
        )
    )

    n = contingency.to_numpy().sum()

    rows, cols = contingency.shape

    denominator = n * min(
        rows - 1,
        cols - 1
    )

    cramers_v = (
        np.sqrt(chi2 / denominator)
        if denominator > 0
        else np.nan
    )

    assumptions_met = bool(
        (expected >= 5).all()
    )

    chi_rows.append({
        "variable": column,
        "chi_square": chi2,
        "degrees_of_freedom": dof,
        "p_value": p_value,
        "cramers_v": cramers_v,
        "minimum_expected_count": expected.min(),
        "assumptions_met": assumptions_met
    })

    # Exclude unreliable asymptotic tests
    # from the multiple-testing family.

    if assumptions_met:

        add_test(
            "Chi-square test",
            column,
            "high_gpa",
            chi2,
            p_value,
            cramers_v,
            "Cramer's V"
        )

    print(
        f"{column:25s} "
        f"chi2={chi2:8.4f} "
        f"p={p_value:.6f} "
        f"V={cramers_v:.4f} "
        f"valid={assumptions_met}"
    )

chi_df = pd.DataFrame(chi_rows)

chi_df.to_csv(
    REPORT_DIR / "chi_square_tests.csv",
    index=False
)

# ==========================================
# 3. MANN-WHITNEY U TEST
# ==========================================

print("\n3. MANN-WHITNEY U TEST")
print("-" * 65)

binary_variables = [
    "employed",
    "ai_user",
    "high_attendance",
    "high_stress",
    "high_workload"
]

mann_rows = []

for column in binary_variables:

    group_1 = df.loc[
        df[column] == 1,
        "gpa_category"
    ]

    group_0 = df.loc[
        df[column] == 0,
        "gpa_category"
    ]

    statistic, p_value = mannwhitneyu(
        group_1,
        group_0,
        alternative="two-sided",
        method="asymptotic"
    )

    rank_biserial = (
            2 * statistic
            / (len(group_1) * len(group_0))
            - 1
    )

    mann_rows.append({
        "variable": column,
        "group_1_size": len(group_1),
        "group_0_size": len(group_0),
        "group_1_median": group_1.median(),
        "group_0_median": group_0.median(),
        "u_statistic": statistic,
        "p_value": p_value,
        "rank_biserial": rank_biserial
    })

    add_test(
        "Mann-Whitney U",
        column,
        "gpa_category",
        statistic,
        p_value,
        rank_biserial,
        "Rank-biserial correlation"
    )

    print(
        f"{column:25s} "
        f"U={statistic:9.2f} "
        f"p={p_value:.6f} "
        f"effect={rank_biserial:.4f}"
    )

mann_df = pd.DataFrame(mann_rows)

mann_df.to_csv(
    REPORT_DIR / "mann_whitney_tests.csv",
    index=False
)

# ==========================================
# 4. KRUSKAL-WALLIS TEST
# ==========================================

print("\n4. KRUSKAL-WALLIS TEST")
print("-" * 65)

group_variables = [
    "faculty",
    "study_year",
    "study_hours",
    "sleep_hours",
    "ai_frequency",
    "workload_difficulty"
]

kruskal_rows = []

for column in group_variables:

    groups = [
        group["gpa_category"].to_numpy()
        for _, group in df.groupby(column)
    ]

    statistic, p_value = kruskal(*groups)

    n = sum(len(group) for group in groups)
    k = len(groups)

    epsilon_squared = max(
        0,
        (statistic - k + 1) / (n - k)
    )

    kruskal_rows.append({
        "variable": column,
        "number_of_groups": k,
        "h_statistic": statistic,
        "p_value": p_value,
        "epsilon_squared": epsilon_squared,
        "minimum_group_size": min(
            len(group) for group in groups
        )
    })

    add_test(
        "Kruskal-Wallis",
        column,
        "gpa_category",
        statistic,
        p_value,
        epsilon_squared,
        "Adjusted rank effect size"
    )

    print(
        f"{column:25s} "
        f"H={statistic:8.4f} "
        f"p={p_value:.6f} "
        f"effect={epsilon_squared:.4f}"
    )

kruskal_df = pd.DataFrame(
    kruskal_rows
)

kruskal_df.to_csv(
    REPORT_DIR / "kruskal_wallis_tests.csv",
    index=False
)

# ==========================================
# 5. MULTIPLE TESTING CORRECTION
# ==========================================

print("\n5. MULTIPLE TESTING CORRECTION")
print("-" * 65)

tests_df = pd.DataFrame(
    test_results
)

assert np.isfinite(
    tests_df["p_value"]
).all()

reject, adjusted_p, _, _ = multipletests(
    tests_df["p_value"],
    alpha=ALPHA,
    method="fdr_bh"
)

tests_df["adjusted_p_value"] = adjusted_p

tests_df["significant_before_correction"] = (
        tests_df["p_value"] < ALPHA
)

tests_df["significant_after_correction"] = reject

tests_df["interpretation"] = (
    tests_df["adjusted_p_value"]
    .apply(significance_label)
)

tests_df = tests_df.sort_values(
    "adjusted_p_value"
)

tests_df.to_csv(
    REPORT_DIR / "hypothesis_testing_results.csv",
    index=False
)

print(f"Total tests: {len(tests_df)}")

print(
    "Significant before correction: "
    f"{tests_df['significant_before_correction'].sum()}"
)

print(
    "Significant after correction: "
    f"{tests_df['significant_after_correction'].sum()}"
)

print("Correction: Benjamini-Hochberg FDR")

# ==========================================
# 6. ORDINAL LOGISTIC REGRESSION
# ==========================================

print("\n6. ORDINAL LOGISTIC REGRESSION")
print("-" * 65)

# GPA is an ordinal outcome (0-4).
# No GPA-derived predictors are included.
#
# Academic satisfaction is excluded because
# the generator constructs it partly from GPA.
#
# Predictors are treated as numeric ordinal
# scores for this demonstration.

model_features = [
    "study_hours_code",
    "attendance_code",
    "workload_difficulty",
    "employment_hours_code",
    "sleep_hours_code",
    "ai_frequency_code",
    "academic_support"
]

X = df[model_features].astype(float)

y = df["gpa_category"].astype(int)

assert X.notna().all().all()

ordinal_model = OrderedModel(
    y,
    X,
    distr="logit"
)

with warnings.catch_warnings(record=True) as captured:

    warnings.simplefilter("always")

    fitted_model = ordinal_model.fit(
        method="bfgs",
        maxiter=1000,
        disp=False
    )

converged = bool(
    fitted_model.mle_retvals.get(
        "converged",
        False
    )
)

print(f"Model converged: {converged}")
print(f"Log likelihood: {fitted_model.llf:.4f}")
print(f"AIC: {fitted_model.aic:.4f}")
print(f"BIC: {fitted_model.bic:.4f}")

for warning in captured:
    print(f"Model warning: {warning.message}")

if not converged:

    raise RuntimeError(
        "Ordinal regression did not converge."
    )

confidence = fitted_model.conf_int()

regression_df = pd.DataFrame({
    "variable": model_features,
    "coefficient": fitted_model.params.loc[
        model_features
    ].to_numpy(),
    "standard_error": fitted_model.bse.loc[
        model_features
    ].to_numpy(),
    "p_value": fitted_model.pvalues.loc[
        model_features
    ].to_numpy(),
    "ci_lower": confidence.loc[
        model_features
    ].iloc[:, 0].to_numpy(),
    "ci_upper": confidence.loc[
        model_features
    ].iloc[:, 1].to_numpy()
})

assert np.isfinite(
    regression_df.select_dtypes(
        include="number"
    ).to_numpy()
).all()

regression_df["odds_ratio"] = np.exp(
    regression_df["coefficient"]
)

regression_df["odds_ratio_lower"] = np.exp(
    regression_df["ci_lower"]
)

regression_df["odds_ratio_upper"] = np.exp(
    regression_df["ci_upper"]
)

# Separate correction family for the
# seven regression predictor coefficients.

model_reject, model_adjusted, _, _ = multipletests(
    regression_df["p_value"],
    alpha=ALPHA,
    method="fdr_bh"
)

regression_df["adjusted_p_value"] = (
    model_adjusted
)

regression_df["significant"] = model_reject

regression_df["data_source"] = "synthetic"

regression_df.to_csv(
    REPORT_DIR / "ordinal_logistic_regression.csv",
    index=False
)

model_summary = (
    fitted_model.summary().as_text()
)

summary_text = (
        "DATA SOURCE: SYNTHETIC\n\n"
        + model_summary
        + "\n\nMethodological limitations:\n"
        + "Proportional odds assumption not tested.\n"
        + "Ordinal predictors treated as numeric scores.\n"
        + "Results demonstrate simulated associations.\n"
        + "No real-world inference or causal claims.\n"
)

(
        REPORT_DIR / "ordinal_model_summary.txt"
).write_text(
    summary_text,
    encoding="utf-8"
)

print(
    regression_df[
        [
            "variable",
            "coefficient",
            "odds_ratio",
            "adjusted_p_value",
            "significant"
        ]
    ].round(4).to_string(index=False)
)

# ==========================================
# 7. MODEL FIT SUMMARY
# ==========================================

fit_summary = pd.DataFrame([{
    "observations": len(df),
    "predictors": len(model_features),
    "outcome_categories": y.nunique(),
    "converged": converged,
    "log_likelihood": fitted_model.llf,
    "aic": fitted_model.aic,
    "bic": fitted_model.bic,
    "mcfadden_pseudo_r2": (
            1 - fitted_model.llf
            / fitted_model.llnull
    ),
    "data_source": "synthetic"
}])

fit_summary.to_csv(
    REPORT_DIR / "ordinal_model_fit.csv",
    index=False
)

# ==========================================
# 21. SPEARMAN CORRELATION CHART
# ==========================================

print("\n7. CREATING STATISTICAL VISUALIZATIONS")
print("-" * 65)

plot_df = spearman_df.sort_values(
    "spearman_rho"
)

colors = [
    HUNTER_GREEN if value >= 0
    else RAW_SIENNA
    for value in plot_df["spearman_rho"]
]

fig, ax = plt.subplots(
    figsize=(12, 8)
)

bars = ax.barh(
    plot_df["label"],
    plot_df["spearman_rho"],
    color=colors
)

ax.axvline(
    0,
    color=HUNTER_GREEN,
    linewidth=1
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=5,
    fontsize=10
)

ax.set_xlim(-1, 1)

ax.set_title(
    "Spearman Correlations with GPA",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Spearman correlation coefficient"
)

ax.grid(axis="x", alpha=0.18)

save_chart(
    fig,
    "21_spearman_gpa_correlations.png"
)

# ==========================================
# 22. CHI-SQUARE EFFECT SIZES
# ==========================================

plot_df = chi_df.sort_values(
    "cramers_v"
)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

bars = ax.barh(
    plot_df["variable"]
    .str.replace("_", " ")
    .str.title(),
    plot_df["cramers_v"],
    color=RUSSIAN_GREEN
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=5
)

ax.set_xlim(0, 1)

ax.set_title(
    "Categorical Associations with High GPA",
    loc="left",
    pad=20
)

ax.set_xlabel("Cramer's V")

save_chart(
    fig,
    "22_chi_square_effect_sizes.png"
)

# ==========================================
# 23. REGRESSION ODDS RATIOS
# ==========================================

plot_df = regression_df.sort_values(
    "odds_ratio"
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

positions = np.arange(
    len(plot_df)
)

for position, (_, row) in zip(
        positions,
        plot_df.iterrows()):

    color = (
        HUNTER_GREEN
        if row["significant"]
        else RUSSIAN_GREEN
    )

    ax.errorbar(
        row["odds_ratio"],
        position,
        xerr=[
            [
                row["odds_ratio"]
                - row["odds_ratio_lower"]
            ],
            [
                row["odds_ratio_upper"]
                - row["odds_ratio"]
            ]
        ],
        fmt="o",
        color=color,
        markersize=8,
        capsize=5,
        linewidth=2
    )

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_df["variable"]
    .str.replace("_code", "")
    .str.replace("_", " ")
    .str.title()
)

ax.axvline(
    1,
    color=GOLDEN_BROWN,
    linestyle="--",
    linewidth=1.5
)

ax.set_xscale("log")

ax.set_title(
    "Ordinal Logistic Regression: Odds Ratios",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Odds ratio (unadjusted 95% confidence interval)"
)

ax.grid(
    axis="x",
    alpha=0.18
)

save_chart(
    fig,
    "23_ordinal_regression_odds_ratios.png"
)

# ==========================================
# 24. MANN-WHITNEY EFFECT SIZES
# ==========================================

plot_df = mann_df.sort_values(
    "rank_biserial"
)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

colors = [
    HUNTER_GREEN if value >= 0
    else RAW_SIENNA
    for value in plot_df["rank_biserial"]
]

bars = ax.barh(
    plot_df["variable"]
    .str.replace("_", " ")
    .str.title(),
    plot_df["rank_biserial"],
    color=colors
)

ax.axvline(
    0,
    color=HUNTER_GREEN,
    linewidth=1
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=5
)

ax.set_xlim(-1, 1)

ax.set_title(
    "GPA Differences Between Binary Groups",
    loc="left",
    pad=20
)

ax.set_xlabel(
    "Rank-biserial correlation"
)

save_chart(
    fig,
    "24_mann_whitney_effect_sizes.png"
)

# ==========================================
# 25. MULTIPLE TESTING CORRECTION
# ==========================================

before = int(
    tests_df[
        "significant_before_correction"
    ].sum()
)

after = int(
    tests_df[
        "significant_after_correction"
    ].sum()
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars = ax.bar(
    [
        "Before correction",
        "After FDR correction"
    ],
    [before, after],
    color=[
        RAW_SIENNA,
        HUNTER_GREEN
    ],
    width=0.55
)

ax.bar_label(
    bars,
    padding=7,
    fontsize=13,
    fontweight="bold"
)

ax.set_ylim(
    0,
    max(len(tests_df), 1) * 1.10
)

ax.set_title(
    "Impact of Multiple Testing Correction",
    loc="left",
    pad=20
)

ax.set_ylabel(
    "Number of significant tests"
)

save_chart(
    fig,
    "25_multiple_testing_correction.png"
)

# ==========================================
# 8. STATISTICAL ANALYSIS SUMMARY
# ==========================================

summary = pd.DataFrame([{
    "records": len(df),
    "spearman_tests": len(spearman_df) + 1,
    "chi_square_tests": len(chi_df),
    "mann_whitney_tests": len(mann_df),
    "kruskal_wallis_tests": len(kruskal_df),
    "total_tests_corrected": len(tests_df),
    "significant_before_correction": before,
    "significant_after_correction": after,
    "regression_predictors": len(model_features),
    "significant_regression_predictors": int(
        regression_df["significant"].sum()
    ),
    "model_converged": converged,
    "visualizations_generated": len(
        generated_charts
    ),
    "data_source": "synthetic"
}])

summary.to_csv(
    REPORT_DIR / "statistical_analysis_summary.csv",
    index=False
)

# ==========================================
# FINAL VALIDATION
# ==========================================

assert len(generated_charts) == 5

assert all(
    (VIS_DIR / filename).exists()
    for filename in generated_charts
)

assert len(tests_df) > 0

print("\n" + "=" * 65)
print("STATISTICAL ANALYSIS SUMMARY")
print("=" * 65)

print(f"Records analyzed: {len(df)}")

print(
    f"Spearman tests: "
    f"{len(spearman_df) + 1}"
)

print(f"Chi-square tests: {len(chi_df)}")
print(f"Mann-Whitney tests: {len(mann_df)}")
print(f"Kruskal-Wallis tests: {len(kruskal_df)}")

print(f"Total tests corrected: {len(tests_df)}")

print(
    f"Significant before correction: {before}"
)

print(
    f"Significant after correction: {after}"
)

print(
    f"Regression predictors: "
    f"{len(model_features)}"
)

print(
    f"Significant regression predictors: "
    f"{regression_df['significant'].sum()}"
)

print(f"Model converged: {converged}")

print(
    f"New visualizations: "
    f"{len(generated_charts)}"
)

print(f"\nReports saved to:\n{REPORT_DIR}")

print("\n" + "=" * 65)
print("STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)
