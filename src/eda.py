
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
        ROOT / "data" / "processed"
        / "clean_student_data.csv"
)

SQL_DIR = ROOT / "reports" / "sql_analysis"

OUTPUT_DIR = ROOT / "visualizations"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# COLOR PALETTE
# ==========================================

GOLDEN_BROWN = "#99621E"
RAW_SIENNA = "#D38B5D"
LEMON_YELLOW = "#F3FFB6"
RUSSIAN_GREEN = "#739E82"
HUNTER_GREEN = "#2C5530"

BACKGROUND = "#F8FAF0"

PALETTE = [
    HUNTER_GREEN,
    RUSSIAN_GREEN,
    GOLDEN_BROWN,
    RAW_SIENNA,
    LEMON_YELLOW
]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "axes.edgecolor": RUSSIAN_GREEN,
    "axes.labelcolor": HUNTER_GREEN,
    "axes.titlecolor": HUNTER_GREEN,
    "xtick.color": HUNTER_GREEN,
    "ytick.color": HUNTER_GREEN,
    "text.color": HUNTER_GREEN,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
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

generated_charts = []

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("EXPLORATORY DATA ANALYSIS")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

print(f"\nRecords: {len(df)}")
print(f"Columns: {len(df.columns)}")

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def load_sql(filename):

    return pd.read_csv(
        SQL_DIR / filename,
        encoding="utf-8-sig"
    )


def save_chart(fig, filename):

    fig.text(
        0.02,
        0.02,
        "SDU Academic Decision Support System | "
        "Synthetic demonstration data",
        fontsize=8,
        color=HUNTER_GREEN,
        alpha=0.8
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 1]
    )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    generated_charts.append(filename)

    print(f"Created: {filename}")


def bar_chart(
        labels,
        values,
        title,
        ylabel,
        filename,
        percentage=False,
        color=RUSSIAN_GREEN):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    labels = [str(label) for label in labels]

    bars = ax.bar(
        labels,
        values,
        color=color,
        width=0.65,
        edgecolor=HUNTER_GREEN,
        linewidth=0.4
    )

    ax.set_title(
        title,
        loc="left",
        pad=20
    )

    ax.set_ylabel(ylabel)

    ax.bar_label(
        bars,
        fmt="%.1f%%" if percentage else "%.0f",
        padding=5,
        fontsize=10
    )

    if percentage:

        ax.set_ylim(0, 110)

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

    else:

        ax.set_ylim(
            0,
            max(values) * 1.18
        )

    ax.tick_params(axis="x", rotation=0)

    ax.grid(axis="x", visible=False)

    save_chart(fig, filename)


def horizontal_chart(
        labels,
        values,
        title,
        xlabel,
        filename,
        percentage=False):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    labels = [str(label) for label in labels]

    bars = ax.barh(
        labels,
        values,
        color=RUSSIAN_GREEN,
        edgecolor=HUNTER_GREEN,
        linewidth=0.4,
        height=0.62
    )

    ax.invert_yaxis()

    ax.set_title(
        title,
        loc="left",
        pad=20
    )

    ax.set_xlabel(xlabel)

    ax.bar_label(
        bars,
        fmt="%.1f%%" if percentage else "%.0f",
        padding=5
    )

    if percentage:

        ax.set_xlim(0, 110)

        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

    else:

        ax.set_xlim(
            0,
            max(values) * 1.2
        )

    ax.grid(axis="y", visible=False)

    save_chart(fig, filename)


def comparison_chart(
        labels,
        first_values,
        second_values,
        first_label,
        second_label,
        title,
        filename):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    x = np.arange(len(labels))
    width = 0.34

    bars1 = ax.bar(
        x - width / 2,
        first_values,
        width,
        label=first_label,
        color=HUNTER_GREEN
    )

    bars2 = ax.bar(
        x + width / 2,
        second_values,
        width,
        label=second_label,
        color=RAW_SIENNA
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [str(label) for label in labels]
    )

    ax.set_title(
        title,
        loc="left",
        pad=20
    )

    ax.set_ylabel("Percentage")

    ax.set_ylim(0, 110)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2
    )

    ax.grid(axis="x", visible=False)

    save_chart(fig, filename)


# ==========================================
# 01. FACULTY DISTRIBUTION
# ==========================================

faculty = load_sql(
    "02_faculty_distribution.csv"
)

horizontal_chart(
    faculty["faculty"],
    faculty["total_records"],
    "Distribution by Faculty Scenario",
    "Number of records",
    "01_faculty_distribution.png"
)

# ==========================================
# 02. STUDY YEAR DISTRIBUTION
# ==========================================

year = load_sql(
    "03_study_year_distribution.csv"
)

bar_chart(
    year["study_year"],
    year["total_records"],
    "Distribution by Study Year",
    "Number of records",
    "02_study_year_distribution.png"
)

# ==========================================
# 03. GPA DISTRIBUTION
# ==========================================

gpa = load_sql(
    "04_gpa_distribution.csv"
)

bar_chart(
    gpa["gpa_range"],
    gpa["total_records"],
    "Academic Performance Distribution",
    "Number of records",
    "03_gpa_distribution.png",
    color=HUNTER_GREEN
)

# ==========================================
# 04. GPA BY FACULTY
# ==========================================

faculty_performance = load_sql(
    "05_faculty_performance.csv"
)

horizontal_chart(
    faculty_performance["faculty"],
    faculty_performance["high_gpa_rate"],
    "High GPA Rate by Faculty Scenario",
    "GPA 3.00 or above",
    "04_gpa_by_faculty.png",
    percentage=True
)

# ==========================================
# 05. GPA BY STUDY YEAR
# ==========================================

year_performance = load_sql(
    "06_study_year_performance.csv"
)

comparison_chart(
    year_performance["study_year"],
    year_performance["high_gpa_rate"],
    year_performance["low_gpa_rate"],
    "GPA 3.00 or above",
    "GPA below 2.50",
    "Academic Performance by Study Year",
    "05_gpa_by_study_year.png"
)

# ==========================================
# 06. ATTENDANCE AND GPA
# ==========================================

attendance = load_sql(
    "07_attendance_performance.csv"
)

comparison_chart(
    attendance["attendance"],
    attendance["high_gpa_rate"],
    attendance["low_gpa_rate"],
    "High GPA",
    "Low GPA",
    "Attendance and Academic Performance",
    "06_attendance_vs_gpa.png"
)

# ==========================================
# 07. STUDY HOURS AND GPA
# ==========================================

study_hours = load_sql(
    "08_study_hours_performance.csv"
)

bar_chart(
    study_hours["study_hours"],
    study_hours["high_gpa_rate"],
    "Independent Study Hours and High GPA",
    "High GPA rate",
    "07_study_hours_vs_gpa.png",
    percentage=True,
    color=HUNTER_GREEN
)

# ==========================================
# 08. EMPLOYMENT COMPARISON
# ==========================================

employment = load_sql(
    "09_employment_performance.csv"
)

comparison_chart(
    employment["employment_status"],
    employment["high_gpa_rate"],
    employment["high_stress_rate"],
    "High GPA",
    "High academic stress",
    "Employment and Academic Performance",
    "08_employment_comparison.png"
)

# ==========================================
# 09. SLEEP DURATION
# ==========================================

sleep = load_sql(
    "11_sleep_duration_analysis.csv"
)

comparison_chart(
    sleep["sleep_hours"],
    sleep["high_gpa_rate"],
    sleep["high_stress_rate"],
    "High GPA",
    "High stress",
    "Sleep Duration, GPA and Academic Stress",
    "09_sleep_duration_analysis.png"
)

# ==========================================
# 10. WORKLOAD AND ACADEMIC STRESS
# ==========================================

workload = load_sql(
    "12_workload_analysis.csv"
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    workload["workload_difficulty"],
    workload["high_gpa_rate"],
    marker="o",
    markersize=8,
    linewidth=2.8,
    color=HUNTER_GREEN,
    label="High GPA rate"
)

ax.plot(
    workload["workload_difficulty"],
    workload["high_stress_rate"],
    marker="s",
    markersize=8,
    linewidth=2.8,
    color=RAW_SIENNA,
    label="High stress rate"
)

ax.set_title(
    "Academic Workload, GPA and Stress",
    loc="left",
    pad=20
)

ax.set_xlabel("Workload difficulty (1-5)")
ax.set_ylabel("Percentage")
ax.set_xticks(range(1, 6))
ax.set_ylim(0, 105)

ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=100)
)

ax.legend(frameon=False)

save_chart(
    fig,
    "10_workload_vs_stress.png"
)

# ==========================================
# 11. ACADEMIC STRESS AND GPA
# ==========================================

stress = load_sql(
    "13_academic_stress_analysis.csv"
)

bar_chart(
    stress["academic_stress"],
    stress["high_gpa_rate"],
    "Academic Stress and High GPA",
    "High GPA rate",
    "11_academic_stress_vs_gpa.png",
    percentage=True,
    color=GOLDEN_BROWN
)

# ==========================================
# 12. TIME MANAGEMENT
# ==========================================

time_management = load_sql(
    "14_time_management_analysis.csv"
)

bar_chart(
    time_management["time_management"],
    time_management["high_gpa_rate"],
    "Time Management and Academic Performance",
    "High GPA rate",
    "12_time_management_vs_gpa.png",
    percentage=True
)

# ==========================================
# 13. AI USAGE FREQUENCY
# ==========================================

ai_frequency = load_sql(
    "15_ai_usage_frequency.csv"
)

bar_chart(
    ai_frequency["ai_frequency"],
    ai_frequency["total_records"],
    "Frequency of AI Tool Usage",
    "Number of records",
    "13_ai_usage_frequency.png",
    color=HUNTER_GREEN
)

# ==========================================
# 14. AI USAGE PURPOSES
# ==========================================

ai_purposes = load_sql(
    "17_ai_usage_purposes.csv"
)

horizontal_chart(
    ai_purposes["purpose"],
    ai_purposes["percentage_of_ai_users"],
    "Main Purposes of AI Tool Usage",
    "Percentage of AI users",
    "14_ai_usage_purposes.png",
    percentage=True
)

# ==========================================
# 15. ACADEMIC CHALLENGES
# ==========================================

challenges = load_sql(
    "18_academic_challenges.csv"
)

horizontal_chart(
    challenges["challenge"],
    challenges["percentage_of_records"],
    "Reported Academic Challenges (Simulated)",
    "Percentage of records",
    "15_academic_challenges.png",
    percentage=True
)

# ==========================================
# 16. ACADEMIC SUPPORT AND SATISFACTION
# ==========================================

support = load_sql(
    "20_academic_support_analysis.csv"
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    support["academic_support"],
    support["avg_university_satisfaction"],
    marker="o",
    markersize=9,
    color=HUNTER_GREEN,
    linewidth=3
)

ax.fill_between(
    support["academic_support"],
    1,
    support["avg_university_satisfaction"],
    color=RUSSIAN_GREEN,
    alpha=0.18
)

for x, y in zip(
        support["academic_support"],
        support["avg_university_satisfaction"]):

    ax.annotate(
        f"{y:.2f}",
        (x, y),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontweight="bold"
    )

ax.set_title(
    "Academic Support and University Satisfaction",
    loc="left",
    pad=20
)

ax.set_xlabel("Academic support rating")
ax.set_ylabel("Average satisfaction")
ax.set_xticks(range(1, 6))
ax.set_ylim(1, 5.3)

save_chart(
    fig,
    "16_support_vs_satisfaction.png"
)

# ==========================================
# 17. IMPROVEMENT SUGGESTIONS
# ==========================================

improvements = load_sql(
    "21_improvement_suggestions.csv"
)

horizontal_chart(
    improvements["improvements"],
    improvements["frequency"],
    "University Improvement Suggestions",
    "Number of simulated responses",
    "17_improvement_suggestions.png"
)

# ==========================================
# 18. STUDY HABITS SEGMENTATION
# ==========================================

segments = load_sql(
    "24_study_habits_segmentation.csv"
)

horizontal_chart(
    segments["study_segment"],
    segments["high_gpa_rate"],
    "Academic Performance by Study Habits",
    "High GPA rate",
    "18_study_habits_segmentation.png",
    percentage=True
)

# ==========================================
# 19. SPEARMAN CORRELATION HEATMAP
# ==========================================

correlation_columns = {
    "gpa_category": "GPA category",
    "study_hours_code": "Study hours",
    "attendance_code": "Attendance",
    "time_management": "Time management",
    "workload_difficulty": "Workload",
    "sleep_hours_code": "Sleep hours",
    "employment_hours_code": "Employment hours",
    "academic_stress_code": "Academic stress",
    "ai_frequency_code": "AI frequency",
    "academic_support": "Academic support",
    "university_satisfaction": "University satisfaction",
    "academic_satisfaction": "Academic satisfaction"
}

correlation_data = df[
    list(correlation_columns.keys())
].rename(columns=correlation_columns)

correlation_matrix = (
    correlation_data.corr(
        method="spearman"
    )
)

mask = np.triu(
    np.ones_like(
        correlation_matrix,
        dtype=bool
    ),
    k=1
)

from matplotlib.colors import LinearSegmentedColormap

correlation_cmap = (
    LinearSegmentedColormap.from_list(
        "sdu_correlation",
        [
            GOLDEN_BROWN,
            BACKGROUND,
            HUNTER_GREEN
        ]
    )
)

fig, ax = plt.subplots(figsize=(14, 11))

sns.heatmap(
    correlation_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap=correlation_cmap,
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5,
    square=True,
    annot_kws={"size": 9},
    ax=ax
)

ax.set_title(
    "Spearman Correlation Matrix",
    loc="left",
    pad=25
)

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right"
)

save_chart(
    fig,
    "19_correlation_heatmap.png"
)

correlation_matrix.to_csv(
    ROOT / "reports"
    / "spearman_correlation_matrix.csv"
)

# ==========================================
# 20. FACULTY AND STUDY YEAR HEATMAP
# ==========================================

faculty_year = load_sql(
    "25_faculty_year_comparison.csv"
)

heatmap_data = faculty_year.pivot(
    index="faculty",
    columns="study_year",
    values="group_high_gpa_rate"
)

heatmap_data = heatmap_data.reindex(
    columns=["1st", "2nd", "3rd", "4th"]
)

heatmap_cmap = (
    LinearSegmentedColormap.from_list(
        "sdu_performance",
        [
            LEMON_YELLOW,
            RUSSIAN_GREEN,
            HUNTER_GREEN
        ]
    )
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".1f",
    cmap=heatmap_cmap,
    vmin=0,
    vmax=100,
    linewidths=1,
    linecolor=BACKGROUND,
    cbar_kws={
        "label": "High GPA rate (%)"
    },
    ax=ax
)

ax.set_title(
    "High GPA Rate by Faculty and Study Year (%)",
    loc="left",
    pad=20
)

ax.set_xlabel("Study year")
ax.set_ylabel("Faculty scenario")

save_chart(
    fig,
    "20_faculty_year_heatmap.png"
)

# ==========================================
# SAVE VISUALIZATION MANIFEST
# ==========================================

manifest = pd.DataFrame({
    "chart_id": range(
        1,
        len(generated_charts) + 1
    ),
    "filename": generated_charts,
    "data_source": "synthetic"
})

manifest.to_csv(
    ROOT / "reports"
    / "visualization_manifest.csv",
    index=False
)

# ==========================================
# FINAL VALIDATION
# ==========================================

assert len(generated_charts) == 20

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in generated_charts
)

print("\n" + "=" * 65)
print("EXPLORATORY DATA ANALYSIS SUMMARY")
print("=" * 65)

print(f"Records analyzed: {len(df)}")
print(f"Visualizations generated: {len(generated_charts)}")
print("Correlation method: Spearman")
print("Data source: Synthetic")
print("Additional CSV reports: 2")

print(f"\nCharts saved to:\n{OUTPUT_DIR}")

print("\n" + "=" * 65)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 65)
