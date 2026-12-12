
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SDU Student Success Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "app_data"

# ==========================================
# COLOR PALETTE
# ==========================================

GOLD = "#99621E"
SIENNA = "#D38B5D"
LEMON = "#F3FFB6"
GREEN = "#739E82"
DARK = "#2C5530"
BG = "#F8FAF0"
WHITE = "#FFFFFF"

PALETTE = [
    DARK,
    GREEN,
    SIENNA,
    GOLD,
    LEMON
]


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background-color: #F8FAF0;
}

[data-testid="stHeader"] {
    background-color: #F8FAF0;
}

.block-container {
    max-width: 1500px;
    padding-top: 5rem;
    padding-bottom: 2rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #2C5530;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #FFFFFF;
}

[data-testid="stSidebar"]
[data-testid="stCaptionContainer"] p {
    color: #F3FFB6;
    opacity: 1;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(243, 255, 182, 0.25);
}

/* KPI CARDS */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E1D2;
    border-radius: 14px;
    padding: 20px;
    min-height: 110px;
    box-shadow: 0 4px 12px rgba(44,85,48,0.06);
}

[data-testid="stMetricValue"] {
    color: #2C5530;
    font-size: clamp(1.4rem, 2.3vw, 2rem);
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #58785D;
}

/* HEADINGS */

h1, h2, h3 {
    color: #2C5530;
}

[data-testid="stCaptionContainer"] p {
    color: #58785D;
    font-size: 14px;
    opacity: 1;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(
        110deg,
        #2C5530,
        #426C46
    );
    color: #FFFFFF;
    border-radius: 16px;
    padding: 30px;
    margin-bottom: 20px;
    border-left: 7px solid #739E82;
}

.hero h1 {
    color: #F3FFB6;
    margin: 0;
    font-size: 32px;
    font-weight: 700;
}

.hero p {
    color: #FFFFFF;
    margin: 8px 0 0;
    font-size: 15px;
}

/* DATA NOTICE */

.notice {
    background-color: #F3FFB6;
    color: #2C5530;
    border-left: 5px solid #739E82;
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 20px;
    font-size: 13px;
}

/* INFORMATION CARDS */

.info-card {
    background-color: #FFFFFF;
    border: 1px solid #D5E1D2;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.info-card h3 {
    margin-top: 0;
    color: #2C5530;
}

/* CHART CONTAINERS */

[data-testid="stPlotlyChart"] {
    background-color: #FFFFFF;
    border-radius: 14px;
    padding: 10px;
    box-shadow: 0 4px 12px rgba(44,85,48,0.05);
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2C5530;
    color: #F3FFB6;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #739E82;
    color: #FFFFFF;
    border: none;
}

/* FOOTER */

.footer {
    color: #58785D;
    text-align: center;
    font-size: 12px;
    padding-top: 20px;
    margin-top: 35px;
    border-top: 1px solid #D5E1D2;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD APPLICATION DATA
# ==========================================

@st.cache_data
def load_csv(filename):

    return pd.read_csv(
        DATA / filename,
        encoding="utf-8-sig"
    )


@st.cache_data
def load_json(filename):

    with (DATA / filename).open(
            "r",
            encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_resource
def load_model():

    # Load only the locally generated,
    # trusted model artifact.

    artifact = joblib.load(
        DATA / "best_model.joblib"
    )

    if artifact["data_source"] != "synthetic":
        raise ValueError("Unexpected model source.")

    return artifact


try:

    df = load_csv("student_records.csv")

    project = load_json("project_info.json")

    assert df["data_source"].eq("synthetic").all()

except Exception as error:

    st.error(
        f"Unable to load application data: {error}"
    )

    st.stop()

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def header(title, description):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>

        <div class="notice">
            Synthetic demonstration data.
            Not official SDU statistics.
            Not intended for real student decisions.
        </div>
        """,
        unsafe_allow_html=True
    )


def section(title, description=None):

    st.subheader(title)

    if description:
        st.caption(description)


def chart(fig, height=360):

    fig.update_layout(

        height=height,

        paper_bgcolor=WHITE,

        plot_bgcolor=WHITE,

        font=dict(
            family="Arial",
            color=DARK,
            size=12
        ),

        title_font=dict(
            size=17,
            color=DARK
        ),

        margin=dict(
            l=25,
            r=25,
            t=65,
            b=35
        ),

        colorway=PALETTE,

        legend=dict(
            orientation="h",
            y=-0.18
        )
    )

    fig.update_xaxes(
        gridcolor="#EDF1EA",
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#EDF1EA",
        automargin=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def metric_row(items):

    columns = st.columns(len(items))

    for column, (label, value) in zip(
            columns,
            items
    ):

        column.metric(label, value)


def percentage(series):

    return f"{series.mean() * 100:.1f}%"


def grouped_rate(data, category, indicator):

    result = (
        data.groupby(
            category,
            observed=True
        )[indicator]
        .agg(["mean", "count"])
        .reset_index()
    )

    result["rate"] = result["mean"] * 100

    return result


def distribution(data, column, order=None):

    result = (
        data[column]
        .value_counts()
        .rename_axis(column)
        .reset_index(name="records")
    )

    if order is not None:

        result[column] = pd.Categorical(
            result[column],
            categories=order,
            ordered=True
        )

        result = result.sort_values(column)

    return result


def rate_chart(
        data,
        category,
        indicator,
        title,
        order=None,
        color=GREEN):

    result = grouped_rate(
        data,
        category,
        indicator
    )

    category_orders = (
        {category: order}
        if order is not None
        else {}
    )

    fig = px.bar(

        result,

        x=category,

        y="rate",

        text="rate",

        title=title,

        category_orders=category_orders,

        hover_data=["count"],

        color_discrete_sequence=[color]
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_yaxes(
        title="Percentage",
        range=[0, 110],
        ticksuffix="%"
    )

    fig.update_xaxes(title=None)

    chart(fig)


def count_chart(
        data,
        column,
        title,
        order=None):

    result = distribution(
        data,
        column,
        order
    )

    fig = px.bar(

        result,

        x=column,

        y="records",

        text="records",

        title=title,

        color_discrete_sequence=[GREEN]
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_yaxes(
        title="Records",
        range=[
            0,
            max(result["records"]) * 1.2
        ]
    )

    fig.update_xaxes(title=None)

    chart(fig)


GPA_ORDER = [
    "Below 2.00",
    "2.00–2.49",
    "2.50–2.99",
    "3.00–3.49",
    "3.50–4.00"
]

YEAR_ORDER = [
    "1st", "2nd", "3rd", "4th"
]

ATTENDANCE_ORDER = [
    "Below 50%",
    "50–69%",
    "70–84%",
    "85–94%",
    "95–100%"
]

STUDY_ORDER = [
    "0–5",
    "6–10",
    "11–15",
    "16–20",
    "21+"
]

FREQUENCY_ORDER = [
    "Never",
    "Rarely",
    "Sometimes",
    "Often",
    "Always"
]

USAGE_ORDER = [
    "Never",
    "Rarely",
    "Sometimes",
    "Often",
    "Daily"
]

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# 🎓 SDU")

    st.markdown(
        "**STUDENT SUCCESS ANALYTICS**"
    )

    st.caption(
        "Academic Decision Support System"
    )

    st.divider()

    page = st.radio(

        "NAVIGATION",

        [
            "Executive Overview",
            "Academic Performance",
            "Study Habits & Wellbeing",
            "AI & University Experience",
            "Statistical Analysis",
            "Machine Learning",
            "Scenario Simulator",
            "About the Project"
        ]
    )

    st.divider()

    st.markdown("**DATASET FILTERS**")

    selected_faculties = st.multiselect(

        "Faculty scenario",

        sorted(df["faculty"].unique()),

        default=list(
            sorted(df["faculty"].unique())
        )
    )

    selected_years = st.multiselect(

        "Study year",

        YEAR_ORDER,

        default=YEAR_ORDER
    )

    st.divider()

    st.caption("DEVELOPED BY")

    st.markdown("**Aldiyar Nassyrov**")

    st.caption(
        "Independent Data Analytics Project"
    )

# ==========================================
# FILTER DATA
# ==========================================

filtered = df[

    df["faculty"].isin(selected_faculties)

    & df["study_year"].isin(selected_years)

    ].copy()

descriptive_pages = [

    "Executive Overview",

    "Academic Performance",

    "Study Habits & Wellbeing",

    "AI & University Experience"
]

if filtered.empty and page in descriptive_pages:

    st.warning(
        "No records match the selected filters."
    )

    st.stop()

if page in descriptive_pages:

    st.caption(
        f"Showing {len(filtered)} "
        f"of {len(df)} synthetic records"
    )

# ==========================================
# PAGE 1. EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    header(

        "Executive Overview",

        "A comprehensive overview of academic "
        "performance and student experience."
    )

    metric_row([

        ("Total Records", len(filtered)),

        (
            "High GPA Rate",
            percentage(filtered["high_gpa"])
        ),

        (
            "Academic Risk",
            percentage(filtered["low_gpa"])
        ),

        (
            "High Attendance",
            percentage(filtered["high_attendance"])
        ),

        (
            "Satisfaction",
            f"{filtered['university_satisfaction'].mean():.2f}/5"
        )
    ])

    left, right = st.columns([1.25, 1])

    with left:

        result = distribution(
            filtered,
            "gpa_range",
            GPA_ORDER
        )

        fig = px.bar(

            result,

            x="gpa_range",

            y="records",

            text="records",

            title="GPA Distribution",

            color="gpa_range",

            color_discrete_map={
                GPA_ORDER[0]: GOLD,
                GPA_ORDER[1]: SIENNA,
                GPA_ORDER[2]: GREEN,
                GPA_ORDER[3]: DARK,
                GPA_ORDER[4]: DARK
            },

            category_orders={
                "gpa_range": GPA_ORDER
            }
        )

        fig.update_traces(
            textposition="outside"
        )

        fig.update_layout(
            showlegend=False
        )

        fig.update_xaxes(title=None)

        fig.update_yaxes(
            range=[
                0,
                max(result["records"]) * 1.2
            ]
        )

        chart(fig)

    with right:

        risk_count = int(
            filtered["low_gpa"].sum()
        )

        fig = go.Figure(

            go.Pie(

                labels=[
                    "GPA ≥ 2.50",
                    "GPA below 2.50"
                ],

                values=[
                    len(filtered) - risk_count,
                    risk_count
                ],

                hole=0.65,

                marker=dict(
                    colors=[DARK, SIENNA]
                ),

                textinfo="percent"
            )
        )

        fig.update_layout(

            title="Academic Risk Distribution",

            annotations=[dict(

                text=str(len(filtered)),

                x=0.5,
                y=0.5,

                font_size=26,

                showarrow=False
            )]
        )

        chart(fig)

    left, right = st.columns([1.25, 1])

    with left:

        result = grouped_rate(
            filtered,
            "faculty",
            "high_gpa"
        ).sort_values("rate")

        result["faculty"] = (
            result["faculty"]
            .str.replace(
                " (scenario)",
                "",
                regex=False
            )
        )

        fig = px.bar(

            result,

            x="rate",

            y="faculty",

            orientation="h",

            text="rate",

            title="High GPA by Faculty Scenario",

            color_discrete_sequence=[GREEN]
        )

        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig.update_xaxes(
            range=[0, 110],
            ticksuffix="%",
            title=None
        )

        fig.update_yaxes(title=None)

        chart(fig)

    with right:

        count_chart(
            filtered,
            "study_year",
            "Study Year Distribution",
            YEAR_ORDER
        )

    section("Project Highlights")

    metric_row([

        (
            "SQL Queries",
            project["sql_queries"]
        ),

        (
            "Statistical Tests",
            project["statistical_tests"]
        ),

        (
            "ML Models",
            project["models_compared"]
        ),

        (
            "Visualizations",
            project["visualizations"]
        )
    ])

# ==========================================
# PAGE 2. ACADEMIC PERFORMANCE
# ==========================================

elif page == "Academic Performance":

    header(

        "Academic Performance",

        "Explore relationships between study habits "
        "and simulated academic outcomes."
    )

    metric_row([

        (
            "High GPA",
            percentage(filtered["high_gpa"])
        ),

        (
            "Low GPA",
            percentage(filtered["low_gpa"])
        ),

        (
            "High Attendance",
            percentage(filtered["high_attendance"])
        ),

        (
            "Academic Satisfaction",
            f"{filtered['academic_satisfaction'].mean():.2f}/5"
        )
    ])

    left, right = st.columns(2)

    with left:

        rate_chart(

            filtered,

            "study_hours",

            "high_gpa",

            "Study Hours and High GPA",

            STUDY_ORDER,

            DARK
        )

    with right:

        rate_chart(

            filtered,

            "attendance",

            "high_gpa",

            "Attendance and High GPA",

            ATTENDANCE_ORDER
        )

    left, right = st.columns(2)

    with left:

        rate_chart(

            filtered,

            "study_year",

            "high_gpa",

            "High GPA by Study Year",

            YEAR_ORDER
        )

    with right:

        rate_chart(

            filtered,

            "deadline_completion",

            "high_gpa",

            "Deadline Completion and GPA",

            FREQUENCY_ORDER
        )

    section("Faculty and Study Year Comparison")

    matrix = filtered.pivot_table(

        index="faculty",

        columns="study_year",

        values="high_gpa",

        aggfunc="mean"
    ) * 100

    matrix = matrix.reindex(
        columns=YEAR_ORDER
    )

    fig = px.imshow(

        matrix,

        text_auto=".1f",

        color_continuous_scale=[
            LEMON,
            GREEN,
            DARK
        ],

        zmin=0,

        zmax=100,

        aspect="auto",

        title="High GPA Rate (%)"
    )

    chart(fig, height=400)

# ==========================================
# PAGE 3. STUDY HABITS & WELLBEING
# ==========================================

elif page == "Study Habits & Wellbeing":

    header(

        "Study Habits & Wellbeing",

        "Analyze academic workload, stress, "
        "sleep and employment scenarios."
    )

    metric_row([

        (
            "High Stress",
            percentage(filtered["high_stress"])
        ),

        (
            "High Workload",
            percentage(filtered["high_workload"])
        ),

        (
            "Employment Rate",
            percentage(filtered["employed"])
        ),

        (
            "7–8 Hours of Sleep",
            percentage(filtered["sleep_7_to_8_hours"])
        )
    ])

    left, right = st.columns(2)

    with left:

        rate_chart(

            filtered,

            "workload_difficulty",

            "high_stress",

            "Workload and Academic Stress",

            color=SIENNA
        )

    with right:

        rate_chart(

            filtered,

            "academic_stress",

            "high_gpa",

            "Academic Stress and High GPA",

            FREQUENCY_ORDER
        )

    left, right = st.columns(2)

    with left:

        count_chart(

            filtered,

            "sleep_hours",

            "Sleep Duration Distribution",

            [
                "Below 5",
                "5–6",
                "7–8",
                "9+"
            ]
        )

    with right:

        rate_chart(

            filtered,

            "employment_hours",

            "high_gpa",

            "Employment Hours and GPA",

            [
                "0",
                "1–10",
                "11–20",
                "21–30",
                "31+"
            ]
        )

    section("Academic Workload Comparison")

    result = (

        filtered.groupby(
            "workload_difficulty"
        )[["high_gpa", "high_stress"]]

        .mean()

        .mul(100)

        .reset_index()
    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=result["workload_difficulty"],

            y=result["high_gpa"],

            mode="lines+markers",

            name="High GPA",

            line=dict(
                color=DARK,
                width=3
            )
        )
    )

    fig.add_trace(

        go.Scatter(

            x=result["workload_difficulty"],

            y=result["high_stress"],

            mode="lines+markers",

            name="High Stress",

            line=dict(
                color=SIENNA,
                width=3
            )
        )
    )

    fig.update_layout(

        title="Workload, GPA and Academic Stress",

        xaxis_title="Workload difficulty",

        yaxis_title="Percentage"
    )

    fig.update_yaxes(
        range=[0, 105],
        ticksuffix="%"
    )

    chart(fig)

# ==========================================
# PAGE 4. AI & UNIVERSITY EXPERIENCE
# ==========================================

elif page == "AI & University Experience":

    header(

        "AI & University Experience",

        "Explore technology usage, educational "
        "resources and academic support."
    )

    helpfulness = filtered[
        "ai_helpfulness_score"
    ].mean()

    metric_row([

        (
            "AI Usage Rate",
            percentage(filtered["ai_user"])
        ),

        (
            "Frequent AI Usage",
            percentage(filtered["frequent_ai_usage"])
        ),

        (
            "AI Helpfulness",
            (
                f"{helpfulness:.2f}/5"
                if pd.notna(helpfulness)
                else "N/A"
            )
        ),

        (
            "Academic Support",
            f"{filtered['academic_support'].mean():.2f}/5"
        )
    ])

    left, right = st.columns(2)

    with left:

        count_chart(

            filtered,

            "ai_frequency",

            "AI Usage Frequency",

            USAGE_ORDER
        )

    with right:

        purpose_columns = {

            "ai_understanding":
                "Understanding topics",

            "ai_coding":
                "Coding",

            "ai_writing":
                "Writing",

            "ai_exam_preparation":
                "Exam preparation",

            "ai_research":
                "Research"
        }

        purposes = pd.DataFrame({

            "purpose": list(
                purpose_columns.values()
            ),

            "records": [
                int(filtered[column].sum())
                for column in purpose_columns
            ]
        }).sort_values("records")

        fig = px.bar(

            purposes,

            x="records",

            y="purpose",

            orientation="h",

            text="records",

            title="AI Usage Purposes",

            color_discrete_sequence=[DARK]
        )

        chart(fig)

    left, right = st.columns(2)

    with left:

        challenge_columns = {

            "challenge_time_management":
                "Time management",

            "challenge_difficult_subjects":
                "Difficult subjects",

            "challenge_workload":
                "Workload",

            "challenge_motivation":
                "Motivation",

            "challenge_language":
                "Language barriers",

            "challenge_resources":
                "Limited resources"
        }

        challenges = pd.DataFrame({

            "challenge": list(
                challenge_columns.values()
            ),

            "records": [
                int(filtered[column].sum())
                for column in challenge_columns
            ]
        }).sort_values("records")

        fig = px.bar(

            challenges,

            x="records",

            y="challenge",

            orientation="h",

            text="records",

            title="Academic Challenges",

            color_discrete_sequence=[GOLD]
        )

        chart(fig)

    with right:

        result = (

            filtered.groupby(
                "academic_support"
            )["university_satisfaction"]

            .mean()

            .reset_index()
        )

        fig = px.line(

            result,

            x="academic_support",

            y="university_satisfaction",

            markers=True,

            title="Support and Satisfaction",

            color_discrete_sequence=[DARK]
        )

        fig.update_yaxes(range=[1, 5.2])

        chart(fig)

    section("Improvement Suggestions")

    improvements = filtered[
        filtered["improvements_provided"] == 1
        ]

    if not improvements.empty:

        result = distribution(
            improvements,
            "improvements"
        )

        fig = px.bar(

            result.sort_values("records"),

            x="records",

            y="improvements",

            orientation="h",

            text="records",

            color_discrete_sequence=[GREEN]
        )

        chart(fig)

    else:

        st.info(
            "No improvement suggestions "
            "in the selected records."
        )

# ==========================================
# PAGE 5. STATISTICAL ANALYSIS
# ==========================================

elif page == "Statistical Analysis":

    header(

        "Statistical Analysis",

        "Hypothesis testing, ordinal regression "
        "and statistical relationships."
    )

    st.caption(
        "Statistical results use the full dataset "
        "and are not affected by sidebar filters."
    )

    summary = load_csv(
        "statistical_analysis_summary.csv"
    ).iloc[0]

    correlations = load_csv(
        "spearman_correlations.csv"
    )

    hypotheses = load_csv(
        "hypothesis_testing_results.csv"
    )

    regression = load_csv(
        "ordinal_logistic_regression.csv"
    )

    metric_row([

        (
            "Statistical Tests",
            int(summary["total_tests_corrected"])
        ),

        (
            "Significant After FDR",
            int(summary["significant_after_correction"])
        ),

        (
            "Regression Predictors",
            int(summary["regression_predictors"])
        ),

        (
            "Significant Predictors",
            int(summary["significant_regression_predictors"])
        )
    ])

    section("Spearman Correlations")

    correlations = correlations.sort_values(
        "spearman_rho"
    )

    fig = go.Figure(

        go.Bar(

            x=correlations["spearman_rho"],

            y=correlations["label"],

            orientation="h",

            text=[
                f"{value:.3f}"
                for value
                in correlations["spearman_rho"]
            ],

            textposition="outside",

            marker_color=[

                DARK if value >= 0 else SIENNA

                for value
                in correlations["spearman_rho"]
            ]
        )
    )

    fig.update_layout(

        title="Factors Associated with GPA",

        xaxis_title="Spearman correlation"
    )

    fig.update_xaxes(range=[-1, 1])

    chart(fig, height=550)

    section("Correlation Heatmap")

    matrix = pd.read_csv(

        DATA / "spearman_correlation_matrix.csv",

        index_col=0
    )

    fig = px.imshow(

        matrix,

        text_auto=".2f",

        color_continuous_scale=[
            GOLD,
            WHITE,
            DARK
        ],

        zmin=-1,

        zmax=1,

        aspect="auto"
    )

    chart(fig, height=650)

    section("Ordinal Logistic Regression")

    regression = regression.sort_values(
        "odds_ratio"
    )

    fig = go.Figure(

        go.Scatter(

            x=regression["odds_ratio"],

            y=regression["variable"],

            mode="markers",

            marker=dict(
                size=12,
                color=DARK
            ),

            error_x=dict(

                type="data",

                symmetric=False,

                array=(
                        regression["odds_ratio_upper"]
                        - regression["odds_ratio"]
                ),

                arrayminus=(
                        regression["odds_ratio"]
                        - regression["odds_ratio_lower"]
                )
            )
        )
    )

    fig.add_vline(

        x=1,

        line_dash="dash",

        line_color=GOLD
    )

    fig.update_xaxes(

        type="log",

        title="Odds ratio"
    )

    chart(fig, height=420)

    section("Hypothesis Testing Results")

    st.dataframe(

        hypotheses,

        use_container_width=True,

        hide_index=True
    )

    st.info(

        "Statistical relationships are generated "
        "within simulated data. They cannot establish "
        "real-world associations or causality. "
        "The proportional odds assumption was "
        "not independently tested."
    )

# ==========================================
# PAGE 6. MACHINE LEARNING
# ==========================================

elif page == "Machine Learning":

    header(

        "Machine Learning",

        "Model comparison, evaluation and "
        "classification performance."
    )

    st.caption(
        "ML results are fixed evaluation results. "
        "Sidebar filters do not change them."
    )

    evaluation = load_json(
        "model_evaluation_summary.json"
    )

    metadata = load_json(
        "model_metadata.json"
    )

    comparison = load_csv(
        "model_comparison.csv"
    )

    metrics = evaluation["optimized_metrics"]

    section(

        "Selected Model",

        evaluation["model"]
        .replace("_", " ")
        .title()
    )

    metric_row([

        (
            "Test ROC-AUC",
            f"{metrics['roc_auc']:.3f}"
        ),

        (
            "Average Precision",
            f"{metrics['average_precision']:.3f}"
        ),

        (
            "Recall",
            f"{metrics['recall']:.1%}"
        ),

        (
            "F2-score",
            f"{metrics['f2_score']:.3f}"
        )
    ])

    comparison = comparison.sort_values(
        "cv_average_precision"
    )

    comparison["experiment"] = (

            comparison["model"]
            .str.replace("_", " ")
            .str.title()

            + " ("

            + comparison["feature_set"]

            + ")"
    )

    fig = px.bar(

        comparison,

        x="cv_average_precision",

        y="experiment",

        orientation="h",

        title="Cross-Validation Model Comparison",

        color_discrete_sequence=[GREEN]
    )

    chart(fig, height=500)

    left, right = st.columns(2)

    with left:

        matrix = [

            [
                metrics["true_negatives"],
                metrics["false_positives"]
            ],

            [
                metrics["false_negatives"],
                metrics["true_positives"]
            ]
        ]

        fig = px.imshow(

            matrix,

            text_auto=True,

            x=[
                "Predicted 0",
                "Predicted 1"
            ],

            y=[
                "Actual 0",
                "Actual 1"
            ],

            color_continuous_scale=[
                WHITE,
                GREEN,
                DARK
            ],

            title="Confusion Matrix"
        )

        chart(fig)

    with right:

        importance = load_csv(
            "feature_importance.csv"
        )

        importance = (
            importance.head(10)
            .sort_values("importance_mean")
        )

        fig = px.bar(

            importance,

            x="importance_mean",

            y="feature",

            orientation="h",

            title="Permutation Feature Importance",

            color_discrete_sequence=[DARK]
        )

        chart(fig)

    section("Default vs Optimized Threshold")

    threshold_metrics = load_csv(
        "test_evaluation_metrics.csv"
    )

    selected_metrics = [

        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score"
    ]

    melted = threshold_metrics.melt(

        id_vars=["configuration"],

        value_vars=selected_metrics,

        var_name="metric",

        value_name="score"
    )

    fig = px.bar(

        melted,

        x="metric",

        y="score",

        color="configuration",

        barmode="group",

        color_discrete_sequence=[
            GREEN,
            DARK
        ]
    )

    chart(fig)

    section("Model Evaluation Details")

    st.dataframe(

        threshold_metrics,

        use_container_width=True,

        hide_index=True
    )

    section("Bootstrap Confidence Intervals")

    st.dataframe(

        load_csv(
            "bootstrap_confidence_intervals.csv"
        ),

        use_container_width=True,

        hide_index=True
    )

    st.warning(

        "The model was evaluated on only "
        f"{evaluation['testing_records']} synthetic "
        "test records, including "
        f"{evaluation['positive_test_records']} "
        "positive records. Performance does not "
        "establish real-world predictive validity."
    )

# ==========================================
# PAGE 7. SCENARIO SIMULATOR
# ==========================================

elif page == "Scenario Simulator":

    header(

        "Scenario Simulator",

        "Explore model behavior using fictional "
        "academic profiles."
    )

    st.info(

        "Enter a fictional scenario only. "
        "The output is not a real student's "
        "academic risk assessment."
    )

    artifact = load_model()

    options = load_json(
        "scenario_options.json"
    )

    values = {}

    with st.form("scenario_form"):

        left, right = st.columns(2)

        with left:

            section("Academic Habits")

            option_fields = [

                (
                    "study_year_code",
                    "Study year"
                ),

                (
                    "study_hours_code",
                    "Weekly independent study"
                ),

                (
                    "attendance_code",
                    "Class attendance"
                ),

                (
                    "deadline_completion_code",
                    "Deadline completion"
                ),

                (
                    "sleep_hours_code",
                    "Daily sleep"
                ),

                (
                    "employment_hours_code",
                    "Weekly employment"
                ),

                (
                    "academic_stress_code",
                    "Academic stress"
                )
            ]

            for field, label in option_fields:

                choices = options[field]

                selected = st.selectbox(

                    label,

                    list(choices.keys()),

                    key=field
                )

                values[field] = choices[selected]

        with right:

            section("Resources & Environment")

            for field, label in [

                (
                        "ai_frequency_code",
                        "AI usage"
                ),

                (
                        "online_resources_code",
                        "Online resources"
                ),

                (
                        "library_usage_code",
                        "Library usage"
                )
            ]:

                choices = options[field]

                selected = st.selectbox(

                    label,

                    list(choices.keys()),

                    key=field
                )

                values[field] = choices[selected]

            for field, label in [

                (
                        "time_management",
                        "Time management"
                ),

                (
                        "workload_difficulty",
                        "Workload difficulty"
                ),

                (
                        "study_environment",
                        "Study environment"
                ),

                (
                        "academic_support",
                        "Academic support"
                )
            ]:

                values[field] = st.slider(

                    label,

                    min_value=1,

                    max_value=5,

                    value=3,

                    key=field
                )

        submitted = st.form_submit_button(

            "Run Scenario Simulation",

            use_container_width=True
        )

    if submitted:

        values["study_engagement_score"] = round(

            (

                    values["study_hours_code"] / 4

                    + values["attendance_code"] / 4

                    + values["deadline_completion_code"] / 4

                    + (values["time_management"] - 1) / 4

            ) / 4 * 100,

            2
        )

        values["academic_pressure_score"] = round(

            (

                    (values["workload_difficulty"] - 1) / 4

                    + values["academic_stress_code"] / 4

                    + values["employment_hours_code"] / 4

            ) / 3 * 100,

            2
        )

        values["resource_engagement_score"] = round(

            (

                    values["online_resources_code"] / 4

                    + values["library_usage_code"] / 4

                    + values["ai_frequency_code"] / 4

            ) / 3 * 100,

            2
        )

        values["support_environment_score"] = round(

            (

                    (values["academic_support"] - 1) / 4

                    + (values["study_environment"] - 1) / 4

            ) / 2 * 100,

            2
        )

        input_data = pd.DataFrame(

            [values]

        )[artifact["features"]].astype(float)

        probability = float(

            artifact["model"].predict_proba(
                input_data
            )[0, 1]
        )

        threshold = float(
            artifact["threshold"]
        )

        predicted_class = int(
            probability >= threshold
        )

        section("Simulation Results")

        metric_row([

            (
                "Model Class-1 Score",
                f"{probability:.1%}"
            ),

            (
                "Classification Threshold",
                f"{threshold:.1%}"
            ),

            (
                "Predicted Scenario",
                f"Class {predicted_class}"
            )
        ])

        fig = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=probability * 100,

                number={
                    "suffix": "%"
                },

                title={
                    "text": "Simulated Model Score"
                },

                gauge={

                    "axis": {
                        "range": [0, 100]
                    },

                    "bar": {
                        "color": DARK
                    },

                    "steps": [

                        {
                            "range": [
                                0,
                                threshold * 100
                            ],

                            "color": "#DDE9D8"
                        },

                        {
                            "range": [
                                threshold * 100,
                                100
                            ],

                            "color": "#F0D3BE"
                        }
                    ],

                    "threshold": {

                        "line": {
                            "color": GOLD,
                            "width": 4
                        },

                        "value": threshold * 100
                    }
                }
            )
        )

        chart(fig)

        metric_row([

            (
                "Study Engagement",
                values["study_engagement_score"]
            ),

            (
                "Academic Pressure",
                values["academic_pressure_score"]
            ),

            (
                "Resource Engagement",
                values["resource_engagement_score"]
            ),

            (
                "Support Environment",
                values["support_environment_score"]
            )
        ])

        st.warning(

            "This score reflects the behavior of "
            "a model trained on synthetic data. "
            "It is not a calibrated real-world risk "
            "probability or an educational diagnosis."
        )

# ==========================================
# PAGE 8. ABOUT THE PROJECT
# ==========================================

elif page == "About the Project":

    header(

        "About the Project",

        "Methodology, technologies and "
        "project documentation."
    )

    st.markdown("""
    ### Project Objective

    SDU Student Success Analytics is an
    independent educational analytics
    portfolio project designed to demonstrate
    how data analytics and machine learning
    can support academic decision-making
    workflows.

    The system combines descriptive analytics,
    statistical testing, SQL analysis,
    interactive visualization and predictive
    modeling within a single application.
    """)

    metric_row([

        (
            "Synthetic Records",
            project["total_records"]
        ),

        (
            "Cleaned Columns",
            project["cleaned_columns"]
        ),

        (
            "SQL Queries",
            project["sql_queries"]
        ),

        (
            "Visualizations",
            project["visualizations"]
        )
    ])

    section("Project Methodology")

    st.markdown("""
    1. Survey and research design
    2. Synthetic data generation
    3. Data inspection and preprocessing
    4. SQLite database development
    5. Advanced SQL analysis
    6. Exploratory data analysis
    7. Statistical hypothesis testing
    8. Feature engineering
    9. Machine learning and evaluation
    10. Dashboard and application development
    """)

    section("Technologies")

    st.markdown(

        " · ".join(
            project["technologies"]
        )
    )

    section("Methodological Limitations")

    for limitation in project["limitations"]:

        st.markdown(f"- {limitation}")

    section("Developer")

    st.markdown("""
    **Aldiyar Nassyrov**

    Computer Science Student

    Independent Data Analytics Portfolio Project

    SDU University, Kazakhstan
    """)

    st.link_button(

        "GitHub Profile",

        "https://github.com/a1diyarchik"
    )

    st.link_button(

        "Portfolio Website",

        "https://a1diyarchik.github.io/"
    )

    section("Demonstration Dataset")

    st.download_button(

        "Download Synthetic Dataset",

        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),

        file_name="synthetic_student_records.csv",

        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown(
    """
<div class="footer">
<p style="font-size: 14px; font-weight: 600; margin-bottom: 6px;">
SDU Student Success Analytics | Developed by Aldiyar Nassyrov
</p>
<p style="font-size: 12px; margin: 0;">
Independent Portfolio Project · Synthetic Demonstration Data · Not Official SDU Statistics
</p>
</div>
""",
    unsafe_allow_html=True
)