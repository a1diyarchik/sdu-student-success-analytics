
"""
SDU Academic Decision Support System
Synthetic Student Dataset Generator

This dataset contains simulated records for
educational analytics and system development.
"""

import csv
import random
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

rng = random.Random(42)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
        ROOT
        / "data"
        / "raw"
        / "synthetic_student_responses.csv"
)

# ==========================================
# DATASET COLUMNS
# ==========================================

HEADERS = [
    "synthetic_id",
    "data_source",
    "faculty",
    "study_year",
    "gpa_range",
    "academic_satisfaction",
    "study_hours",
    "attendance",
    "deadline_completion",
    "time_management",
    "workload_difficulty",
    "sleep_hours",
    "employment_hours",
    "academic_stress",
    "study_environment",
    "ai_frequency",
    "ai_purposes",
    "ai_helpfulness",
    "online_resources",
    "library_usage",
    "academic_support",
    "academic_challenges",
    "university_satisfaction",
    "improvements"
]

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def pick(values):
    return rng.choice(values)


def scale(value):
    return max(1, min(5, round(value)))


# ==========================================
# DATA GENERATION
# ==========================================

def generate(n=300):

    rows = []

    freq = [
        "Never",
        "Rarely",
        "Sometimes",
        "Often",
        "Always"
    ]

    usage = [
        "Never",
        "Rarely",
        "Sometimes",
        "Often",
        "Daily"
    ]

    faculties = [
        "Engineering and Natural Sciences (scenario)",
        "Business (scenario)",
        "Education and Humanities (scenario)",
        "Law and Social Sciences (scenario)"
    ]

    gpa_ranges = [
        "Below 2.00",
        "2.00–2.49",
        "2.50–2.99",
        "3.00–3.49",
        "3.50–4.00"
    ]

    study_ranges = [
        "0–5",
        "6–10",
        "11–15",
        "16–20",
        "21+"
    ]

    attendance_ranges = [
        "Below 50%",
        "50–69%",
        "70–84%",
        "85–94%",
        "95–100%"
    ]

    sleep_ranges = [
        "Below 5",
        "5–6",
        "7–8",
        "9+"
    ]

    employment_ranges = [
        "0",
        "1–10",
        "11–20",
        "21–30",
        "31+"
    ]

    ai_options = [
        "Understanding topics",
        "Coding",
        "Writing",
        "Exam preparation",
        "Research"
    ]

    challenge_options = [
        "Time management",
        "Difficult subjects",
        "Workload",
        "Motivation",
        "Language barriers",
        "Limited resources"
    ]

    improvement_options = [
        "More tutoring sessions",
        "Flexible consultation hours",
        "More practice materials",
        "Quiet study spaces",
        "Clearer assignment schedules",
        ""
    ]

    for i in range(n):

        # Academic and lifestyle variables

        study = rng.randrange(5)

        attendance = rng.choices(
            range(5),
            weights=[3, 8, 22, 35, 32]
        )[0]

        workload = rng.randint(1, 5)

        sleep = rng.randrange(4)

        employment = rng.choices(
            range(5),
            weights=[45, 20, 17, 12, 6]
        )[0]

        # Simulated GPA category
        # Relationships are assumptions, not research findings.

        gpa = max(
            0,
            min(
                4,
                round(
                    2.2
                    + 0.22 * (attendance - 2)
                    + 0.18 * (study - 2)
                    - 0.15 * (workload - 3)
                    + rng.gauss(0, 0.95)
                )
            )
        )

        ai = rng.randrange(5)

        support = rng.randint(1, 5)

        # ==========================================
        # CREATE STUDENT RECORD
        # ==========================================

        row = [

            # Record information

            f"SIM-{i + 1:03d}",
            "synthetic",

            # Academic information

            pick(faculties),

            pick([
                "1st",
                "2nd",
                "3rd",
                "4th"
            ]),

            gpa_ranges[gpa],

            scale(
                gpa + 1 + rng.gauss(0, 1)
            ),

            # Study habits

            study_ranges[study],

            attendance_ranges[attendance],

            freq[
                scale(
                    2 + study * 0.5
                    + rng.gauss(0, 1)
                ) - 1
                ],

            scale(
                2 + study * 0.5
                + rng.gauss(0, 1)
            ),

            workload,

            # Lifestyle

            sleep_ranges[sleep],

            employment_ranges[employment],

            freq[
                scale(
                    workload + rng.gauss(0, 1)
                ) - 1
                ],

            rng.randint(1, 5),

            # Technology and AI

            usage[ai],

            (
                "I do not use AI"
                if ai == 0
                else "; ".join(
                    rng.sample(
                        ai_options,
                        rng.randint(1, 3)
                    )
                )
            ),

            (
                "Not applicable"
                if ai == 0
                else rng.randint(1, 5)
            ),

            pick(usage),

            # University experience

            pick(usage),

            support,

            "; ".join(
                rng.sample(
                    challenge_options,
                    rng.randint(1, 3)
                )
            ),

            scale(
                support + rng.gauss(0, 1)
            ),

            pick(improvement_options)
        ]

        rows.append(row)

    return rows


# ==========================================
# SAVE DATASET
# ==========================================

if __name__ == "__main__":

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = generate(300)

    # Validate dataset structure

    assert len(rows) == 300

    assert all(
        len(row) == len(HEADERS)
        for row in rows
    )

    assert len({
        row[0] for row in rows
    }) == 300

    # Save CSV file

    with OUTPUT.open(
            "w",
            encoding="utf-8-sig",
            newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(HEADERS)

        writer.writerows(rows)

    # Print results

    print("=" * 65)
    print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
    print("SYNTHETIC DATASET GENERATION")
    print("=" * 65)

    print("\nDataset generated successfully!")

    print(f"Rows: {len(rows)}")
    print(f"Columns: {len(HEADERS)}")
    print("Random seed: 42")
    print("Data source: Synthetic")

    print(f"\nSaved to:\n{OUTPUT}")

    print("\n" + "=" * 65)
    print("DATA GENERATION COMPLETED")
    print("=" * 65)
