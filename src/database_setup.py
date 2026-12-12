
from pathlib import Path
import sqlite3
import pandas as pd

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
        ROOT / "data" / "processed"
        / "clean_student_data.csv"
)

DB_PATH = (
        ROOT / "data" / "student_analytics.db"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("SQLITE DATABASE SETUP")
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
print(f"Columns: {len(df.columns)}")

# ==========================================
# 2. CREATE DATABASE
# ==========================================

print("\n2. CREATING DATABASE")

conn = sqlite3.connect(DB_PATH)

try:

    # ======================================
    # 3. CREATE MAIN TABLE
    # ======================================

    df.to_sql(
        "student_records",
        conn,
        if_exists="replace",
        index=False
    )

    print("\n3. MAIN TABLE CREATED")
    print("Table: student_records")

    # ======================================
    # 4. CREATE INDEXES
    # ======================================

    print("\n4. CREATING INDEXES")

    conn.executescript("""
                       CREATE UNIQUE INDEX IF NOT EXISTS
                           idx_student_id
                           ON student_records(synthetic_id);

                       CREATE INDEX IF NOT EXISTS
                           idx_faculty
                           ON student_records(faculty);

                       CREATE INDEX IF NOT EXISTS
                           idx_study_year
                           ON student_records(study_year_code);

                       CREATE INDEX IF NOT EXISTS
                           idx_gpa
                           ON student_records(gpa_category);

                       CREATE INDEX IF NOT EXISTS
                           idx_attendance
                           ON student_records(attendance_code);

                       CREATE INDEX IF NOT EXISTS
                           idx_ai_usage
                           ON student_records(ai_frequency_code);
                       """)

    print("Indexes created: 6")

    # ======================================
    # 5. CREATE ANALYTICAL VIEWS
    # ======================================

    print("\n5. CREATING ANALYTICAL VIEWS")

    conn.executescript("""
                       DROP VIEW IF EXISTS vw_academic_overview;

                       CREATE VIEW vw_academic_overview AS
                       SELECT
                           COUNT(*) AS total_records,
                           SUM(high_gpa) AS high_gpa_count,
                           SUM(low_gpa) AS low_gpa_count,
                           ROUND(AVG(high_gpa) * 100, 2)
                               AS high_gpa_rate,
                           ROUND(AVG(low_gpa) * 100, 2)
                               AS low_gpa_rate,
                           ROUND(AVG(high_attendance) * 100, 2)
                               AS high_attendance_rate,
                           ROUND(AVG(employed) * 100, 2)
                               AS employment_rate,
                           ROUND(AVG(frequent_ai_usage) * 100, 2)
                               AS frequent_ai_usage_rate,
                           ROUND(AVG(high_stress) * 100, 2)
                               AS high_stress_rate,
                           ROUND(AVG(academic_satisfaction), 2)
                               AS avg_academic_satisfaction,
                           ROUND(AVG(university_satisfaction), 2)
                               AS avg_university_satisfaction
                       FROM student_records;


                       DROP VIEW IF EXISTS vw_faculty_performance;

                       CREATE VIEW vw_faculty_performance AS
                       SELECT
                           faculty,
                           COUNT(*) AS total_records,
                           SUM(high_gpa) AS high_gpa_count,
                           ROUND(AVG(high_gpa) * 100, 2)
                               AS high_gpa_rate,
                           ROUND(AVG(low_gpa) * 100, 2)
                               AS low_gpa_rate,
                           ROUND(AVG(high_attendance) * 100, 2)
                               AS attendance_rate,
                           ROUND(AVG(academic_satisfaction), 2)
                               AS academic_satisfaction,
                           ROUND(AVG(academic_support), 2)
                               AS academic_support,
                           ROUND(AVG(high_stress) * 100, 2)
                               AS high_stress_rate
                       FROM student_records
                       GROUP BY faculty;


                       DROP VIEW IF EXISTS vw_study_year_performance;

                       CREATE VIEW vw_study_year_performance AS
                       SELECT
                           study_year,
                           study_year_code,
                           COUNT(*) AS total_records,
                           ROUND(AVG(high_gpa) * 100, 2)
                                    AS high_gpa_rate,
                           ROUND(AVG(low_gpa) * 100, 2)
                                    AS low_gpa_rate,
                           ROUND(AVG(high_attendance) * 100, 2)
                                    AS attendance_rate,
                           ROUND(AVG(high_stress) * 100, 2)
                                    AS high_stress_rate,
                           ROUND(AVG(workload_difficulty), 2)
                                    AS avg_workload,
                           ROUND(AVG(university_satisfaction), 2)
                                    AS university_satisfaction
                       FROM student_records
                       GROUP BY study_year, study_year_code;


                       DROP VIEW IF EXISTS vw_ai_usage;

                       CREATE VIEW vw_ai_usage AS
                       SELECT
                           ai_frequency,
                           ai_frequency_code,
                           COUNT(*) AS total_records,
                           ROUND(AVG(high_gpa) * 100, 2)
                                    AS high_gpa_rate,
                           ROUND(AVG(ai_helpfulness_score), 2)
                                    AS avg_ai_helpfulness,
                           ROUND(AVG(academic_satisfaction), 2)
                                    AS academic_satisfaction
                       FROM student_records
                       GROUP BY ai_frequency, ai_frequency_code;


                       DROP VIEW IF EXISTS vw_academic_challenges;

                       CREATE VIEW vw_academic_challenges AS

                       SELECT 'Time management' AS challenge,
                              SUM(challenge_time_management) AS frequency
                       FROM student_records

                       UNION ALL

                       SELECT 'Difficult subjects',
                              SUM(challenge_difficult_subjects)
                       FROM student_records

                       UNION ALL

                       SELECT 'Workload',
                              SUM(challenge_workload)
                       FROM student_records

                       UNION ALL

                       SELECT 'Motivation',
                              SUM(challenge_motivation)
                       FROM student_records

                       UNION ALL

                       SELECT 'Language barriers',
                              SUM(challenge_language)
                       FROM student_records

                       UNION ALL

                       SELECT 'Limited resources',
                              SUM(challenge_resources)
                       FROM student_records;
                       """)

    print("Analytical views created: 5")

    # ======================================
    # 6. VALIDATE DATABASE
    # ======================================

    print("\n6. DATABASE VALIDATION")

    record_count = conn.execute("""
                                SELECT COUNT(*)
                                FROM student_records
                                """).fetchone()[0]

    unique_ids = conn.execute("""
                              SELECT COUNT(DISTINCT synthetic_id)
                              FROM student_records
                              """).fetchone()[0]

    synthetic_count = conn.execute("""
                                   SELECT COUNT(*)
                                   FROM student_records
                                   WHERE data_source = 'synthetic'
                                   """).fetchone()[0]

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    checks = {
        "Record count matches CSV":
            record_count == len(df),

        "Unique record identifiers":
            unique_ids == record_count,

        "Synthetic source preserved":
            synthetic_count == record_count,

        "Database integrity":
            integrity == "ok"
    }

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{name}: {status}")

    if not all(checks.values()):
        raise ValueError(
            "Database validation failed."
        )

    # ======================================
    # 7. EXPORT DATABASE SCHEMA
    # ======================================

    print("\n7. EXPORTING DATABASE SCHEMA")

    schema = pd.read_sql_query("""
        PRAGMA table_info(student_records)
    """, conn)

    schema.to_csv(
        REPORT_DIR / "database_schema.csv",
        index=False
    )

    objects = pd.read_sql_query("""
                                SELECT
                                    type,
                                    name,
                                    tbl_name,
                                    sql
                                FROM sqlite_master
                                WHERE name NOT LIKE 'sqlite_%'
                                ORDER BY type, name
                                """, conn)

    objects.to_csv(
        REPORT_DIR / "database_objects.csv",
        index=False
    )

    # ======================================
    # 8. DISPLAY DATABASE OVERVIEW
    # ======================================

    print("\n8. ACADEMIC OVERVIEW")

    overview = pd.read_sql_query("""
                                 SELECT *
                                 FROM vw_academic_overview
                                 """, conn)

    print(overview.transpose().to_string())

    print("\n9. FACULTY PERFORMANCE")

    faculty = pd.read_sql_query("""
                                SELECT *
                                FROM vw_faculty_performance
                                ORDER BY high_gpa_rate DESC
                                """, conn)

    print(faculty.to_string(index=False))

    conn.commit()

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("DATABASE SETUP SUMMARY")
    print("=" * 65)

    print(f"Records: {record_count}")
    print(f"Columns: {len(df.columns)}")
    print("Main tables: 1")
    print("Analytical views: 5")
    print("Indexes: 6")

    print(
        f"Quality checks: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        f"Database size: "
        f"{DB_PATH.stat().st_size / 1024:.2f} KB"
    )

    print(f"\nDatabase saved to:\n{DB_PATH}")

    print("\nDATABASE SETUP COMPLETED SUCCESSFULLY")
    print("=" * 65)

finally:

    conn.close()
