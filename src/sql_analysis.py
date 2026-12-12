
from pathlib import Path
import sqlite3
import time
import pandas as pd

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "data" / "student_analytics.db"

SQL_PATH = ROOT / "sql" / "analysis.sql"

OUTPUT_DIR = ROOT / "reports" / "sql_analysis"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# QUERY NAMES
# ==========================================

QUERY_NAMES = [
    "executive_overview",
    "faculty_distribution",
    "study_year_distribution",
    "gpa_distribution",
    "faculty_performance",
    "study_year_performance",
    "attendance_performance",
    "study_hours_performance",
    "employment_performance",
    "employment_hours_analysis",
    "sleep_duration_analysis",
    "workload_analysis",
    "academic_stress_analysis",
    "time_management_analysis",
    "ai_usage_frequency",
    "ai_users_comparison",
    "ai_usage_purposes",
    "academic_challenges",
    "library_usage_analysis",
    "academic_support_analysis",
    "improvement_suggestions",
    "faculty_ranking",
    "faculty_overall_comparison",
    "study_habits_segmentation",
    "faculty_year_comparison"
]

# ==========================================
# VALIDATE INPUT FILES
# ==========================================

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"Database not found: {DB_PATH}"
    )

if not SQL_PATH.exists():
    raise FileNotFoundError(
        f"SQL file not found: {SQL_PATH}"
    )

print("=" * 65)
print("SDU ACADEMIC DECISION SUPPORT SYSTEM")
print("ADVANCED SQL ANALYSIS")
print("DATA SOURCE: SYNTHETIC")
print("=" * 65)

# ==========================================
# READ SQL QUERIES
# ==========================================

sql_text = SQL_PATH.read_text(
    encoding="utf-8-sig"
)

queries = []
buffer = ""

for line in sql_text.splitlines():

    if line.strip().startswith("--"):
        continue

    buffer += line + "\n"

    if sqlite3.complete_statement(buffer):

        query = buffer.strip()

        if query:
            queries.append(query)

        buffer = ""

if buffer.strip():
    raise ValueError(
        "Incomplete SQL statement at end of file."
    )

if len(queries) != len(QUERY_NAMES):
    raise ValueError(
        f"Expected {len(QUERY_NAMES)} queries, "
        f"found {len(queries)}."
    )

print(f"\nSQL queries loaded: {len(queries)}")

# ==========================================
# EXECUTE QUERIES
# ==========================================

conn = sqlite3.connect(DB_PATH)

execution_results = []
successful = 0
failed = 0

total_start = time.perf_counter()

try:

    conn.execute("PRAGMA query_only = ON")

    sources = conn.execute("""
                           SELECT DISTINCT data_source
                           FROM student_records
                           """).fetchall()

    if sources != [("synthetic",)]:
        raise ValueError(
            "Unexpected database source."
        )

    for index, (query, name) in enumerate(
            zip(queries, QUERY_NAMES),
            start=1
    ):

        print("\n" + "-" * 65)

        print(
            f"QUERY {index:02d}: "
            f"{name.upper()}"
        )

        print("-" * 65)

        start = time.perf_counter()

        output_path = (
                OUTPUT_DIR
                / f"{index:02d}_{name}.csv"
        )

        try:

            result = pd.read_sql_query(
                query,
                conn
            )

            execution_time = (
                    time.perf_counter() - start
            )

            result.to_csv(
                output_path,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                result.to_string(index=False)
            )

            print(f"\nRows returned: {len(result)}")

            print(
                f"Execution time: "
                f"{execution_time:.4f} seconds"
            )

            print("Status: PASSED")

            successful += 1

            execution_results.append({
                "query_id": index,
                "query_name": name,
                "status": "PASSED",
                "rows_returned": len(result),
                "columns_returned": len(result.columns),
                "execution_time_seconds": round(
                    execution_time, 6
                ),
                "output_file": output_path.name,
                "data_source": "synthetic"
            })

        except Exception as error:

            failed += 1

            output_path.unlink(missing_ok=True)

            print(f"Status: FAILED")
            print(f"Error: {error}")

            execution_results.append({
                "query_id": index,
                "query_name": name,
                "status": "FAILED",
                "error": str(error),
                "data_source": "synthetic"
            })

finally:

    conn.close()

# ==========================================
# SAVE EXECUTION REPORT
# ==========================================

execution_report = pd.DataFrame(
    execution_results
)

execution_report.to_csv(
    OUTPUT_DIR / "sql_execution_report.csv",
    index=False,
    encoding="utf-8-sig"
)

total_time = (
        time.perf_counter() - total_start
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("SQL ANALYSIS SUMMARY")
print("=" * 65)

print(f"Total queries: {len(queries)}")
print(f"Successful queries: {successful}")
print(f"Failed queries: {failed}")

print(
    f"Success rate: "
    f"{successful / len(queries) * 100:.2f}%"
)

print(
    f"Total execution time: "
    f"{total_time:.4f} seconds"
)

print(f"\nCSV reports generated: {successful + 1}")

print(f"\nReports saved to:\n{OUTPUT_DIR}")

if failed == 0:

    print("\nSQL ANALYSIS COMPLETED SUCCESSFULLY")

else:

    print("\nSQL ANALYSIS COMPLETED WITH ERRORS")

print("=" * 65)

if failed:
    raise SystemExit(1)
