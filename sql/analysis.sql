
-- =====================================================
-- SDU STUDENT SUCCESS ANALYTICS
-- Advanced SQL Analysis
-- Author: Aldiyar Nassyrov
-- Database: SQLite
-- Data source: Synthetic student scenarios
-- =====================================================


-- =====================================================
-- 01. Executive Overview
-- =====================================================

SELECT *
FROM vw_academic_overview;


-- =====================================================
-- 02. Faculty Distribution
-- =====================================================

SELECT
    faculty,
    COUNT(*) AS total_records,
    ROUND(
            COUNT(*) * 100.0 /
            (SELECT COUNT(*) FROM student_records),
            2
    ) AS percentage
FROM student_records
GROUP BY faculty
ORDER BY total_records DESC;


-- =====================================================
-- 03. Study Year Distribution
-- =====================================================

SELECT
    study_year,
    COUNT(*) AS total_records
FROM student_records
GROUP BY study_year, study_year_code
ORDER BY study_year_code;


-- =====================================================
-- 04. GPA Distribution
-- =====================================================

SELECT
    gpa_range,
    COUNT(*) AS total_records,
    ROUND(
            COUNT(*) * 100.0 /
            (SELECT COUNT(*) FROM student_records),
            2
    ) AS percentage
FROM student_records
GROUP BY gpa_range, gpa_category
ORDER BY gpa_category;


-- =====================================================
-- 05. Academic Performance by Faculty
-- =====================================================

SELECT *
FROM vw_faculty_performance
ORDER BY high_gpa_rate DESC;


-- =====================================================
-- 06. Academic Performance by Study Year
-- =====================================================

SELECT *
FROM vw_study_year_performance
ORDER BY study_year_code;


-- =====================================================
-- 07. Attendance and Academic Performance
-- =====================================================

SELECT
    attendance,
    COUNT(*) AS total_records,
    SUM(high_gpa) AS high_gpa_count,
    ROUND(AVG(high_gpa) * 100, 2)
        AS high_gpa_rate,
    ROUND(AVG(low_gpa) * 100, 2)
        AS low_gpa_rate
FROM student_records
GROUP BY attendance, attendance_code
ORDER BY attendance_code;


-- =====================================================
-- 08. Study Hours and GPA
-- =====================================================

SELECT
    study_hours,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(academic_satisfaction), 2)
             AS avg_satisfaction
FROM student_records
GROUP BY study_hours, study_hours_code
ORDER BY study_hours_code;


-- =====================================================
-- 09. Employment and Academic Performance
-- =====================================================

SELECT
    CASE
        WHEN employed = 1 THEN 'Employed'
        ELSE 'Not employed'
        END AS employment_status,

    COUNT(*) AS total_records,

    ROUND(AVG(high_gpa) * 100, 2)
        AS high_gpa_rate,

    ROUND(AVG(high_stress) * 100, 2)
        AS high_stress_rate,

    ROUND(AVG(time_management), 2)
        AS avg_time_management

FROM student_records
GROUP BY employed;


-- =====================================================
-- 10. Employment Hours Analysis
-- =====================================================

SELECT
    employment_hours,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(high_stress) * 100, 2)
             AS high_stress_rate
FROM student_records
GROUP BY employment_hours, employment_hours_code
ORDER BY employment_hours_code;


-- =====================================================
-- 11. Sleep Duration Analysis
-- =====================================================

SELECT
    sleep_hours,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(high_stress) * 100, 2)
             AS high_stress_rate,
    ROUND(AVG(academic_satisfaction), 2)
             AS avg_academic_satisfaction
FROM student_records
GROUP BY sleep_hours, sleep_hours_code
ORDER BY sleep_hours_code;


-- =====================================================
-- 12. Academic Workload Analysis
-- =====================================================

SELECT
    workload_difficulty,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(high_stress) * 100, 2)
             AS high_stress_rate
FROM student_records
GROUP BY workload_difficulty
ORDER BY workload_difficulty;


-- =====================================================
-- 13. Academic Stress Analysis
-- =====================================================

SELECT
    academic_stress,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(university_satisfaction), 2)
             AS avg_university_satisfaction
FROM student_records
GROUP BY academic_stress, academic_stress_code
ORDER BY academic_stress_code;


-- =====================================================
-- 14. Time Management and GPA
-- =====================================================

SELECT
    time_management,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(academic_satisfaction), 2)
             AS avg_satisfaction
FROM student_records
GROUP BY time_management
ORDER BY time_management;


-- =====================================================
-- 15. AI Usage Frequency
-- =====================================================

SELECT *
FROM vw_ai_usage
ORDER BY ai_frequency_code;


-- =====================================================
-- 16. AI Users vs Non-AI Users
-- =====================================================

SELECT
    CASE
        WHEN ai_user = 1 THEN 'AI users'
        ELSE 'Non-AI users'
        END AS ai_group,

    COUNT(*) AS total_records,

    ROUND(AVG(high_gpa) * 100, 2)
        AS high_gpa_rate,

    ROUND(AVG(academic_satisfaction), 2)
        AS avg_academic_satisfaction,

    ROUND(AVG(ai_helpfulness_score), 2)
        AS avg_ai_helpfulness

FROM student_records
GROUP BY ai_user;


-- =====================================================
-- 17. AI Usage Purposes
-- =====================================================

WITH ai_purposes AS (

    SELECT
        'Understanding topics' AS purpose,
        SUM(ai_understanding) AS frequency
    FROM student_records

    UNION ALL

    SELECT 'Coding', SUM(ai_coding)
    FROM student_records

    UNION ALL

    SELECT 'Writing', SUM(ai_writing)
    FROM student_records

    UNION ALL

    SELECT
        'Exam preparation',
        SUM(ai_exam_preparation)
    FROM student_records

    UNION ALL

    SELECT 'Research', SUM(ai_research)
    FROM student_records
)

SELECT
    purpose,
    frequency,
    ROUND(
            frequency * 100.0 /
            NULLIF(
                    (SELECT SUM(ai_user)
                     FROM student_records),
                    0
            ),
            2
    ) AS percentage_of_ai_users
FROM ai_purposes
ORDER BY frequency DESC;


-- =====================================================
-- 18. Academic Challenges
-- =====================================================

SELECT
    challenge,
    frequency,
    ROUND(
            frequency * 100.0 /
            (SELECT COUNT(*) FROM student_records),
            2
    ) AS percentage_of_records
FROM vw_academic_challenges
ORDER BY frequency DESC;


-- =====================================================
-- 19. Library Usage Analysis
-- =====================================================

SELECT
    library_usage,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(academic_satisfaction), 2)
             AS avg_satisfaction
FROM student_records
GROUP BY library_usage, library_usage_code
ORDER BY library_usage_code;


-- =====================================================
-- 20. Academic Support and Satisfaction
-- =====================================================

SELECT
    academic_support,
    COUNT(*) AS total_records,
    ROUND(AVG(university_satisfaction), 2)
             AS avg_university_satisfaction,
    ROUND(AVG(high_university_satisfaction) * 100, 2)
             AS high_satisfaction_rate
FROM student_records
GROUP BY academic_support
ORDER BY academic_support;


-- =====================================================
-- 21. Improvement Suggestions
-- =====================================================

SELECT
    improvements,
    COUNT(*) AS frequency,
    ROUND(
            COUNT(*) * 100.0 /
            NULLIF(
                    (SELECT SUM(improvements_provided)
                     FROM student_records),
                    0
            ),
            2
    ) AS percentage_of_provided_responses
FROM student_records
WHERE improvements_provided = 1
GROUP BY improvements
ORDER BY frequency DESC;


-- =====================================================
-- 22. Faculty Performance Ranking
-- Window Function: DENSE_RANK
-- =====================================================

SELECT
    faculty,
    total_records,
    high_gpa_rate,
    low_gpa_rate,

    DENSE_RANK() OVER (
        ORDER BY high_gpa_rate DESC
    ) AS faculty_rank

FROM vw_faculty_performance
ORDER BY faculty_rank, faculty;


-- =====================================================
-- 23. Faculty vs Overall Performance
-- CTE and CROSS JOIN
-- =====================================================

WITH overall AS (

    SELECT
        AVG(high_gpa) * 100
            AS overall_high_gpa_rate
    FROM student_records

),

     faculty_summary AS (

         SELECT
             faculty,
             COUNT(*) AS total_records,
             AVG(high_gpa) * 100
                      AS faculty_high_gpa_rate
         FROM student_records
         GROUP BY faculty

     )

SELECT
    f.faculty,
    f.total_records,

    ROUND(
            f.faculty_high_gpa_rate, 2
    ) AS faculty_high_gpa_rate,

    ROUND(
            o.overall_high_gpa_rate, 2
    ) AS overall_high_gpa_rate,

    ROUND(
            f.faculty_high_gpa_rate
                - o.overall_high_gpa_rate,
            2
    ) AS difference_percentage_points,

    CASE
        WHEN f.faculty_high_gpa_rate >
             o.overall_high_gpa_rate
            THEN 'Above overall rate'

        WHEN f.faculty_high_gpa_rate <
             o.overall_high_gpa_rate
            THEN 'Below overall rate'

        ELSE 'Equal to overall rate'
        END AS performance_status

FROM faculty_summary f
         CROSS JOIN overall o
ORDER BY difference_percentage_points DESC;


-- =====================================================
-- 24. Study Habits Segmentation
-- Rule-based descriptive segmentation
-- =====================================================

WITH segments AS (

    SELECT
        synthetic_id,
        high_gpa,
        high_stress,

        CASE

            WHEN high_attendance = 1
                AND study_hours_code >= 2
                THEN 'High attendance and study time'

            WHEN high_attendance = 1
                AND study_hours_code < 2
                THEN 'High attendance only'

            WHEN high_attendance = 0
                AND study_hours_code >= 2
                THEN 'High study time only'

            ELSE 'Lower attendance and study time'

            END AS study_segment

    FROM student_records

)

SELECT
    study_segment,
    COUNT(*) AS total_records,
    ROUND(AVG(high_gpa) * 100, 2)
             AS high_gpa_rate,
    ROUND(AVG(high_stress) * 100, 2)
             AS high_stress_rate
FROM segments
GROUP BY study_segment
ORDER BY high_gpa_rate DESC;


-- =====================================================
-- 25. Faculty and Study Year Comparison
-- JOIN, CTE, HAVING and Window Function
-- =====================================================

WITH faculty_year AS (

    SELECT
        faculty,
        study_year,
        study_year_code,
        COUNT(*) AS total_records,
        AVG(high_gpa) * 100
                 AS group_high_gpa_rate,
        AVG(high_stress) * 100
                 AS group_high_stress_rate

    FROM student_records

    GROUP BY
        faculty,
        study_year,
        study_year_code

    HAVING COUNT(*) >= 10

)

SELECT
    fy.faculty,
    fy.study_year,
    fy.total_records,

    ROUND(fy.group_high_gpa_rate, 2)
        AS group_high_gpa_rate,

    fp.high_gpa_rate
        AS faculty_high_gpa_rate,

    ROUND(
            fy.group_high_gpa_rate
                - fp.high_gpa_rate,
            2
    ) AS difference_percentage_points,

    ROUND(fy.group_high_stress_rate, 2)
        AS group_high_stress_rate,

    DENSE_RANK() OVER (
        PARTITION BY fy.faculty
        ORDER BY fy.group_high_gpa_rate DESC
    ) AS rank_within_faculty

FROM faculty_year fy

         INNER JOIN vw_faculty_performance fp
                    ON fy.faculty = fp.faculty

ORDER BY
    fy.faculty,
    rank_within_faculty,
    fy.study_year_code;
