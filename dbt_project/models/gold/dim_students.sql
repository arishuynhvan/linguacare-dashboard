{{ config(materialized='table') }}

WITH nucle_students AS (
    -- NUCLE students identified by matriculation number
    SELECT DISTINCT
        matric AS student_id,
        'nucle' AS dataset_source,
        NULL AS cefr_level,
        first_language AS native_language_l1,
        l1_source_note
    FROM {{ source('bronze', 'slv_nucle_docs') }}
    WHERE matric IS NOT NULL AND matric <> ''
),

bea19_students AS (
    -- BEA-2019 students identified by userid
    SELECT DISTINCT
        userid AS student_id,
        'bea19' AS dataset_source,
        cefr AS cefr_level,
        CASE 
            WHEN cefr LIKE 'N%' THEN 'English'
            ELSE 'Non-Native'
        END AS native_language_l1,
        CASE 
            WHEN cefr LIKE 'N%' THEN 'BEA-2019 Metadata (Inferred Native English)'
            ELSE 'BEA-2019 Metadata (Inferred Non-Native)'
        END AS l1_source_note
    FROM {{ source('bronze', 'slv_bea19_metadata') }}
    WHERE userid IS NOT NULL AND userid <> ''
)

SELECT * FROM nucle_students
UNION ALL
SELECT * FROM bea19_students
