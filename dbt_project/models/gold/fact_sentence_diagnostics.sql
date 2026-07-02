{{ config(materialized='table') }}

WITH unified_student_mappings AS (
    SELECT doc_id, matric AS student_id, 'nucle' AS dataset_source
    FROM {{ source('bronze', 'brz_nucle_docs') }}
    UNION ALL
    SELECT doc_id, userid AS student_id, 'bea19' AS dataset_source
    FROM {{ source('bronze', 'brz_bea19_metadata') }}
)

SELECT
    e.event_id,
    e.doc_id,
    m.student_id,
    e.dataset_source,
    e.sentence_idx,
    e.original_sentence,
    e.start_offset,
    e.end_offset,
    e.error_type,
    e.correction,
    e.annotator_id,
    CASE WHEN e.correction = '' THEN 1 ELSE 0 END AS is_deletion
FROM {{ ref('slv_learning_events') }} e
LEFT JOIN unified_student_mappings m 
    ON e.doc_id = m.doc_id AND e.dataset_source = m.dataset_source
