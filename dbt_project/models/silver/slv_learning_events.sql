{{ config(materialized='table') }}

WITH nucle_events AS (
    SELECT
        event_id,
        doc_id,
        'nucle' AS dataset_source,
        sentence_idx,
        original_sentence,
        start_offset,
        end_offset,
        error_type,
        correction,
        annotator_id
    FROM {{ source('bronze', 'slv_nucle_m2_raw') }}
),

bea19_events AS (
    SELECT
        event_id,
        doc_id,
        'bea19' AS dataset_source,
        sentence_idx,
        original_sentence,
        start_offset,
        end_offset,
        error_type,
        correction,
        annotator_id
    FROM {{ source('bronze', 'slv_bea19_m2_raw') }}
)

SELECT * FROM nucle_events
UNION ALL
SELECT * FROM bea19_events
