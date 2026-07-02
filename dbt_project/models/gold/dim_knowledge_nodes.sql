{{ config(materialized='table') }}

SELECT DISTINCT
    error_type AS node_id,
    error_type AS node_name,
    macro_skill AS category
FROM {{ ref('slv_error_categories') }}
