{{ config(materialized='table') }}

WITH student_docs AS (
    SELECT matric AS student_id, raw_text, 'nucle' AS dataset_source
    FROM {{ source('bronze', 'brz_nucle_docs') }}
    WHERE matric IS NOT NULL AND matric <> ''
    UNION ALL
    SELECT userid AS student_id, text_content AS raw_text, 'bea19' AS dataset_source
    FROM {{ source('bronze', 'brz_bea19_metadata') }}
    WHERE userid IS NOT NULL AND userid <> ''
),

student_token_counts AS (
    SELECT 
        student_id,
        dataset_source,
        SUM(
            CASE 
                WHEN TRIM(raw_text) = '' THEN 0 
                -- Split text by whitespace and compute array length to count tokens
                ELSE len(string_split(regexp_replace(trim(raw_text), '\s+', ' ', 'g'), ' ')) 
            END
        ) AS total_tokens
    FROM student_docs
    GROUP BY student_id, dataset_source
),

student_errors AS (
    SELECT
        f.student_id,
        f.dataset_source,
        COUNT(CASE WHEN c.category = 'Grammar' THEN 1 END) AS grammar_errors,
        COUNT(CASE WHEN c.category = 'Lexical' THEN 1 END) AS lexical_errors,
        COUNT(CASE WHEN c.category = 'Mechanics' THEN 1 END) AS mechanics_errors,
        COUNT(CASE WHEN c.category = 'Spelling' THEN 1 END) AS spelling_errors,
        COUNT(CASE WHEN c.category = 'Punctuation' THEN 1 END) AS punctuation_errors,
        COUNT(1) AS total_errors
    FROM {{ ref('fact_sentence_diagnostics') }} f
    LEFT JOIN {{ ref('dim_knowledge_nodes') }} c ON f.error_type = c.node_id
    GROUP BY f.student_id, f.dataset_source
)

SELECT
    s.student_id,
    s.dataset_source,
    COALESCE(t.total_tokens, 0) AS total_tokens,
    COALESCE(e.total_errors, 0) AS total_errors,
    -- Normalized densities (errors per 100 tokens)
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.grammar_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS grammar_error_density,
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.lexical_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS lexical_error_density,
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.mechanics_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS mechanics_error_density,
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.spelling_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS spelling_error_density,
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.punctuation_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS punctuation_error_density,
    CASE WHEN COALESCE(t.total_tokens, 0) > 0 THEN (COALESCE(e.total_errors, 0) / t.total_tokens) * 100.0 ELSE 0.0 END AS total_error_density
FROM {{ ref('dim_students') }} s
LEFT JOIN student_token_counts t ON s.student_id = t.student_id AND s.dataset_source = t.dataset_source
LEFT JOIN student_errors e ON s.student_id = e.student_id AND s.dataset_source = e.dataset_source
