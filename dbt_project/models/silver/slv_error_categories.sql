{{ config(materialized='table') }}

WITH unique_tags AS (
    SELECT DISTINCT error_type 
    FROM {{ ref('slv_learning_events') }}
)

SELECT 
    error_type AS error_type,
    CASE 
        -- NUCLE mapping
        WHEN error_type IN ('Vt', 'Vm', 'V0', 'Vform', 'SVA', 'ArtOrDet', 'Nn', 'Npos', 'Pform', 'Pref', 'Prep') THEN 'Grammar'
        WHEN error_type IN ('Wcip', 'Wci', 'Wrong collocation/idiom', 'Wform', 'Wa') THEN 'Lexical'
        WHEN error_type IN ('Mec', 'Srun', 'Sfrag', 'Smod', 'Spar', 'Ssub', 'WOinc', 'WOadv', 'Trans', 'Rloc-') THEN 'Mechanics'
        WHEN error_type = 'Cit' THEN 'Citation'
        WHEN error_type IN ('Others', 'Um') THEN 'Others'
        
        -- ERRANT mapping (BEA-2019)
        WHEN error_type LIKE '%SPELL%' OR error_type LIKE '%ORTH%' THEN 'Spelling'
        WHEN error_type LIKE '%PUNCT%' THEN 'Punctuation'
        WHEN error_type LIKE '%WO%' THEN 'Grammar' -- Word order is grammar/syntax
        WHEN error_type LIKE '%VERB%' OR error_type LIKE '%NOUN%' OR error_type LIKE '%PRON%' 
             OR error_type LIKE '%DET%' OR error_type LIKE '%PREP%' OR error_type LIKE '%CONJ%' 
             OR error_type LIKE '%PART%' OR error_type LIKE '%SVA%' OR error_type LIKE '%TENSE%' 
             OR error_type LIKE '%MORPH%' OR error_type LIKE '%FORM%' OR error_type LIKE '%ADJ%' 
             OR error_type LIKE '%ADV%' THEN 'Grammar'
        WHEN error_type LIKE '%OTHER%' OR error_type LIKE '%UNK%' THEN 'Lexical' -- ERRANT OTHER is often word-choice/lexical replacement
        ELSE 'Others'
    END AS macro_skill
FROM unique_tags
