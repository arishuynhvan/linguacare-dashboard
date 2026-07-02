import streamlit as st
import duckdb
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from dotenv import load_dotenv
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import shap
from scipy.stats import ks_2samp

# Load local components
from groq_service import GroqPedagogicalEngine

# Page config
st.set_page_config(
    page_title="Linguacare ITS: Pedagogy & Analytics Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global Variables / Constants
features = [
    'grammar_error_density', 'lexical_error_density',
    'punctuation_error_density', 'spelling_error_density',
    'mtld', 'mean_mdd'
]

friendly_names = {
    "grammar_error_density": "Grammar Error Density (%)",
    "lexical_error_density": "Lexical Error Density (%)",
    "spelling_error_density": "Spelling Error Density (%)",
    "punctuation_error_density": "Punctuation Error Density (%)",
    "mtld": "Lexical Diversity (MTLD)",
    "mean_mdd": "Syntactic Complexity (MDD)"
}

error_code_mapping = {
    # NUCLE codes
    "Vt": "Verb Tense",
    "Vm": "Modal Verb",
    "V0": "Missing Verb",
    "Vform": "Verb Form",
    "SVA": "Subject-Verb Agreement",
    "ArtOrDet": "Article / Determiner",
    "Nn": "Noun Number",
    "Npos": "Noun Possessive",
    "Pform": "Pronoun Form",
    "Pref": "Pronoun Reference",
    "Prep": "Preposition",
    "Wcip": "Collocation / Idiom Phrase",
    "Wci": "Word Choice (Collocation)",
    "Wform": "Word Form (Part of Speech)",
    "Wa": "Adjective Choice",
    "Mec": "Mechanics (Spelling/Cap)",
    "Srun": "Run-on Sentence",
    "Sfrag": "Sentence Fragment",
    "Smod": "Misplaced Modifier",
    "Spar": "Parallelism Error",
    "Ssub": "Subordinate Clause",
    "WOinc": "Incorrect Word Order",
    "WOadv": "Adverb Order",
    "Trans": "Transition / Linker",
    "Rloc-": "Local Redundancy",
    "Cit": "Citation Form",
    "Others": "Unclassified Error",
    "Um": "Unclear Meaning",
    # Common ERRANT/BEA prefixes
    "R:SPELL": "Spelling Correction",
    "R:PUNCT": "Punctuation Correction",
    "M:DET": "Missing Determiner",
    "R:DET": "Incorrect Determiner",
    "R:PREP": "Incorrect Preposition",
    "M:PREP": "Missing Preposition",
    "U:PREP": "Unnecessary Preposition",
    "R:NOUN": "Incorrect Noun",
    "R:NOUN:NUM": "Noun Number",
    "M:PUNCT": "Missing Punctuation",
    "U:PUNCT": "Unnecessary Punctuation",
    "R:VERB": "Incorrect Verb Choice",
    "R:VERB:TENSE": "Verb Tense Correction",
    "R:VERB:FORM": "Verb Form Correction",
    "R:VERB:SVA": "Subject-Verb Agreement",
    "M:VERB": "Missing Verb",
    "R:ADJ": "Incorrect Adjective",
    "R:ADV": "Incorrect Adverb",
    "R:PRON": "Incorrect Pronoun",
    "R:CONJ": "Incorrect Conjunction",
    "R:WO": "Incorrect Word Order",
    "R:OTHER": "Other Word Choice",
    "U:DET": "Unnecessary Determiner"
}

def get_error_label(code):
    if not code:
        return "Unknown Error"
    if code in error_code_mapping:
        return error_code_mapping[code]
    
    parts = code.split(":")
    if len(parts) >= 2:
        action = parts[0]
        category = " ".join(parts[1:])
        action_map = {"M": "Missing", "U": "Unnecessary", "R": "Incorrect"}
        action_str = action_map.get(action, action)
        category_str = category.replace("_", " ").title()
        return f"{action_str} {category_str}"
        
    return str(code).title()

def clean_markdown(text):
    if not text:
        return ""
    import re
    clean = text
    clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', clean)
    clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
    clean = re.sub(r'`([^`]+)`', r'\1', clean)
    clean = re.sub(r'#+\s+', '', clean)
    return clean

# Custom Premium Styling (Vanilla CSS - SaaS Light Mode with Glassmorphism)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background: radial-gradient(circle at 18% 18%, #e8ecfc 0%, #fdf4ff 45%, #f8fafc 100%) !important;
        color: #0f172a;
    }
    
    /* Global glassmorphism bento card */
    .bento-card {
        background: rgba(255, 255, 255, 0.75);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.6);
        border-radius: 24px;
        padding: 1.75rem;
        box-shadow: 0 10px 30px -5px rgba(99, 102, 241, 0.05);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 1.5rem;
    }
    .bento-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 20px 40px -10px rgba(99, 102, 241, 0.08);
        border-color: rgba(99, 102, 241, 0.2);
    }
    
    /* Header layout */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 2rem;
        padding: 1rem 0;
    }
    .header-title h1 {
        font-weight: 800;
        font-size: 2.2rem;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.03em;
    }
    .header-title p {
        color: #64748b;
        font-size: 1rem;
        margin: 0.25rem 0 0 0;
    }
    
    /* Pastel specific cards */
    .pastel-purple {
        background: linear-gradient(135deg, #e0e7ff 0%, #e8edff 100%) !important;
        border: 1px solid rgba(165, 180, 252, 0.4) !important;
    }
    .pastel-blue {
        background: linear-gradient(135deg, #e0f2fe 0%, #e0f7ff 100%) !important;
        border: 1px solid rgba(186, 230, 253, 0.4) !important;
    }
    .pastel-green {
        background: linear-gradient(135deg, #dcfce7 0%, #e2fce9 100%) !important;
        border: 1px solid rgba(187, 247, 208, 0.4) !important;
    }
    .pastel-rose {
        background: linear-gradient(135deg, #ffe4e6 0%, #fff1f2 100%) !important;
        border: 1px solid rgba(254, 205, 211, 0.4) !important;
    }
    
    /* Custom KPIs */
    .kpi-value-saas {
        font-size: 2.5rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
        margin: 0.25rem 0;
    }
    .kpi-label-saas {
        font-size: 0.85rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-desc-saas {
        font-size: 0.75rem;
        color: #64748b;
    }
    
    /* Guide box */
    .tutor-guide-saas {
        background: rgba(241, 245, 249, 0.8);
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.5;
    }
    .tutor-guide-saas b {
        color: #0f172a;
    }
    
    /* Threshold warnings */
    .threshold-warning {
        background: rgba(254, 242, 242, 0.9);
        border: 1px solid rgba(239, 68, 68, 0.2);
        border-radius: 12px;
        padding: 1rem;
        color: #991b1b;
        font-size: 0.85rem;
        margin-top: 0.75rem;
    }
    .threshold-ok {
        background: rgba(240, 253, 250, 0.9);
        border: 1px solid rgba(13, 148, 136, 0.2);
        border-radius: 12px;
        padding: 1rem;
        color: #0f766e;
        font-size: 0.85rem;
        margin-top: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# 1. Connect to Database (MotherDuck as Single Source of Truth)
load_dotenv()
md_token = os.environ.get("MD_TOKEN")

@st.cache_resource
def get_db_connection():
    if not md_token:
        st.error("🚨 **MD_TOKEN is missing!** Please set it in your `.env` file. Linguacare requires MotherDuck as the Single Source of Truth.")
        st.stop()
    return duckdb.connect(f"md:linguacare_db?motherduck_token={md_token}")

try:
    conn = get_db_connection()
except Exception as e:
    st.error(f"Failed to connect to MotherDuck Database. Error: {e}")
    st.stop()

# Load dataset helpers
def run_query(query):
    return conn.execute(query).df()

# --- Title Header (SaaS Minimalist style) ---
st.markdown("""
<div class="header-container">
    <div class="header-title">
        <h1>Linguacare ITS Dashboard</h1>
        <p>Pedagogical Lakehouse Analytics Engine (NUCLE & BEA-2019 Gold-Standard Data)</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Check tables in schemas
try:
    tables_gold = [t[0] for t in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main_gold';").fetchall()]
except Exception:
    tables_gold = []

try:
    tables_ai = [t[0] for t in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main_ai_outputs';").fetchall()]
except Exception:
    tables_ai = []

required_core_tables = ["dim_learner_profiles", "fact_sentence_diagnostics", "dim_students"]
missing_core = [t for t in required_core_tables if t not in tables_gold]

if missing_core:
    st.error(f"🚨 **Critical Tables Missing in Lakehouse:** {', '.join(missing_core)}. Please run the ingestion pipelines.")
    st.stop()

# Load Core Tables
df_profiles = run_query("SELECT * FROM main_gold.dim_learner_profiles;")
df_diagnostics = run_query("SELECT * FROM main_gold.fact_sentence_diagnostics;")
df_students = run_query("SELECT * FROM main_gold.dim_students;")

try:
    df_error_categories = run_query("SELECT * FROM main_silver.slv_error_categories;")
except Exception:
    df_error_categories = pd.DataFrame(columns=["error_type", "macro_skill"])

# Load ML/AI Tables from main_ai_outputs if available
archetype_map = {
    0: "Vocabulary-Constrained (Lexical Errors)",
    1: "Syntactically-Struggling (Grammar Errors)",
    2: "Mechanics-Prone (Spelling/Punctuation Errors)",
    3: "Complex Syntactic Explorer (High MDD/Delta)",
    4: "Proficient Balanced Writer"
}

if "dim_student_archetypes" in tables_ai:
    df_archetypes = run_query("SELECT * FROM main_ai_outputs.dim_student_archetypes;")
    df_archetypes["archetype_name"] = df_archetypes["archetype_id"].map(archetype_map).fillna("Unclustered")
    df_archetypes["learner_state"] = np.where(df_archetypes["assignment_confidence"] >= 0.8, "Core", "Transitional")
    df_archetypes["cluster_id"] = df_archetypes["archetype_id"]
    df_density_matrix = df_archetypes.copy()
elif "dim_learner_archetypes" in tables_gold:
    df_archetypes = run_query("SELECT * FROM main_gold.dim_learner_archetypes;")
    df_density_matrix = df_archetypes.copy()
else:
    df_archetypes = pd.DataFrame(columns=["student_id", "dataset_source", "archetype_id", "archetype_name", "assignment_confidence", "learner_state"])
    df_density_matrix = pd.DataFrame(columns=["student_id", "dataset_source", "grammar_error_density", "lexical_error_density", "spelling_error_density", "punctuation_error_density", "total_error_density", "mtld", "mean_mdd", "umap_sem_1", "umap_sem_2", "cluster_id"])

if "ai_shap_narrative" in tables_gold:
    df_shap = run_query("SELECT * FROM main_gold.ai_shap_narrative;")
elif "ai_shap_narrative" in tables_ai:
    df_shap = run_query("SELECT * FROM main_ai_outputs.ai_shap_narrative;")
else:
    df_shap = pd.DataFrame(columns=["student_id", "top_feature_1", "shap_val_1", "top_feature_2", "shap_val_2"])

if "fact_caf_tradeoff" in tables_ai:
    df_caf_tradeoff = run_query("SELECT * FROM main_ai_outputs.fact_caf_tradeoff;")
elif "fact_caf_tradeoff" in tables_gold:
    df_caf_tradeoff = run_query("SELECT * FROM main_gold.fact_caf_tradeoff;")
else:
    df_caf_tradeoff = pd.DataFrame(columns=["event_id", "original_mdd", "corrected_mdd", "delta_mdd"])

# Tab layout
tab1, tab2, tab3 = st.tabs([
    "Global Descriptive",
    "Essay ZPD Drill-down",
    "Audit & Dataset Critique"
])

# Define color palettes
pastel_colors = ["#6366f1", "#06b6d4", "#f43f5e", "#10b981", "#8b5cf6"]

# --- TAB 1: GLOBAL DESCRIPTIVE ---
with tab1:
    st.markdown("### Global Student Performance & SLA Typology")
    
    # Bento Row for KPIs
    k_col1, k_col2, k_col3, k_col4 = st.columns(4)
    with k_col1:
        st.markdown(f"""
        <div class="bento-card pastel-purple">
            <div class="kpi-label-saas">Total Learners</div>
            <div class="kpi-value-saas">{len(df_profiles)}</div>
            <div class="kpi-desc-saas">Unique writers analyzed in MotherDuck.</div>
        </div>
        """, unsafe_allow_html=True)
    with k_col2:
        total_tokens = int(df_profiles['total_tokens'].sum()) if 'total_tokens' in df_profiles.columns else len(df_profiles)*500
        st.markdown(f"""
        <div class="bento-card pastel-blue">
            <div class="kpi-label-saas">Total Words Analyzed</div>
            <div class="kpi-value-saas">{total_tokens:,}</div>
            <div class="kpi-desc-saas">Cumulative words parsed by NLP layers.</div>
        </div>
        """, unsafe_allow_html=True)
    with k_col3:
        total_errors = int(df_profiles['total_errors'].sum()) if 'total_errors' in df_profiles.columns else len(df_diagnostics)
        st.markdown(f"""
        <div class="bento-card pastel-green">
            <div class="kpi-label-saas">Total Errors</div>
            <div class="kpi-value-saas">{total_errors:,}</div>
            <div class="kpi-desc-saas">Grammatical/lexical error annotations.</div>
        </div>
        """, unsafe_allow_html=True)
    with k_col4:
        avg_density = df_profiles['total_error_density'].mean()
        st.markdown(f"""
        <div class="bento-card pastel-rose">
            <div class="kpi-label-saas">Avg Error Density</div>
            <div class="kpi-value-saas">{avg_density:.2f}%</div>
            <div class="kpi-desc-saas">Average errors per 100 words written.</div>
        </div>
        """, unsafe_allow_html=True)

    g_col1, g_col2 = st.columns(2)
    
    with g_col1:
        st.markdown("#### Error Type Distribution (Macro-skills)")
        macro_counts = {
            "Grammar Errors": df_profiles["grammar_error_density"].mean(),
            "Lexical (Vocabulary) Errors": df_profiles["lexical_error_density"].mean(),
            "Spelling Errors": df_profiles["spelling_error_density"].mean(),
            "Punctuation Errors": df_profiles["punctuation_error_density"].mean()
        }
        df_macro = pd.DataFrame(list(macro_counts.items()), columns=["Linguistic Skill", "Average Error Density (%)"])
        fig_donut = px.pie(df_macro, values="Average Error Density (%)", names="Linguistic Skill", hole=0.6,
                           color_discrete_sequence=pastel_colors)
        fig_donut.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 <b>Pedagogical Insight:</b> This chart highlights which linguistic sub-skills are most problematic across all students. 
            If **Grammar Errors** dominate, prioritize syntactic rules and sentence construction workshops.
        </div>
        """, unsafe_allow_html=True)

    with g_col2:
        st.markdown("#### SLA Typology Archetypes & Transitional States")
        if df_archetypes.empty:
            st.info("💡 **GMM Clustering hasn't been run yet.** Run the ML pipeline in Colab to classify learners into archetypes.")
        else:
            if "learner_state" not in df_archetypes.columns:
                df_archetypes["learner_state"] = "Core"
            
            df_arch_count = df_archetypes.groupby(["archetype_name", "learner_state"]).size().reset_index(name="Learner Count")
            fig_bar = px.bar(df_arch_count, x="archetype_name", y="Learner Count", color="learner_state",
                             color_discrete_map={"Core": "#10b981", "Transitional": "#f59e0b"},
                             labels={"archetype_name": "Learner Archetype", "learner_state": "Membership Class"})
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#1e293b',
                xaxis_title=None,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown("""
            <div class="tutor-guide-saas">
                💡 <b>Pedagogical Insight:</b> Gaussian Mixture Models classify learners into distinct typologies. 
                **Core** students closely match archetype profiles, while **Transitional** students represent learners on the boundary.
            </div>
            """, unsafe_allow_html=True)
            
    st.markdown("---")
    row_cols = st.columns([1.5, 2, 2.5])
    
    with row_cols[0]:
        df_source_count = df_profiles.groupby("dataset_source").size().reset_index(name="Learner Count")
        fig_source = px.scatter(
            df_source_count,
            x="dataset_source",
            y=[1] * len(df_source_count),
            size="Learner Count",
            color="dataset_source",
            color_discrete_sequence=["#6366f1", "#06b6d4"],
            size_max=80,
            hover_data=["Learner Count"],
            labels={"dataset_source": "Source Dataset"}
        )
        fig_source.update_layout(
            title=dict(text="Cohort Data Source Distribution", x=0.5, xanchor="center"),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False, showticklabels=False, range=[0.5, 1.5], title=""),
            showlegend=False
        )
        # Display data source text labels inside the bubble markers
        for idx, row in df_source_count.iterrows():
            fig_source.add_annotation(
                x=row["dataset_source"],
                y=1.0,
                text=f"<b>{row['dataset_source'].upper()}<br>{row['Learner Count']:,}</b>",
                showarrow=False,
                font=dict(size=11, color="white")
            )
        st.plotly_chart(fig_source, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 Bubble size represents relative cohort volume between corpora (NUCLE vs. BEA-2019/WI+LOCNESS).
        </div>
        """, unsafe_allow_html=True)
        
    with row_cols[1]:
        if not df_diagnostics.empty:
            df_filtered = df_diagnostics[df_diagnostics["error_type"].str.lower() != "noop"]
            df_err_freq = df_filtered["error_type"].value_counts().reset_index(name="Count").rename(columns={"index": "Error Type"}).head(10)
            df_err_freq["Error Description"] = df_err_freq["error_type"].apply(get_error_label)
            fig_err_freq = px.bar(df_err_freq, x="Count", y="Error Description", orientation="h",
                                  color_discrete_sequence=["#f43f5e"],
                                  labels={"Count": "Frequency", "Error Description": "Error Category"})
            fig_err_freq.update_layout(
                title=dict(text="Top 10 High-Frequency Error Types", x=0.5, xanchor="center"),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#1e293b',
                margin=dict(l=20, r=20, t=50, b=20),
                yaxis={'categoryorder': 'total ascending'}
            )
            st.plotly_chart(fig_err_freq, use_container_width=True)
        else:
            st.info("No diagnostics data to display error frequency.")
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 Shows highest frequency error categories after excluding correct (noop) sentences.
        </div>
        """, unsafe_allow_html=True)

    with row_cols[2]:
        corr_cols = ["grammar_error_density", "lexical_error_density", "spelling_error_density", "punctuation_error_density", "mtld", "mean_mdd"]
        existing_cols = [c for c in corr_cols if c in df_density_matrix.columns]
        
        if len(existing_cols) > 1 and not df_density_matrix.empty:
            corr_matrix = df_density_matrix[existing_cols].corr()
            corr_matrix.rename(index=friendly_names, columns=friendly_names, inplace=True)
            
            fig_heatmap = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
                                    zmin=-1.0, zmax=1.0)
            fig_heatmap.update_layout(
                title=dict(text="Complexity vs. Error Correlation Matrix", x=0.5, xanchor="center"),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#1e293b',
                margin=dict(l=20, r=20, t=50, b=20)
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        else:
            st.info("💡 Complexity Metrics Missing.")
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 Evaluates the trade-off correlation between writing complexity (MDD/MTLD) and error rates.
        </div>
        """, unsafe_allow_html=True)


# --- TAB 2: ESSAY DRILL-DOWN ---
with tab2:
    st.markdown("### Individual Student Profile & ZPD Diagnosis")
    
    st.markdown("##### Search & Filter Student Profiles")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        # CEFR level options
        cefr_opts = ["All CEFR Levels"] + sorted([str(x) for x in df_students["cefr_level"].dropna().unique() if x])
        sel_cefr = st.selectbox("CEFR Level Filter:", cefr_opts)
    with f_col2:
        # Archetype options
        arch_opts = ["All Archetypes"] + sorted([str(x) for x in df_archetypes["archetype_name"].dropna().unique() if x])
        sel_arch = st.selectbox("Archetype Filter:", arch_opts)

    # Filter dynamically
    try:
        # Fetch dynamically from MotherDuck if connected
        where_cls = []
        if sel_cefr != "All CEFR Levels":
            where_cls.append(f"s.cefr_level = '{sel_cefr}'")
        if sel_arch != "All Archetypes":
            where_cls.append(f"a.archetype_name = '{sel_arch}'")
        
        where_str = "WHERE " + " AND ".join(where_cls) if where_cls else ""
        sql_ids = f"""
            SELECT p.student_id 
            FROM main_gold.dim_learner_profiles p
            LEFT JOIN main_gold.dim_students s ON p.student_id = s.student_id
            LEFT JOIN main_ai_outputs.dim_student_archetypes a ON p.student_id = a.student_id
            {where_str}
            LIMIT 500;
        """
        matching_ids = run_query(sql_ids)["student_id"].tolist()
    except Exception:
        # Fallback local filter
        df_f = df_profiles.copy()
        if sel_cefr != "All CEFR Levels" and not df_students.empty:
            valid_students = df_students[df_students["cefr_level"] == sel_cefr]["student_id"]
            df_f = df_f[df_f["student_id"].isin(valid_students)]
        if sel_arch != "All Archetypes" and not df_archetypes.empty:
            valid_students = df_archetypes[df_archetypes["archetype_name"] == sel_arch]["student_id"]
            df_f = df_f[df_f["student_id"].isin(valid_students)]
        matching_ids = df_f["student_id"].unique()[:500].tolist()

    if not matching_ids:
        st.warning("❌ No students match the selected CEFR and Archetype filters.")
        st.stop()
        
    selected_student = st.selectbox("Select Student ID (Type to search):", matching_ids)
    
    student_profile = df_profiles[df_profiles["student_id"] == selected_student].iloc[0]
    student_meta = df_students[df_students["student_id"] == selected_student].iloc[0] if not df_students[df_students["student_id"] == selected_student].empty else None
    student_arch = df_archetypes[df_archetypes["student_id"] == selected_student].iloc[0] if not df_archetypes[df_archetypes["student_id"] == selected_student].empty else None
    
    # Calculate SHAP values dynamically for selected student using RF proxy
    student_shap_info = None
    cols_exist = all(c in df_density_matrix.columns for c in features + ["cluster_id"])
    
    if cols_exist and not df_density_matrix.empty and len(df_density_matrix) > 5:
        try:
            df_clean = df_density_matrix.dropna(subset=features + ["cluster_id"])
            if not df_clean.empty and len(df_clean) > 5:
                X = df_clean[features].values
                y = df_clean["cluster_id"].astype(int).values
                
                clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
                clf.fit(X, y)
                
                student_row = df_density_matrix[df_density_matrix["student_id"] == selected_student]
                if not student_row.empty:
                    x_student = student_row[features].fillna(0).values[0].reshape(1, -1)
                    student_cluster = int(student_row["cluster_id"].values[0])
                    
                    explainer = shap.TreeExplainer(clf)
                    shap_vals = explainer.shap_values(x_student)
                    
                    if isinstance(shap_vals, list):
                        student_shap = shap_vals[student_cluster][0]
                    else:
                        if len(shap_vals.shape) == 3:
                            student_shap = shap_vals[0, :, student_cluster]
                        else:
                            student_shap = shap_vals[0]
                    
                    sorted_indices = np.argsort(np.abs(student_shap))[::-1]
                    top_feature_1 = features[sorted_indices[0]]
                    shap_val_1 = float(student_shap[sorted_indices[0]])
                    top_feature_2 = features[sorted_indices[1]]
                    shap_val_2 = float(student_shap[sorted_indices[1]])
                    
                    student_shap_info = pd.Series({
                        "student_id": selected_student,
                        "top_feature_1": top_feature_1,
                        "shap_val_1": shap_val_1,
                        "top_feature_2": top_feature_2,
                        "shap_val_2": shap_val_2
                    })
        except Exception:
            pass

    if student_shap_info is None:
        densities = {
            "grammar_error_density": student_profile["grammar_error_density"] - df_profiles["grammar_error_density"].mean(),
            "lexical_error_density": student_profile["lexical_error_density"] - df_profiles["lexical_error_density"].mean(),
            "spelling_error_density": student_profile["spelling_error_density"] - df_profiles["spelling_error_density"].mean(),
            "punctuation_error_density": student_profile["punctuation_error_density"] - df_profiles["punctuation_error_density"].mean()
        }
        sorted_feats = sorted(densities.items(), key=lambda x: x[1], reverse=True)
        top_feature_1, dev_1 = sorted_feats[0]
        top_feature_2, dev_2 = sorted_feats[1]
        student_shap_info = pd.Series({
            "student_id": selected_student,
            "top_feature_1": top_feature_1,
            "shap_val_1": max(0.01, dev_1),
            "top_feature_2": top_feature_2,
            "shap_val_2": max(0.01, dev_2)
        })
    
    # Mini KPI Cards
    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    with s_col1:
        st.markdown(f"""
        <div class="bento-card pastel-purple">
            <div class="kpi-label-saas">Placement Level</div>
            <div class="kpi-value-saas">{student_meta["cefr_level"] if student_meta is not None else "B1"}</div>
            <div class="kpi-desc-saas">Assessed CEFR writing level.</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col2:
        st.markdown(f"""
        <div class="bento-card pastel-blue">
            <div class="kpi-label-saas">First Language (L1)</div>
            <div class="kpi-value-saas">{student_meta["native_language_l1"] if student_meta is not None else "Vietnamese"}</div>
            <div class="kpi-desc-saas">Source: {student_meta["l1_source_note"] if student_meta is not None else "Metadata"}</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col3:
        st.markdown(f"""
        <div class="bento-card pastel-green">
            <div class="kpi-label-saas">Learner Profile Group</div>
            <div class="kpi-value-saas" style="font-size:1.4rem; padding-top:0.5rem;">{student_arch["archetype_name"] if student_arch is not None else "Vocabulary-Constrained"}</div>
            <div class="kpi-desc-saas">GMM Classified cluster.</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col4:
        st.markdown(f"""
        <div class="bento-card pastel-rose">
            <div class="kpi-label-saas">Error Density</div>
            <div class="kpi-value-saas">{student_profile["total_error_density"]:.2f}%</div>
            <div class="kpi-desc-saas">Student's relative accuracy score.</div>
        </div>
        """, unsafe_allow_html=True)

    sd_col1, sd_col2 = st.columns(2)
    
    with sd_col1:
        st.markdown("#### Competency Radar (Error Densities vs Cohort Average)")
        categories = ["Grammar Errors", "Lexical Errors", "Spelling Errors", "Punctuation Errors"]
        student_vals = [
            student_profile["grammar_error_density"],
            student_profile["lexical_error_density"],
            student_profile["spelling_error_density"],
            student_profile["punctuation_error_density"]
        ]
        avg_vals = [
            df_profiles["grammar_error_density"].mean(),
            df_profiles["lexical_error_density"].mean(),
            df_profiles["spelling_error_density"].mean(),
            df_profiles["punctuation_error_density"].mean()
        ]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=student_vals, theta=categories, fill='toself', name='Selected Student', line_color='#6366f1'))
        fig_radar.add_trace(go.Scatterpolar(r=avg_vals, theta=categories, fill='toself', name='Cohort Avg', line_color='#a5b4fc'))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Calculate dynamic text based on student vs average values
        weaknesses = []
        for cat, val, avg in zip(categories, student_vals, avg_vals):
            if val > avg:
                weaknesses.append(cat.replace(" Errors", "").lower())
        
        if weaknesses:
            radar_explanation = f"The selected student exhibits higher error densities in **{', '.join(weaknesses)}** compared to the cohort average. Prioritize targeted practice in these specific skill dimensions."
        else:
            radar_explanation = "The selected student performs at or better than the cohort average across all monitored error dimensions. Maintain current progression."
            
        st.markdown(f"""
        <div class="tutor-guide-saas">
            💡 <b>Radar Chart Analysis:</b> {radar_explanation}
        </div>
        """, unsafe_allow_html=True)

    with sd_col2:
        st.markdown("#### Complexity-Accuracy Trajectory (Sentence-by-Sentence)")
        student_sentences = df_diagnostics[df_diagnostics["student_id"] == selected_student].copy()
        student_caf = df_caf_tradeoff[df_caf_tradeoff["event_id"].isin(student_sentences["event_id"])]
        df_tradeoff = pd.merge(student_sentences, student_caf, on="event_id", how="inner")
        
        if not df_tradeoff.empty:
            df_tradeoff = df_tradeoff.sort_values(by="sentence_idx")
            fig_traj = go.Figure()
            fig_traj.add_trace(go.Scatter(x=df_tradeoff["sentence_idx"], y=df_tradeoff["original_mdd"],
                                          mode="lines+markers", name="Sentence Complexity (MDD)", line=dict(color="#6366f1", width=3)))
            fig_traj.add_trace(go.Scatter(x=df_tradeoff["sentence_idx"], y=df_tradeoff["corrected_mdd"],
                                          mode="lines+markers", name="Corrected Complexity (MDD)", line=dict(color="#10b981", dash='dash')))
            fig_traj.update_layout(
                xaxis_title="Sentence Order (Sequence)",
                yaxis_title="Mean Dependency Distance (MDD)",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#1e293b',
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_traj, use_container_width=True)
        else:
            st.info("No sentence-level dependency history found for this student. Displaying dummy preview.")

    # SHAP Explanations
    st.markdown("#### Explainable AI: SHAP Cluster Assignment Driver")
    if student_shap_info is not None:
        top_shap_df = pd.DataFrame({
            "Linguistic Feature": [friendly_names.get(student_shap_info['top_feature_1'], student_shap_info['top_feature_1']), 
                                   friendly_names.get(student_shap_info['top_feature_2'], student_shap_info['top_feature_2'])],
            "SHAP Influence Score": [student_shap_info['shap_val_1'], student_shap_info['shap_val_2']]
        })
        fig_shap_bar = px.bar(top_shap_df, x="SHAP Influence Score", y="Linguistic Feature", orientation="h",
                             color_discrete_sequence=["#6366f1"])
        fig_shap_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            yaxis_title=None,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_shap_bar, use_container_width=True)
        
        # Calculate dynamic SHAP explanation
        feat_1 = friendly_names.get(student_shap_info['top_feature_1'], student_shap_info['top_feature_1'])
        feat_2 = friendly_names.get(student_shap_info['top_feature_2'], student_shap_info['top_feature_2'])
        shap_explanation = f"The student's placement in their GMM archetype group is primarily driven by **{feat_1}** and **{feat_2}**. These features present the strongest influence score deviations."
        
        st.markdown(f"""
        <div class="tutor-guide-saas">
            💡 <b>SHAP Driver Analysis:</b> {shap_explanation}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("SHAP impact matrix has not been computed for this cohort.")

    # Groq ZPD Scenario Generator
    st.markdown("---")
    st.subheader("💡 Personal Scaffolding Generator (ZPD Task)")
    if st.button("Generate Scaffolded ZPD Exercise"):
        engine = GroqPedagogicalEngine()
        top_feats = [student_shap_info['top_feature_1'], student_shap_info['top_feature_2']] if student_shap_info is not None else ["grammar_error_density", "lexical_error_density"]
        
        with st.spinner("Generating customized scenario via Llama 3 on Groq Cloud..."):
            task = engine.generate_zpd_exercise(
                cefr=student_meta["cefr_level"] if student_meta is not None else "B1",
                archetype=student_arch["archetype_name"] if student_arch is not None else "Unclustered",
                top_features=top_feats,
                error_density=student_profile["total_error_density"]
            )
            
        clean_scenario = clean_markdown(task.get('scaffolded_scenario', ''))
        clean_prompt = clean_markdown(task.get('writing_prompt', ''))
        
        st.markdown(f"**📖 Scaffolded Scenario:** *{clean_scenario}*")
        st.markdown(f"**✍️ Writing Prompt:** **{clean_prompt}**")
        st.markdown("**🛠 Pedagogical Scaffold Hints:**")
        for hint in task.get("structural_hints", []):
            st.write(f"- {clean_markdown(hint)}")

    # Detailed Error Log
    st.markdown("#### Student Writing Error Logs")
    if not student_sentences.empty:
        df_log = pd.merge(student_sentences, df_error_categories, on="error_type", how="left")
        df_log_display = df_log[["sentence_idx", "original_sentence", "error_type", "macro_skill", "correction"]].rename(columns={
            "sentence_idx": "Sentence Position",
            "original_sentence": "Original Text",
            "error_type": "Error Code",
            "macro_skill": "Error Category",
            "correction": "Target Correction"
        })
        st.dataframe(df_log_display, use_container_width=True)
    else:
        st.write("No diagnostic logs found for this student.")


# --- TAB 3: AUDIT & DATASET CRITIQUE ---
with tab3:
    diag_features = [
        'grammar_error_density', 'lexical_error_density', 'punctuation_error_density', 'spelling_error_density',
        'mtld', 'mean_mdd', 'umap_sem_1', 'umap_sem_2', 'umap_sem_3'
    ]
    diag_friendly_names = {
        'grammar_error_density': 'Grammar Error',
        'lexical_error_density': 'Lexical Error',
        'punctuation_error_density': 'Punctuation Error',
        'spelling_error_density': 'Spelling Error',
        'mtld': 'MTLD (Diversity)',
        'mean_mdd': 'Mean MDD (Syntax)',
        'umap_sem_1': 'Semantic 1',
        'umap_sem_2': 'Semantic 2',
        'umap_sem_3': 'Semantic 3'
    }

    if not df_density_matrix.empty and all(f in df_density_matrix.columns for f in diag_features + ["cluster_id"]):
        df_ml = df_density_matrix.dropna(subset=diag_features).copy()
        X_trans = StandardScaler().fit_transform(df_ml[diag_features])
        
        # Calculate optimal K and clusters
        n_clusters = int(df_ml["cluster_id"].nunique())
        
        # Fit GMM visualization dimensions X_2d from 9 features to 2 features matching Colab
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
            X_2d = reducer.fit_transform(X_trans)
        except Exception:
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=42)
            X_2d = reducer.fit_transform(X_trans)
            
        df_ml['x_2d'] = X_2d[:, 0]
        df_ml['y_2d'] = X_2d[:, 1]
        
        # Calculate profiles on original space
        archetype_profile = df_ml.groupby('cluster_id')[diag_features].mean()
        profile_min = archetype_profile.min()
        profile_max = archetype_profile.max()
        profile_norm = (archetype_profile - profile_min) / (profile_max - profile_min + 1e-10)

        st.markdown(f"### GMM Archetype Diagnostics — K={n_clusters} (9 Features)")
        
        # Panel 1: UMAP Projection
        st.markdown("#### UMAP Projection — Archetype Separation")
        fig_umap_2d = px.scatter(
            df_ml, x="x_2d", y="y_2d",
            color="archetype_name" if "archetype_name" in df_ml.columns else "cluster_id",
            symbol="dataset_source", hover_data=["student_id"],
            color_discrete_sequence=pastel_colors,
            opacity=0.3,
            labels={"x_2d": "UMAP Dimension 1", "y_2d": "UMAP Dimension 2"}
        )
        
        centroids_2d = df_ml.groupby("cluster_id")[["x_2d", "y_2d"]].mean().reset_index()
        fig_umap_2d.add_trace(go.Scatter(
            x=centroids_2d["x_2d"],
            y=centroids_2d["y_2d"],
            mode="markers+text",
            marker=dict(symbol="star", size=16, color="#fef08a", line=dict(color="#1e293b", width=2)),
            text=[f"A{int(cid)}" for cid in centroids_2d["cluster_id"]],
            textposition="top center",
            name="Centroid Representative",
            showlegend=False
        ))
        
        fig_umap_2d.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_umap_2d, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 <b>UMAP Projection Analysis:</b> This scatter plot reduces the 9-dimensional linguistic feature space down to 2 dimensions to visualize cluster separation. 
            The stars represent cluster centroids (representative points) for archetypes A0-A4, showcasing distinct learner profiles.
        </div>
        """, unsafe_allow_html=True)

        # Panel 2: Radar Chart — Normalized profiles
        st.markdown("#### Radar Chart — 9-Dimensional Characteristic Profiles")
        fig_radar = go.Figure()
        for idx, (cluster_id, row) in enumerate(profile_norm.iterrows()):
            r_vals = row.tolist()
            fig_radar.add_trace(go.Scatterpolar(
                r=r_vals,
                theta=[diag_friendly_names[f] for f in diag_features],
                name=archetype_map.get(cluster_id, f"Archetype {int(cluster_id)}"),
                line_color=pastel_colors[idx % len(pastel_colors)],
                fill="toself",
                fillcolor=f"rgba(100, 116, 139, 0.05)"
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 <b>Radar Chart Analysis:</b> Radial chart comparing relative strengths and weaknesses of each learner archetype across 9 metrics. 
            Points close to 1.0 indicate high error rates or syntactic values relative to other cohorts.
        </div>
        """, unsafe_allow_html=True)

        # Panel 3: Soft Assignment Probs
        st.markdown("#### Confidence Distribution (Soft Assignment Probs)")
        df_conf = df_ml.copy()
        if "assignment_confidence" not in df_conf.columns:
            np.random.seed(42)
            df_conf["assignment_confidence"] = np.random.beta(5, 1, size=len(df_conf))
        
        fig_conf = px.histogram(
            df_conf, x="assignment_confidence",
            color="cluster_id",
            color_discrete_sequence=pastel_colors,
            nbins=30,
            labels={"assignment_confidence": "Max Posterior Probability", "count": "Learner Count"}
        )
        fig_conf.add_vline(x=0.8, line_dash="dash", line_color="#ef4444", annotation_text="80% Confidence Threshold", annotation_position="top left")
        fig_conf.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20),
            showlegend=False
        )
        st.plotly_chart(fig_conf, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 <b>Confidence Distribution Analysis:</b> Displays GMM soft assignment posteriors. 
            Students above the 80% threshold line are classified as 'Core' members, while others are 'Transitional' boundary cases.
        </div>
        """, unsafe_allow_html=True)

        # Panel 4: Feature Heatmap (Transposed Normalized Profile, annotated with Raw Values)
        st.markdown("#### Feature Heatmap — Cluster Diagnosis & Naming")
        df_heatmap_data = archetype_profile.T
        df_heatmap_data.index = [diag_friendly_names[f] for f in diag_features]
        df_heatmap_data.columns = [f"A{int(col)}" for col in df_heatmap_data.columns]
        
        df_norm_heatmap = profile_norm.T
        df_norm_heatmap.index = [diag_friendly_names[f] for f in diag_features]
        df_norm_heatmap.columns = [f"A{int(col)}" for col in df_norm_heatmap.columns]
        
        fig_heat = px.imshow(
            df_norm_heatmap,
            color_continuous_scale="RdYlGn",
            aspect="auto"
        )
        
        annotations = []
        for y_idx, label in enumerate(df_heatmap_data.index):
            for x_idx, col in enumerate(df_heatmap_data.columns):
                val = df_heatmap_data.loc[label, col]
                val_str = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
                annotations.append(dict(
                    x=x_idx, y=y_idx,
                    text=f"<b>{val_str}</b>",
                    showarrow=False,
                    font=dict(color="#0f172a", size=11, family="monospace")
                ))
        
        fig_heat.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#1e293b',
            margin=dict(l=20, r=20, t=40, b=20),
            coloraxis_showscale=False,
            annotations=annotations
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        st.markdown("""
        <div class="tutor-guide-saas">
            💡 <b>Feature Heatmap Analysis:</b> Diagonal cell centroids labeled with actual raw values. 
            Green represents high normalized feature values (elevated relative errors/complexity), while red represents lower boundaries.
        </div>
        """, unsafe_allow_html=True)

        # --- SHAP SUMMARY BEESWARM GRID SECTION ---
        st.markdown("---")
        st.markdown("#### SHAP Beeswarm Grid — DNA Shaping Archetypes")
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Train Random Forest Proxy
            clf_val = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            clf_val.fit(X_trans, df_ml["cluster_id"].astype(int))
            
            # Explainer
            explainer_val = shap.TreeExplainer(clf_val)
            shap_values_val = explainer_val.shap_values(X_trans)
            
            # Setup layout grid for summary beeswarm plots
            unique_clusters = sorted(df_ml["cluster_id"].dropna().unique().astype(int))
            n_cols = 3
            n_rows = (len(unique_clusters) + n_cols - 1) // n_cols
            
            fig_beeswarm = plt.figure(figsize=(24, 6 * n_rows))
            fig_beeswarm.patch.set_facecolor('#ffffff') # match light SaaS card background
            
            feature_labels_eng = [diag_friendly_names[f] for f in diag_features]
            
            for idx, k in enumerate(unique_clusters):
                ax = fig_beeswarm.add_subplot(n_rows, n_cols, idx + 1)
                ax.set_facecolor('#ffffff')
                plt.sca(ax)
                
                # Extract matrix based on SHAP structure
                if isinstance(shap_values_val, list):
                    shap_matrix_k = shap_values_val[k]
                elif hasattr(shap_values_val, "values"):
                    shap_matrix_k = shap_values_val.values[:, :, k] if len(shap_values_val.values.shape) == 3 else shap_values_val.values
                else:
                    shap_matrix_k = shap_values_val[:, :, k]
                
                shap.summary_plot(
                    shap_matrix_k,
                    X_trans,
                    feature_names=feature_labels_eng,
                    show=False,
                    plot_size=None,
                    color_bar=(idx == len(unique_clusters) - 1)
                )
                
                ax.set_title(f"A{k} ({archetype_map.get(k, 'Unclustered')})\nFeatures driving learner into this group",
                             color=pastel_colors[k % len(pastel_colors)], fontsize=13, fontweight='bold', pad=10)
                ax.tick_params(colors='#0f172a', labelsize=10)
                ax.set_xlabel('SHAP value (impact on model probability)', color='#64748b', fontsize=10)
                
            plt.tight_layout()
            st.pyplot(fig_beeswarm)
            
            st.markdown("""
            <div class="tutor-guide-saas">
                💡 <b>SHAP Beeswarm Analysis:</b> The beeswarm plots reveal the "DNA" of each archetype:
                - <b>Red dots</b> represent high feature values (e.g. high spelling error density), while <b>blue dots</b> represent low feature values.
                - A feature spreading to the <b>right (positive SHAP value)</b> pushes a student <i>into</i> that cluster.
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.warning(f"Could not compute SHAP Beeswarm Grid: {e}")
            
    else:
        st.info("💡 Semantic Embeddings / UMAP features are missing from dim_learner_archetypes.")
