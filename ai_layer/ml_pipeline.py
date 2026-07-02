import duckdb
import os
import sys
import numpy as np
import pandas as pd
import spacy
from pathlib import Path
from dotenv import load_dotenv
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier
from sentence_transformers import SentenceTransformer
import umap
import shap
from sklearn.preprocessing import StandardScaler
import joblib


load_dotenv()

# --- Helper Functions for NLP Metrics ---

def calculate_mdd(doc):
    """Calculates Mean Dependency Distance (MDD) of a spaCy parsed sentence."""
    distances = []
    for token in doc:
        if token.pos_ not in ["PUNCT", "SPACE"]:
            # Distance from token to its head (governor)
            dist = abs(token.i - token.head.i)
            distances.append(dist)
    if not distances:
        return 0.0
    return sum(distances) / len(distances)

def calculate_mtld(tokens, threshold=0.72):
    """Natively calculates Measure of Textual Lexical Diversity (MTLD)."""
    def mtld_vector(toks):
        if not toks:
            return 0.0
        factors = 0
        now_ttr = 1.0
        types = set()
        tokens_count = 0
        for t in toks:
            types.add(t)
            tokens_count += 1
            now_ttr = len(types) / tokens_count
            if now_ttr < threshold:
                factors += 1
                types = set()
                tokens_count = 0
        if tokens_count > 0:
            excess = (1.0 - now_ttr) / (1.0 - threshold)
            factors += excess
        if factors == 0:
            return len(toks)
        return len(toks) / factors
    
    forward = mtld_vector(tokens)
    backward = mtld_vector(list(reversed(tokens)))
    if forward == 0 or backward == 0:
        return 0.0
    return (forward + backward) / 2.0


class LITSMLPipeline:
    def __init__(self):
        md_token = os.environ.get("MD_TOKEN")
        if md_token:
            self.db_path = "md:linguacare_db"
        else:
            paths = ["auto-pipeline/linguacare.duckdb", "linguacare.duckdb"]
            self.db_path = next((p for p in paths if os.path.exists(p)), "linguacare.duckdb")
            
        print(f"Connecting to database: {self.db_path}")
        self.con = duckdb.connect(self.db_path)
        
        # Load NLP resources
        print("Loading spaCy and SBERT models...")
        self.nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "textcat", "custom"])
        self.sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

    def run_caf_feature_engineering(self):
        """Calculates MDD, Delta MDD, and MTLD for all students and sentences."""
        print("Starting Cognitive Complexity (CAF) feature engineering...")
        
        # 1. Fetch sentences
        df_sentences = self.con.execute("""
            SELECT event_id, doc_id, student_id, dataset_source, original_sentence, correction 
            FROM main_gold.fact_sentence_diagnostics;
        """).df()
        
        if df_sentences.empty:
            print("No sentences found in fact_sentence_diagnostics. Execute Bronze/Silver ETL first.")
            return
            
        print(f"Processing {len(df_sentences)} sentences with spaCy parallel pipe...")
        orig_texts = df_sentences["original_sentence"].tolist()
        corr_texts = [row["correction"] if row["correction"] else "" for _, row in df_sentences.iterrows()]
        
        orig_mdds = []
        for doc in self.nlp.pipe(orig_texts, batch_size=2000, n_process=1):
            orig_mdds.append(calculate_mdd(doc))
            
        corr_mdds = []
        for i, (doc, text) in enumerate(zip(self.nlp.pipe(corr_texts, batch_size=2000, n_process=1), corr_texts)):
            if text == "":
                corr_mdds.append(orig_mdds[i])
            else:
                corr_mdds.append(calculate_mdd(doc))
                
        df_sentences["original_mdd"] = orig_mdds
        df_sentences["corrected_mdd"] = corr_mdds
        df_sentences["delta_mdd"] = df_sentences["corrected_mdd"] - df_sentences["original_mdd"]
        
        df_caf = df_sentences[["event_id", "original_mdd", "corrected_mdd", "delta_mdd"]]
        
        # Save to main_gold.fact_caf_tradeoff
        self.con.execute("CREATE OR REPLACE TABLE main_gold.fact_caf_tradeoff AS SELECT * FROM df_caf;")
        print("Successfully uploaded fact_caf_tradeoff to Lakehouse.")

        # 2. Fetch full student essays for Lexical Diversity (MTLD)
        print("Calculating Lexical Diversity (MTLD) per student...")
        df_docs = self.con.execute("""
            SELECT student_id, dataset_source, string_agg(raw_text, ' ') as full_text
            FROM (
                SELECT matric AS student_id, 'nucle' AS dataset_source, raw_text FROM main_bronze.brz_nucle_docs
                UNION ALL
                SELECT userid AS student_id, 'bea19' AS dataset_source, text_content AS raw_text FROM main_bronze.brz_bea19_metadata
            ) GROUP BY student_id, dataset_source;
        """).df()
        
        texts = [row["full_text"] if row["full_text"] else "" for _, row in df_docs.iterrows()]
        print(f"Parsing {len(df_docs)} student documents sequentially for MTLD...")
        docs = list(self.nlp.pipe(texts, batch_size=500, n_process=1))
        
        mtld_results = []
        for idx, doc in enumerate(docs):
            tokens = [tok.text.lower() for tok in doc if tok.pos_ not in ["PUNCT", "SPACE"]]
            mtld_score = calculate_mtld(tokens)
            mtld_results.append({
                "student_id": df_docs.iloc[idx]["student_id"],
                "dataset_source": df_docs.iloc[idx]["dataset_source"],
                "mtld": mtld_score
            })
            
        df_mtld = pd.DataFrame(mtld_results)
        self.con.execute("CREATE OR REPLACE TABLE main_gold.fact_student_mtld AS SELECT * FROM df_mtld;")
        print("Successfully uploaded fact_student_mtld to Lakehouse.")

    def run_clustering_and_explainability(self):
        """Builds SBERT embeddings, runs UMAP, trains GMM, and extracts SHAP values."""
        print("Starting Learner Archetype Clustering & SHAP Explainability...")
        
        # 1. Fetch unified features
        df_profiles = self.con.execute("""
            SELECT 
                p.student_id, 
                p.dataset_source, 
                p.grammar_error_density, 
                p.lexical_error_density, 
                p.spelling_error_density, 
                p.punctuation_error_density, 
                p.total_error_density,
                COALESCE(m.mtld, 50.0) AS mtld,  -- Default to average MTLD if missing
                COALESCE(avg(c.original_mdd), 0.0) AS mean_mdd
            FROM main_gold.dim_learner_profiles p
            LEFT JOIN main_gold.fact_student_mtld m 
                ON p.student_id = m.student_id AND p.dataset_source = m.dataset_source
            LEFT JOIN main_gold.fact_sentence_diagnostics f 
                ON p.student_id = f.student_id AND p.dataset_source = f.dataset_source
            LEFT JOIN main_gold.fact_caf_tradeoff c 
                ON f.event_id = c.event_id
            GROUP BY 
                p.student_id, p.dataset_source, p.grammar_error_density, 
                p.lexical_error_density, p.spelling_error_density, 
                p.punctuation_error_density, p.total_error_density, m.mtld;
        """).df()
        
        if df_profiles.empty:
            print("No learner profiles found. Run CAF feature engineering first.")
            return

        # 2. Get essay text for SBERT
        df_texts = self.con.execute("""
            SELECT student_id, dataset_source, string_agg(raw_text, ' ') as full_text
            FROM (
                SELECT matric AS student_id, 'nucle' AS dataset_source, raw_text FROM main_bronze.brz_nucle_docs
                UNION ALL
                SELECT userid AS student_id, 'bea19' AS dataset_source, text_content AS raw_text FROM main_bronze.brz_bea19_metadata
            ) GROUP BY student_id, dataset_source;
        """).df()
        
        df_merged = pd.merge(df_profiles, df_texts, on=["student_id", "dataset_source"], how="left")
        df_merged["full_text"] = df_merged["full_text"].fillna("No text submitted.")
        
        # 3. SBERT Embeddings & UMAP Reduction
        print("Generating SBERT embeddings...")
        embeddings = self.sbert_model.encode(df_merged["full_text"].tolist(), show_progress_bar=True)
        
        print("Applying UMAP for dimensionality reduction...")
        # Reduce to 3 components to preserve semantic context without exploding dimensions
        reducer = umap.UMAP(n_components=3, random_state=42)
        umap_embeddings = reducer.fit_transform(embeddings)
        
        df_merged["umap_sem_1"] = umap_embeddings[:, 0]
        df_merged["umap_sem_2"] = umap_embeddings[:, 1]
        df_merged["umap_sem_3"] = umap_embeddings[:, 2]

        # 4. Prepare Feature Matrix for GMM (Scaled 6 Cognitive & Error features)
        clustering_features = [
            "grammar_error_density", "lexical_error_density", 
            "spelling_error_density", "punctuation_error_density", 
            "mtld", "mean_mdd"
        ]
        
        # Scale the features for clustering stability
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_merged[clustering_features].fillna(0).values)

        # 5. Gaussian Mixture Model (GMM) - Train on BEA-2019, Predict on both
        print("Splitting train/test for MLOps validation (FCE/WI+LOCNESS as Train, NUCLE as Test)...")
        train_mask = df_merged["dataset_source"] == "bea19"
        X_train_scaled = X_scaled[train_mask]
        
        # Fit GMM on Train Set
        print("Fitting GMM model...")
        best_gmm = None
        best_bic = np.inf
        # Find optimal components (between 2 and 6)
        for k in range(2, 7):
            gmm = GaussianMixture(n_components=k, covariance_type='full', n_init=10, random_state=42)
            gmm.fit(X_train_scaled)
            bic = gmm.bic(X_train_scaled)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
        
        n_clusters = best_gmm.n_components
        print(f"Optimal cluster count K={n_clusters} selected via BIC.")
        
        # Predict clusters and calculate confidence (Fuzzy learner state)
        clusters = best_gmm.predict(X_scaled)
        df_merged["cluster_id"] = clusters
        probs = best_gmm.predict_proba(X_scaled)
        df_merged["assignment_confidence"] = probs.max(axis=1)
        df_merged["learner_state"] = np.where(df_merged["assignment_confidence"] >= 0.8, "Core", "Transitional")

        # Save GMM model, reducer and scaler
        joblib.dump(best_gmm, "auto-pipeline/ai_layer/gmm_archetype_model.joblib")
        joblib.dump(reducer, "auto-pipeline/ai_layer/umap_reducer.joblib")
        joblib.dump(scaler, "auto-pipeline/ai_layer/scaler.joblib")

        # 6. SHAP Explainability via Random Forest Proxy (Using the same 6 GMM features)
        print("Extracting SHAP feature importances using Random Forest Proxy...")
        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_scaled, clusters)
        
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_scaled)
        
        # Extract top 2 most important features contributing to the cluster for each student
        top_shap_features = []
        for i in range(len(df_merged)):
            student_cluster = clusters[i]
            # SHAP values for the predicted cluster
            student_shap = shap_values[student_cluster][i] if isinstance(shap_values, list) else shap_values[i, :, student_cluster]
            
            # Sort features by absolute SHAP value
            sorted_indices = np.argsort(np.abs(student_shap))[::-1]
            top_feats = [clustering_features[idx] for idx in sorted_indices[:2]]
            top_vals = [float(student_shap[idx]) for idx in sorted_indices[:2]]
            
            top_shap_features.append({
                "student_id": df_merged.iloc[i]["student_id"],
                "dataset_source": df_merged.iloc[i]["dataset_source"],
                "top_feature_1": top_feats[0],
                "shap_val_1": top_vals[0],
                "top_feature_2": top_feats[1],
                "shap_val_2": top_vals[1]
            })

        df_shap = pd.DataFrame(top_shap_features)
        
        # 7. Map Archetype Names based on centroids
        print("Mapping human-readable archetype names based on centroids...")
        centroids = best_gmm.means_
        archetype_map = {}
        for k in range(n_clusters):
            centroid = centroids[k]
            # Check highest dimensions (indexes: 0=grammar, 1=lexical, 2=spelling, 3=punctuation, 4=mtld, 5=mdd)
            if centroid[1] > centroid[0] and centroid[1] > 2.0:
                archetype_map[k] = "Vocabulary-Constrained (Lexical Errors)"
            elif centroid[0] > centroid[1] and centroid[0] > 2.0:
                archetype_map[k] = "Syntactically-Struggling (Grammar Errors)"
            elif centroid[2] > 1.5 or centroid[3] > 1.5:
                archetype_map[k] = "Mechanics-Prone (Spelling/Punctuation Errors)"
            elif centroid[5] > 3.5:
                archetype_map[k] = "Complex Syntactic Explorer (High MDD/Delta)"
            else:
                archetype_map[k] = "Proficient Balanced Writer"

        df_merged["archetype_name"] = df_merged["cluster_id"].map(archetype_map)

        # Upload final datasets
        print("Uploading ML outputs back to Lakehouse...")
        df_archetypes = df_merged[["student_id", "dataset_source", "cluster_id", "archetype_name", "assignment_confidence", "learner_state"]]
        self.con.execute("CREATE OR REPLACE TABLE main_gold.dim_learner_archetypes AS SELECT * FROM df_archetypes;")
        
        df_shap_upload = pd.DataFrame(top_shap_features)
        self.con.execute("CREATE OR REPLACE TABLE main_gold.ai_shap_narrative AS SELECT * FROM df_shap_upload;")
        
        # Save error densities and UMAP coordinates for t-SNE plot
        df_density_matrix = df_merged[[
            "student_id", "dataset_source", "grammar_error_density", "lexical_error_density",
            "spelling_error_density", "punctuation_error_density", "total_error_density",
            "mtld", "mean_mdd", "umap_sem_1", "umap_sem_2", "umap_sem_3", "cluster_id"
        ]]
        self.con.execute("CREATE OR REPLACE TABLE main_gold.fact_error_density_matrix AS SELECT * FROM df_density_matrix;")
        
        print("🎉 AI ML Pipeline execution complete. All tables stored in Gold layer.")

def main():
    pipeline = LITSMLPipeline()
    pipeline.con.execute("SET preserve_insertion_order=false;") # duckdb speed optimization
    pipeline.run_caf_feature_engineering()
    pipeline.run_clustering_and_explainability()

if __name__ == "__main__":
    main()
