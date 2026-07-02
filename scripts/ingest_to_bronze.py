import duckdb
import os
import glob
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables (for MotherDuck token)
load_dotenv()

class RawBronzeIngestion:
    def __init__(self):
        # Default to local duckdb if MD_TOKEN is not set
        md_token = os.environ.get("MD_TOKEN")
        self.db_path = "md:linguacare_db" if md_token else "linguacare.duckdb"
        print(f"Connecting to database: {self.db_path}")
        self.con = duckdb.connect(self.db_path)
        self._init_schemas_and_tables()

    def _init_schemas_and_tables(self):
        """Initializes the main_bronze schema and destination raw tables."""
        self.con.execute("CREATE SCHEMA IF NOT EXISTS main_bronze;")
        
        # 1. NUCLE SGML
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS main_bronze.brz_raw_nucle_sgml (
                file_name VARCHAR,
                raw_content TEXT
            );
        """)

        # 2. NUCLE M2
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS main_bronze.brz_raw_nucle_m2 (
                file_name VARCHAR,
                raw_content TEXT
            );
        """)

        # 3. BEA-2019 JSON
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS main_bronze.brz_raw_bea19_json (
                file_name VARCHAR,
                raw_content TEXT
            );
        """)

        # 4. BEA-2019 M2
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS main_bronze.brz_raw_bea19_m2 (
                file_name VARCHAR,
                raw_content TEXT
            );
        """)

    def _ingest_file_to_table(self, file_path, table_name):
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
        
        file_name = os.path.basename(file_path)
        print(f"Ingesting {file_name} into {table_name}...")
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Escape single quotes for SQL insertion
            content = content.replace("'", "''")
            
            self.con.execute(f"INSERT INTO main_bronze.{table_name} VALUES ('{file_name}', '{content}');")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    def ingest_nucle(self, nucle_dir):
        print("\n--- Ingesting NUCLE Data ---")
        self.con.execute("TRUNCATE TABLE main_bronze.brz_raw_nucle_sgml;")
        self.con.execute("TRUNCATE TABLE main_bronze.brz_raw_nucle_m2;")
        
        sgml_path = nucle_dir / "data" / "nucle3.2.sgml"
        self._ingest_file_to_table(sgml_path, "brz_raw_nucle_sgml")
        
        m2_path = nucle_dir / "data" / "conll14st-preprocessed.m2"
        self._ingest_file_to_table(m2_path, "brz_raw_nucle_m2")

    def ingest_bea19(self, dir_path):
        print(f"\n--- Ingesting BEA-2019 Data from {dir_path.name} ---")
        
        json_dir = dir_path / "json"
        m2_dir = dir_path / "m2"
        
        if json_dir.exists():
            for json_path in glob.glob(str(json_dir / "*.json")):
                self._ingest_file_to_table(json_path, "brz_raw_bea19_json")
                
        if m2_dir.exists():
            for m2_path in glob.glob(str(m2_dir / "*.m2")):
                self._ingest_file_to_table(m2_path, "brz_raw_bea19_m2")

def main():
    project_root = Path(__file__).resolve().parents[2]
    nucle_dir = project_root / "Data-NUCLE"
    bea19_wi_locness_dir = project_root / "Data_bea2019" / "wi+locness"
    bea19_fce_dir = project_root / "Data_bea2019" / "fce"
    
    ingestor = RawBronzeIngestion()
    
    # Empty BEA tables before loop
    ingestor.con.execute("TRUNCATE TABLE main_bronze.brz_raw_bea19_json;")
    ingestor.con.execute("TRUNCATE TABLE main_bronze.brz_raw_bea19_m2;")
    
    ingestor.ingest_nucle(nucle_dir)
    ingestor.ingest_bea19(bea19_wi_locness_dir)
    if bea19_fce_dir.exists():
        ingestor.ingest_bea19(bea19_fce_dir)
    
    print("\n Bronze Raw Ingestion Complete!")
    print("NUCLE SGML files:", ingestor.con.execute("SELECT COUNT(*) FROM main_bronze.brz_raw_nucle_sgml;").fetchone()[0])
    print("NUCLE M2 files:", ingestor.con.execute("SELECT COUNT(*) FROM main_bronze.brz_raw_nucle_m2;").fetchone()[0])
    print("BEA19 JSON files:", ingestor.con.execute("SELECT COUNT(*) FROM main_bronze.brz_raw_bea19_json;").fetchone()[0])
    print("BEA19 M2 files:", ingestor.con.execute("SELECT COUNT(*) FROM main_bronze.brz_raw_bea19_m2;").fetchone()[0])

if __name__ == "__main__":
    main()
