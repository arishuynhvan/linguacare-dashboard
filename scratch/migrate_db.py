import os
from dotenv import load_dotenv
import duckdb

load_dotenv('d:/Documents/Studies/Bachelor/UEL/Sem253/NhaKhoDuLieuVaTichHop_HK3_25_26/Project/auto-pipeline/.env')
md_token = os.environ.get('MD_TOKEN')
conn = duckdb.connect(f'md:linguacare_db?motherduck_token={md_token}')

queries = [
    "CREATE SCHEMA IF NOT EXISTS main_silver;",
    # Migration queries
    "CREATE OR REPLACE TABLE main_silver.slv_bea19_m2_raw AS SELECT * FROM main_bronze.brz_bea19_m2_raw;",
    "CREATE OR REPLACE TABLE main_silver.slv_nucle_m2_raw AS SELECT * FROM main_bronze.brz_nucle_m2_raw;",
    "CREATE OR REPLACE TABLE main_silver.slv_bea19_metadata AS SELECT * FROM main_bronze.brz_bea19_metadata;",
    "CREATE OR REPLACE TABLE main_silver.slv_nucle_docs AS SELECT * FROM main_bronze.brz_nucle_docs;",
    
    # Drop old tables in bronze
    "DROP TABLE IF EXISTS main_bronze.brz_bea19_m2_raw;",
    "DROP TABLE IF EXISTS main_bronze.brz_nucle_m2_raw;",
    "DROP TABLE IF EXISTS main_bronze.brz_bea19_metadata;",
    "DROP TABLE IF EXISTS main_bronze.brz_nucle_docs;",
    "DROP TABLE IF EXISTS main_bronze.bronze_nucle_docs;",
]

for q in queries:
    print(f"Executing: {q}")
    try:
        conn.execute(q)
    except Exception as e:
        print(f"Error: {e}")

print("Migration complete. Verifying silver tables:")
print(conn.execute("SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema = 'main_silver'").df())
