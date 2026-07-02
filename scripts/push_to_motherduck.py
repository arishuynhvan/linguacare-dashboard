import duckdb
import os
from dotenv import load_dotenv

def push_to_motherduck():
    print("============================================================")
    print("🚀 PUSHING LOCAL LAKEHOUSE TO MOTHERDUCK")
    print("============================================================")
    
    load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
    token = os.environ.get("MOTHERDUCK_TOKEN")
    
    if not token:
        print("❌ MD_TOKEN not found in .env file.")
        return

    try:
        # Connect to MotherDuck (default DB)
        con = duckdb.connect(f"md:?motherduck_token={token}")
        print("✅ Successfully connected to MotherDuck!")

        # Create the linguacare_db database if it doesn't exist
        print("📦 Creating/Verifying database 'linguacare_db'...")
        con.execute("CREATE DATABASE IF NOT EXISTS linguacare_db;")
        
        # Attach the local database
        local_db_path = os.path.join(os.path.dirname(__file__), '..', 'linguacare.duckdb')
        if not os.path.exists(local_db_path):
            print(f"❌ Local database not found at {local_db_path}")
            return
            
        print("🔗 Attaching local database...")
        con.execute(f"ATTACH '{local_db_path}' AS local_db;")
        
        # Switch to the new MotherDuck DB
        con.execute("USE linguacare_db;")
        
        # Schemas to copy
        schemas = ['main_bronze', 'main_silver', 'main_gold']
        
        for schema in schemas:
            print(f"\n📂 Processing schema: {schema}")
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema};")
            
            # Fetch all tables in this schema from the local DB
            tables = con.execute(f"SELECT table_name FROM duckdb_tables() WHERE database_name='local_db' AND schema_name='{schema}'").fetchall()
            
            for t in tables:
                table_name = t[0]
                print(f"   ⬆️ Uploading {schema}.{table_name}...")
                con.execute(f"CREATE OR REPLACE TABLE {schema}.{table_name} AS SELECT * FROM local_db.{schema}.{table_name};")
                
        print("\n============================================================")
        print("🎉 SUCCESSFULLY UPLOADED ALL DATA TO MOTHERDUCK!")
        print("============================================================")
        print("You can now return to Google Colab and run your ML Notebook!")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")

if __name__ == "__main__":
    push_to_motherduck()
