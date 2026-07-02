import subprocess
import sys
import os
from pathlib import Path

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')


def run_cmd(args, cwd=None):
    cmd_str = " ".join(args)
    print("=" * 60)
    print(f"🚀 Running: {cmd_str}")
    print(f"📁 Working Directory: {cwd or '.'}")
    print("=" * 60)
    try:
        # Use shell=True on Windows for command compatibility (e.g. running 'dbt')
        use_shell = os.name == 'nt'
        subprocess.check_call(args, cwd=cwd, shell=use_shell)
        print("✅ Execution Succeeded!")
        return True
    except Exception as e:
        print(f"❌ Execution Failed: {e}")
        return False

def main():
    project_root = Path(__file__).resolve().parent
    
    # 1. Environment Setup
    if not run_cmd([sys.executable, "setup_env.py"], cwd=project_root):
        print("❌ Pipeline failed at Step 1: Environment Setup.")
        sys.exit(1)
        
    # 2. Ingest to Bronze
    if not run_cmd([sys.executable, "scripts/ingest_to_bronze.py"], cwd=project_root):
        print("❌ Pipeline failed at Step 2: Bronze Ingestion.")
        sys.exit(1)
        
    # 3. Run dbt models (use profiles-dir to point to local profiles.yml)
    # We specify the profile directory so dbt reads the profiles.yml generated in setup_env.py
    if not run_cmd(["dbt", "run", "--profiles-dir", "."], cwd=project_root / "dbt_project"):
        print("❌ Pipeline failed at Step 3: dbt run.")
        sys.exit(1)
        
    # 4. Run dbt tests
    if not run_cmd(["dbt", "test", "--profiles-dir", "."], cwd=project_root / "dbt_project"):
        print("❌ Pipeline failed at Step 4: dbt test.")
        sys.exit(1)
        
    # 5. Validate Data Contracts
    if not run_cmd([sys.executable, "scripts/validate_data_contracts.py"], cwd=project_root):
        print("❌ Pipeline failed at Step 5: Great Expectations Data Contracts.")
        sys.exit(1)
        
    # Note: Step 6 (AI/ML Pipeline) is skipped locally due to high memory/compute requirements.
    # The AI/ML logic has been fully prepared and fixed in ml_notebook.ipynb and ml_notebook_debug.ipynb
    # to be run on Google Colab's free GPU tier.

    print("\n" + "=" * 60)
    print("🎉 LOCAL DATA INTEGRATION PIPELINE SUCCESSFULLY RUN & VERIFIED!")
    print("All tables parsed, transformed, tested, and validated successfully.")
    print("=" * 60)
    print("\n👉 Next steps for the User:")
    print("1. Push your local DuckDB database to MotherDuck using:")
    print("   python scripts/push_to_motherduck.py")
    print("2. Open auto-pipeline/ai_layer/ml_notebook.ipynb in Google Colab.")
    print("3. Enter your MotherDuck Token to run the high-performance AI/SHAP clustering on the cloud.")
    print("4. Start Streamlit locally using: streamlit run auto-pipeline/dashboard/app.py")

if __name__ == "__main__":
    main()
