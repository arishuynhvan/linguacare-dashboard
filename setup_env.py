import os
import subprocess
import sys
from pathlib import Path

def setup_environment():
    """Sets up the initial environment for the Linguacare ITS data pipeline."""
    print("Setting up Linguacare ITS environment...")

    # 1. Download spaCy model
    try:
        import spacy
        if not spacy.util.is_package("en_core_web_sm"):
            print("Downloading spaCy model 'en_core_web_sm'...")
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        else:
            print("spaCy model 'en_core_web_sm' is already installed.")
    except ImportError:
        print("Error: spaCy is not installed. Please run 'pip install -r requirements.txt' first.")
        sys.exit(1)

    # 2. Setup dbt profiles.yml
    dbt_project_dir = Path(__file__).parent / "dbt_project"
    dbt_project_dir.mkdir(exist_ok=True)
    
    profiles_path = dbt_project_dir / "profiles.yml"
    
    # We will use MotherDuck using MD_TOKEN
    # For local DuckDB (testing), it falls back to a local file
    profiles_content = """dbt_linguacare:
  target: dev
  outputs:
    dev:
      type: duckdb
      path: '../linguacare.duckdb'
      extensions:
        - httpfs
        - parquet
      # MotherDuck settings (uncomment and set MD_TOKEN environment variable for cloud)
      # path: 'md:linguacare_db'
      # config_options:
      #   motherduck_token: "{{ env_var('MD_TOKEN', '') }}"
"""
    
    if not profiles_path.exists():
        profiles_path.write_text(profiles_content)
        print(f"Created default dbt profiles.yml at {profiles_path}")
    else:
        print(f"dbt profiles.yml already exists at {profiles_path}")

    # 3. Create necessary data directories
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    print("Environment setup complete.")

if __name__ == "__main__":
    setup_environment()
