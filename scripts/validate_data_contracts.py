import duckdb
import os
import sys
import pandas as pd
import great_expectations as ge
from pathlib import Path

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')


def validate_contracts():
    print("Checking data contracts using Great Expectations...")
    
    # 1. Connect to DuckDB/MotherDuck
    md_token = os.environ.get("MD_TOKEN")
    db_path = "md:linguacare_db" if md_token else "linguacare.duckdb"
    conn = duckdb.connect(db_path)
    
    try:
        # Load learner profiles into pandas dataframe
        df = conn.execute("SELECT * FROM main_gold.dim_learner_profiles;").df()
    except Exception as e:
        print(f"Error reading dim_learner_profiles: {e}")
        print("Please ensure you have run dbt models first.")
        sys.exit(1)
        
    print(f"Loaded {len(df)} learner profiles. Initiating Great Expectations...")
    
    # Convert to GE DataFrame
    ge_df = ge.from_pandas(df)
    
    # 2. Define Expectations (Data Contracts)
    expectations = [
        # Check column existence
        ge_df.expect_column_to_exist("student_id"),
        ge_df.expect_column_to_exist("grammar_error_density"),
        ge_df.expect_column_to_exist("lexical_error_density"),
        ge_df.expect_column_to_exist("spelling_error_density"),
        ge_df.expect_column_to_exist("punctuation_error_density"),
        ge_df.expect_column_to_exist("total_error_density"),
        
        # Check null values
        ge_df.expect_column_values_to_not_be_null("student_id"),
        ge_df.expect_column_values_to_not_be_null("total_error_density"),
        
        # Check bounds (error density must be between 0 and 100%)
        ge_df.expect_column_values_to_be_between("grammar_error_density", min_value=0, max_value=100),
        ge_df.expect_column_values_to_be_between("lexical_error_density", min_value=0, max_value=100),
        ge_df.expect_column_values_to_be_between("spelling_error_density", min_value=0, max_value=100),
        ge_df.expect_column_values_to_be_between("punctuation_error_density", min_value=0, max_value=100),
        ge_df.expect_column_values_to_be_between("total_error_density", min_value=0, max_value=100),
        
        # Check non-emptiness of table
        ge_df.expect_table_row_count_to_be_between(min_value=1)
    ]
    
    # 3. Analyze Results
    failed = False
    for res in expectations:
        if not res["success"]:
            print(f"❌ Contract Violation: {res['expectation_config']['expectation_type']} failed!")
            print(f"Details: {res['result']}")
            failed = True
            
    if failed:
        print("❌ Data contract verification failed. Stopping AI pipeline execution.")
        sys.exit(1)
        
    print("✅ All Great Expectations data contracts verified successfully. Data is ready for AI Layer.")

if __name__ == "__main__":
    validate_contracts()
