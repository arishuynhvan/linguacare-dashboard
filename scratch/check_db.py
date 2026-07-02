import os
from dotenv import load_dotenv
import duckdb

load_dotenv('d:/Documents/Studies/Bachelor/UEL/Sem253/NhaKhoDuLieuVaTichHop_HK3_25_26/Project/auto-pipeline/.env')
md_token = os.environ.get('MD_TOKEN')
conn = duckdb.connect(f'md:linguacare_db?motherduck_token={md_token}')
print(conn.execute("SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema IN ('main_bronze', 'main_silver', 'main_gold')").df())
