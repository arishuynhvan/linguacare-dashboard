import os
import shutil
import subprocess
import sys
from pathlib import Path

# Thư mục bin của hf CLI mặc định trên Windows
HF_BIN_DIR = Path.home() / ".local" / "bin"
HF_EXE_PATH = HF_BIN_DIR / "hf.exe"

def install_hf_standalone():
    """Tải và cài đặt standalone hf CLI thông qua install.ps1 chính thức của Hugging Face."""
    print("📦 Đang kiểm tra standalone 'hf' CLI trên hệ thống...")
    
    # Kiểm tra xem hf.exe đã có ở đường dẫn mặc định chưa
    if HF_EXE_PATH.exists():
        print(f"✔️ Tìm thấy 'hf' CLI tại: {HF_EXE_PATH}")
        return True
        
    print("⚠️ Không tìm thấy 'hf' CLI. Bắt đầu tải và cài đặt tự động...")
    try:
        # Chạy script cài đặt ps1 chính thức của Hugging Face
        ps_cmd = [
            "powershell", 
            "-ExecutionPolicy", "ByPass", 
            "-c", 
            "irm https://hf.co/cli/install.ps1 | iex"
        ]
        print(f"Executing: {' '.join(ps_cmd)}")
        result = subprocess.run(ps_cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        
        if HF_EXE_PATH.exists():
            print(f"🎉 Cài đặt standalone 'hf' CLI thành công tại: {HF_EXE_PATH}")
            return True
        else:
            print("❌ Script chạy xong nhưng không tìm thấy file hf.exe tại đường dẫn mặc định.")
            return False
            
    except Exception as e:
        print(f"❌ Lỗi khi tự động cài đặt hf CLI: {e}")
        return False

# Đảm bảo cài đặt các package python cần thiết
def install_python_dependencies():
    print("📦 Đang kiểm tra và cài đặt python-dotenv...")
    try:
        import dotenv
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-dotenv"])
        print("✅ Đã cài đặt xong python-dotenv.")

# Thực thi cài đặt các thành phần cần thiết
install_python_dependencies()
install_hf_standalone()

from dotenv import load_dotenv

# Xác định các thư mục
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
AUTO_PIPELINE_DIR = PROJECT_DIR / "auto-pipeline"
DATA_DIR = AUTO_PIPELINE_DIR / "data"
SCRIPTS_DIR = AUTO_PIPELINE_DIR / "scripts"

# Load environment variables từ file .env
ENV_FILE = AUTO_PIPELINE_DIR / ".env"
if not ENV_FILE.exists():
    ORIGINAL_ENV = PROJECT_DIR / ".env"
    if ORIGINAL_ENV.exists():
        print(f"📄 Sao chép file .env từ {ORIGINAL_ENV} vào {ENV_FILE}")
        shutil.copy(ORIGINAL_ENV, ENV_FILE)
    else:
        print("⚠️ LỖI: Không tìm thấy file .env ở thư mục gốc!")
        sys.exit(1)

load_dotenv(dotenv_path=ENV_FILE)
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("⚠️ LỖI: Chưa cấu hình HF_TOKEN trong file .env!")
    sys.exit(1)

def prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("📂 Đang chuẩn bị thư mục dữ liệu cục bộ...")
    
    # Thư mục nguồn
    nucle_src = PROJECT_DIR / "Data-NUCLE"
    bea19_src = PROJECT_DIR / "Data_bea2019"
    
    # Copy NUCLE
    nucle_dest = DATA_DIR / "Data-NUCLE"
    if nucle_src.exists():
        if not nucle_dest.exists():
            print(f"➡️ Copying NUCLE -> {nucle_dest}")
            shutil.copytree(nucle_src, nucle_dest, dirs_exist_ok=True)
        else:
            # Sync existing files by calling copytree with dirs_exist_ok=True
            print(f"➡️ Syncing NUCLE -> {nucle_dest}")
            shutil.copytree(nucle_src, nucle_dest, dirs_exist_ok=True)
            print(f"✔️ NUCLE synced.")
    else:
        print(f"⚠️ CẢNH BÁO: Không tìm thấy thư mục NUCLE tại {nucle_src}")
        
    # Copy BEA-2019
    bea19_dest = DATA_DIR / "Data_bea2019"
    if bea19_src.exists():
        if not bea19_dest.exists():
            print(f"➡️ Copying BEA-2019 -> {bea19_dest}")
            shutil.copytree(bea19_src, bea19_dest, dirs_exist_ok=True)
        else:
            print(f"➡️ Syncing BEA-2019 -> {bea19_dest}")
            shutil.copytree(bea19_src, bea19_dest, dirs_exist_ok=True)
            print(f"✔️ BEA-2019 synced.")
    else:
        print(f"⚠️ CẢNH BÁO: Không tìm thấy thư mục BEA-2019 tại {bea19_src}")

def run_hf_command(args):
    """Chạy lệnh hf CLI bằng đường dẫn tuyệt đối hoặc fallback sang lệnh PATH."""
    cmd = []
    if HF_EXE_PATH.exists():
        cmd = [str(HF_EXE_PATH)] + args
    else:
        print("⚠️ Không tìm thấy hf.exe ở đường dẫn tuyệt đối, thử gọi lệnh 'hf' toàn cục...")
        cmd = ["hf"] + args
        
    # Thiết lập biến môi trường để ép buộc hf CLI (Python-based binary) dùng encoding UTF-8
    custom_env = os.environ.copy()
    custom_env["PYTHONIOENCODING"] = "utf-8"
    custom_env["PYTHONUTF8"] = "1"
    
    try:
        # Sử dụng encoding="utf-8" và errors="replace" để tránh crash do ký tự unicode đặc biệt trên Windows
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            encoding="utf-8", 
            errors="replace",
            env=custom_env,
            check=True
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        if isinstance(e, subprocess.CalledProcessError):
            print(f"❌ Lỗi thực thi lệnh hf (exit code {e.returncode}):")
            print(f"Stdout: {e.stdout.strip()}")
            print(f"Stderr: {e.stderr.strip()}")
        else:
            print(f"❌ Không tìm thấy lệnh 'hf' trên hệ thống. Vui lòng cài đặt thủ công bằng lệnh:")
            print('   powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"')
        raise e

def sync_to_huggingface():
    bucket_id = "anhvt23416/NUCLE-bucket-clone"
    print("\n🔐 Đang thực hiện đăng nhập vào Hugging Face...")
    try:
        # Đăng nhập
        run_hf_command(["auth", "login", "--token", HF_TOKEN])
        print("✅ Đăng nhập thành công!")
        
        # Kiểm tra thông tin tài khoản
        whoami = run_hf_command(["auth", "whoami"])
        print(f"👤 Tài khoản hiện tại:\n{whoami}")
        
        # Kiểm tra thông tin bucket
        print(f"\n🔍 Đang kiểm tra thông tin Bucket: {bucket_id}...")
        try:
            bucket_info = run_hf_command(["buckets", "info", bucket_id])
            print(f"ℹ️ Thông tin Bucket:\n{bucket_info}")
        except Exception:
            print(f"⚠️ Không lấy được thông tin bucket hoặc bucket chưa được tạo. Thử tạo mới...")
            try:
                run_hf_command(["buckets", "create", bucket_id])
                print(f"✅ Đã tạo mới bucket {bucket_id} thành công!")
            except Exception as create_err:
                print(f"❌ Không thể tạo mới bucket: {create_err}. Hãy kiểm tra xem bucket đã được tạo trên Hugging Face chưa.")
        
        # Đồng bộ file từ data/ lên bucket
        print(f"\n🚀 Đang đồng bộ hóa dữ liệu từ local lên Bucket: {bucket_id}...")
        
        # Dùng lệnh buckets sync
        sync_result = run_hf_command(["buckets", "sync", str(DATA_DIR), f"hf://buckets/{bucket_id}"])
        print(f"🎉 Đồng bộ hóa thành công!\n{sync_result}")
        
        # Liệt kê lại các file trên bucket để đối chứng
        print(f"\n📂 Danh sách file hiện tại trên Bucket:")
        files_list = run_hf_command(["buckets", "list", bucket_id])
        print(files_list)
        
    except Exception as e:
        print(f"❌ Đã xảy ra lỗi trong quá trình đồng bộ: {e}")
        sys.exit(1)

if __name__ == "__main__":
    prepare_data()
    sync_to_huggingface()
