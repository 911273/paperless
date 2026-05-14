import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# ThÃªm thÆ° má»¥c src vÃ o PYTHONPATH
REPO_ROOT = Path(r"D:\paperless-ngx\paperless-ngx")
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

# Load biáº¿n mÃ´i trÆ°á»ng tá»« .env
load_dotenv(REPO_ROOT / ".env")

import io
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Set Django environment and setup
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "paperless.settings")
import django
django.setup()

from paperless_ai.vietnamese_corrector import VietnameseOcrCorrector
from paperless.config import OcrCorrectionConfig

def main():
    text = """
QUY CHE CHI TIEU NOI BO
TRUONG BAI HOC BIEN LUC
(Ban hanh kem thea Quye: dinh s6: 36IQD-DHDL ngay 1610112020
cua Hieu truong Truong Dai h9C Dien lice).
HA. NOI 2020
    """

    print("--- VÄ‚N Báº¢N Gá»C (Lá»–I Dáº¤U) ---")
    print(text.strip())
    print("\n--- ÄANG Gá»ŒI QWEN Äá»‚ Sá»¬A Dáº¤U... ---")

    try:
        corrector = VietnameseOcrCorrector()
        result = corrector.correct(text)
        print("\n--- Káº¾T QUáº¢ Tá»ª QWEN ---")
        print(result.strip())
    except Exception as e:
        print("Lá»–I Gá»ŒI QWEN:", e)

if __name__ == "__main__":
    main()
