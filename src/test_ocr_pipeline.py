"""
Test OCR Pipeline v2 - Deep Layout Analysis
============================================
Script kiem tra nhanh toan bo pipeline OCR tieng Viet.
Chay KHONG can Django/Paperless server.

Cach dung:
    python src/test_ocr_pipeline.py [duong_dan_file.pdf]
    python src/test_ocr_pipeline.py                      # dung file mau mac dinh
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Đảm bảo PYTHONPATH đúng để import các module
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ---------------------------------------------------------------------------
# Màu sắc terminal (Windows-safe)
# ---------------------------------------------------------------------------
try:
    import colorama
    colorama.init()
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
except ImportError:
    GREEN = YELLOW = RED = CYAN = BOLD = RESET = ""


def print_header(text: str) -> None:
    print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")


def print_ok(text: str) -> None:
    print(f"{GREEN}  ✓ {text}{RESET}")


def print_warn(text: str) -> None:
    print(f"{YELLOW}  ⚠ {text}{RESET}")


def print_err(text: str) -> None:
    print(f"{RED}  ✗ {text}{RESET}")


def print_info(text: str) -> None:
    print(f"    {text}")


# ---------------------------------------------------------------------------
# Kiểm tra dependencies
# ---------------------------------------------------------------------------

def check_dependencies() -> dict[str, bool]:
    print_header("1. Kiểm tra Dependencies")
    deps = {
        "paddleocr":   False,
        "paddlepaddle": False,
        "fitz (PyMuPDF)": False,
        "pdf2image":   False,
        "cv2 (opencv)": False,
        "PIL (Pillow)": False,
    }

    try:
        import paddleocr  # noqa
        deps["paddleocr"] = True
        print_ok("paddleocr")
    except ImportError:
        print_err("paddleocr — Cài: pip install paddleocr")

    try:
        import paddle  # noqa
        deps["paddlepaddle"] = True
        print_ok("paddlepaddle")
    except ImportError:
        print_err("paddlepaddle — Cài: pip install paddlepaddle")

    try:
        import fitz  # noqa
        deps["fitz (PyMuPDF)"] = True
        print_ok("PyMuPDF (fitz)")
    except ImportError:
        print_warn("PyMuPDF chưa cài. Digital PDF detection bị tắt.")
        print_info("Cài: pip install PyMuPDF")

    try:
        from pdf2image import convert_from_path  # noqa
        deps["pdf2image"] = True
        print_ok("pdf2image")
    except ImportError:
        print_warn("pdf2image chưa cài. PDF scan sẽ không hoạt động.")
        print_info("Cài: pip install pdf2image  (cần Poppler trên Windows)")

    try:
        import cv2  # noqa
        deps["cv2 (opencv)"] = True
        print_ok("opencv-python")
    except ImportError:
        print_warn("opencv-python chưa cài. Layout Analysis bị tắt.")
        print_info("Cài: pip install opencv-python")

    try:
        from PIL import Image  # noqa
        deps["PIL (Pillow)"] = True
        print_ok("Pillow")
    except ImportError:
        print_err("Pillow — Cài: pip install Pillow")

    return deps


# ---------------------------------------------------------------------------
# Test từng module
# ---------------------------------------------------------------------------

def test_layer1_digital_pdf(pdf_path: Path) -> str | None:
    """Test Layer 1: Digital PDF Text Extraction."""
    print_header("2. Layer 1 — Digital PDF Detection (PyMuPDF)")
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        total_chars = sum(len(page.get_text()) for page in doc)
        doc.close()
        min_chars = 50 * max(1, doc.page_count if hasattr(doc, 'page_count') else 1)

        if total_chars >= min_chars:
            print_ok(f"Digital PDF: {total_chars} ký tự tìm thấy → Bypass OCR")
            # Lấy text thực
            from paperless_ai.paddle_ocr import _extract_digital_text
            text = _extract_digital_text(pdf_path)
            if text:
                preview = text[:300].replace("\n", "↵")
                print_info(f"Preview: {preview}...")
                return text
        else:
            print_warn(f"Scan PDF: chỉ có {total_chars} ký tự → Cần OCR")
            return None
    except ImportError:
        print_warn("PyMuPDF không có → Bỏ qua Layer 1")
        return None
    except Exception as e:
        print_err(f"Lỗi: {e}")
        return None


def test_layout_analyzer(pdf_path: Path) -> bool:
    """Test Layout Analyzer."""
    print_header("3. Layout Analyzer — PP-Structure")
    try:
        from paperless_ai.layout_analyzer import LayoutAnalyzer, _is_ppstructure_available

        if _is_ppstructure_available():
            print_ok("PP-Structure: Khả dụng")
        else:
            print_warn("PP-Structure: Không có → Dùng fallback layout đơn giản")

        # Test với ảnh tạm
        try:
            from pdf2image import convert_from_path
            import tempfile
            images = convert_from_path(str(pdf_path), dpi=150, fmt="png", first_page=1, last_page=1)
            if not images:
                print_warn("Không convert được PDF → ảnh")
                return False

            with tempfile.TemporaryDirectory(prefix="test-layout-") as tmpdir:
                img_path = Path(tmpdir) / "test_page.png"
                images[0].save(str(img_path), "PNG")

                t0 = time.time()
                analyzer = LayoutAnalyzer.get_instance()
                regions = analyzer.analyze(img_path)
                elapsed = time.time() - t0

                print_ok(f"Phân tích xong trong {elapsed:.1f}s: {len(regions)} vùng")
                for r in regions:
                    print_info(f"  [{r.reading_order}] {r.region_type.value:8s} "
                               f"bbox=({r.x1},{r.y1},{r.x2},{r.y2}) score={r.score:.2f}")
                return True

        except ImportError:
            print_warn("pdf2image chưa cài → Không test được với PDF. Bỏ qua.")
            return False
    except Exception as e:
        print_err(f"Layout Analyzer lỗi: {e}")
        return False


def test_table_extractor() -> bool:
    """Test Table Extractor với ảnh bảng đơn giản."""
    print_header("4. Table Extractor — SLANet")
    try:
        from paperless_ai.table_extractor import TableExtractor, _build_markdown_table

        # Test _build_markdown_table với dữ liệu mẫu
        sample_rows = [
            ["STT", "Tên hàng hóa", "Đơn vị", "Số lượng", "Đơn giá", "Thành tiền"],
            ["1", "Bàn văn phòng", "Cái", "5", "2.500.000", "12.500.000"],
            ["2", "Ghế xoay", "Cái", "10", "1.200.000", "12.000.000"],
            ["", "Tổng cộng", "", "", "", "24.500.000"],
        ]
        md = _build_markdown_table(sample_rows)
        print_ok("_build_markdown_table hoạt động:")
        for line in md.split("\n"):
            print_info(f"  {line}")

        extractor = TableExtractor()
        print_ok(f"TableExtractor khởi tạo: SLANet={'có' if extractor._slaner_available else 'không có (dùng OCR fallback)'}")
        return True
    except Exception as e:
        print_err(f"Table Extractor lỗi: {e}")
        return False


def test_markdown_assembler() -> bool:
    """Test Markdown Assembler với dữ liệu mẫu."""
    print_header("5. Markdown Assembler")
    try:
        from paperless_ai.layout_analyzer import Region, RegionType
        from paperless_ai.markdown_assembler import ContentRegion, MarkdownAssembler

        assembler = MarkdownAssembler(page_height=1000)

        regions = [
            ContentRegion(
                region=Region(RegionType.TITLE, (100, 50, 700, 100), reading_order=0),
                content="HOA DON GIA TRI GIA TANG",
            ),
            ContentRegion(
                region=Region(RegionType.TEXT, (100, 120, 700, 200), reading_order=1),
                content="Nguoi ban: Cong ty TNHH ABC\nDia chi: 123 duong Le Loi",
            ),
            ContentRegion(
                region=Region(RegionType.TABLE, (100, 220, 700, 400), reading_order=2),
                content="| STT | Tên hàng | Số lượng | Đơn giá |\n| --- | --- | --- | --- |\n| 1 | Bàn | 2 | 2.500.000 |",
            ),
        ]

        result = assembler.assemble(regions)
        print_ok("Markdown Assembler hoạt động:")
        for line in result.split("\n"):
            print_info(f"  {line}")
        return True
    except Exception as e:
        print_err(f"Markdown Assembler lỗi: {e}")
        return False


def test_vietnamese_corrector() -> bool:
    """Test Vietnamese Corrector (rule-based, không cần LLM)."""
    print_header("6. Vietnamese Corrector — Rule-based (Layer 1)")
    try:
        from paperless_ai.vietnamese_corrector import (
            apply_rule_corrections,
            needs_diacritic_restoration,
            _protect_numbers,
            _restore_numbers,
            _detect_doc_type,
        )

        # Test rule corrections
        test_input = "cong ty TNHH thuong mai ,  hoa don gia tri  gia tang so 0001234"
        result = apply_rule_corrections(test_input)
        print_ok(f"Rule corrections:")
        print_info(f"  Input : {test_input}")
        print_info(f"  Output: {result}")

        # Test diacritic detection
        text_missing = "cong ty hop dong thanh toan"
        text_ok = "công ty hợp đồng thanh toán"
        print_ok(f"Diacritic detection:")
        print_info(f"  '{text_missing}' → needs restore: {needs_diacritic_restoration(text_missing)}")
        print_info(f"  '{text_ok}' → needs restore: {needs_diacritic_restoration(text_ok)}")

        # Test number protection
        text_with_nums = "Tổng tiền: 1.250.000 đồng, ngày 12/05/2026, MST 0123456789"
        masked, protected = _protect_numbers(text_with_nums)
        restored = _restore_numbers(masked, protected)
        print_ok(f"Number protection:")
        print_info(f"  Original: {text_with_nums}")
        print_info(f"  Masked  : {masked}")
        print_info(f"  Restored: {restored}")
        print_info(f"  Match   : {'✓ OK' if restored == text_with_nums else '✗ KHÁC NHAU'}")

        # Test doc type detection
        for sample in [
            "hoa don gia tri gia tang so 0001",
            "hop dong mua ban hang hoa",
            "bao cao tai chinh quy 1",
            "van ban thuong",
        ]:
            doc_type = _detect_doc_type(sample)
            print_info(f"  '{sample[:30]}...' → {doc_type}")

        return True
    except Exception as e:
        print_err(f"Vietnamese Corrector lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline(pdf_path: Path) -> bool:
    """Test toàn bộ pipeline với PDF thực."""
    print_header("7. FULL PIPELINE TEST")
    print_info(f"File: {pdf_path}")
    print_info(f"Size: {pdf_path.stat().st_size / 1024:.1f} KB")

    try:
        # Mock Django settings để tránh lỗi import
        import django
        from django.conf import settings
        import os
        if not settings.configured:
            os.environ.setdefault("DJANGO_SETTINGS_MODULE", "paperless.settings")
            django.setup()
    except Exception:
        pass

    try:
        from paperless_ai.paddle_ocr import PaddleOCRProcessor

        processor = PaddleOCRProcessor()
        t0 = time.time()

        mime = "application/pdf"
        result = processor.process(pdf_path, mime)
        elapsed = time.time() - t0

        if result:
            lines = result.split("\n")
            print_ok(f"Hoàn thành trong {elapsed:.1f}s")
            print_ok(f"Output: {len(result)} ký tự, {len(lines)} dòng")
            print()
            print(f"{BOLD}{'─'*60}{RESET}")
            print(f"{BOLD}📄 KẾT QUẢ OCR (500 ký tự đầu):{RESET}")
            print(f"{'─'*60}{RESET}")
            print(result[:500])
            if len(result) > 500:
                print(f"\n{YELLOW}... (còn {len(result)-500} ký tự) ...{RESET}")
            print(f"{'─'*60}{RESET}")

            # Lưu kết quả ra file
            out_file = pdf_path.parent / f"{pdf_path.stem}_ocr_result.md"
            out_file.write_text(result, encoding="utf-8")
            print_ok(f"Kết quả đã lưu: {out_file}")
            return True
        else:
            print_warn("Pipeline chạy xong nhưng không có kết quả (có thể PDF trống).")
            return False

    except Exception as e:
        print_err(f"Pipeline lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test OCR Pipeline v2 — Deep Layout Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python src/test_ocr_pipeline.py
  python src/test_ocr_pipeline.py src/test_doc.pdf
  python src/test_ocr_pipeline.py D:/documents/invoice.pdf
        """,
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=str(SRC_DIR / "test_doc.pdf"),
        help="Đường dẫn file PDF cần test (mặc định: src/test_doc.pdf)",
    )
    parser.add_argument(
        "--skip-full",
        action="store_true",
        help="Chỉ test modules riêng lẻ, không chạy full pipeline",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)

    print(f"\n{BOLD}+==================================================+{RESET}")
    print(f"{BOLD}|  OCR Pipeline v2 - Test Suite                    |{RESET}")
    print(f"{BOLD}|  Deep Layout Analysis + Qwen2.5 Correction        |{RESET}")
    print(f"{BOLD}+==================================================+{RESET}")

    # Kiểm tra file PDF
    if not pdf_path.exists():
        print_err(f"Không tìm thấy file PDF: {pdf_path}")
        print_info("Hãy chỉ định đường dẫn file: python src/test_ocr_pipeline.py <file.pdf>")
        sys.exit(1)

    results: dict[str, bool] = {}

    # Kiểm tra dependencies
    deps = check_dependencies()
    results["dependencies"] = all(deps.values())

    # Test từng module
    results["layer1_digital"] = test_layer1_digital_pdf(pdf_path) is not None
    results["layout_analyzer"] = test_layout_analyzer(pdf_path)
    results["table_extractor"] = test_table_extractor()
    results["markdown_assembler"] = test_markdown_assembler()
    results["vn_corrector"] = test_vietnamese_corrector()

    # Full pipeline
    if not args.skip_full:
        results["full_pipeline"] = test_full_pipeline(pdf_path)

    # Tổng kết
    print_header("📊 Tổng kết")
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for name, ok in results.items():
        if ok:
            print_ok(f"{name}")
        else:
            print_warn(f"{name} — CHƯA HOÀN TOÀN (có thể do thiếu dependency)")

    print()
    if passed == total:
        print(f"{GREEN}{BOLD}  🎉 TẤT CẢ {total}/{total} tests PASS!{RESET}")
    else:
        print(f"{YELLOW}{BOLD}  ⚠  {passed}/{total} tests pass — xem chi tiết bên trên.{RESET}")

    print(f"\n{BOLD}Gợi ý cài đặt dependencies còn thiếu:{RESET}")
    venv_pip = r"D:\paperless-ngx\paperless-ngx\.venv\Scripts\python.exe"
    print(f"  {venv_pip} -m pip install paddlepaddle paddleocr PyMuPDF pdf2image opencv-python Pillow colorama")


if __name__ == "__main__":
    main()
