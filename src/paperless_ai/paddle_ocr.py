"""
PaddleOCR Processor â€” Deep Layout Pipeline v2
=============================================
3-Layer pipeline hoÃ n chá»‰nh:
  Layer 1: Hybrid Dispatcher (Digital PDF text â†’ bypass OCR)
  Layer 2: Layout Analysis + Specialized Extraction
           - PP-Structure phÃ¢n vÃ¹ng: Title, Text, Table, List
           - SLANet tÃ¡i cáº¥u trÃºc báº£ng biá»ƒu thÃ nh Markdown
           - Reading Order Ä‘Ãºng cho vÄƒn báº£n chia cá»™t
  Layer 3: Qwen2.5 Context-aware Correction
           - Nháº­n diá»‡n loáº¡i tÃ i liá»‡u
           - Number Protection (sá»‘ khÃ´ng bao giá» bá»‹ Ä‘á»•i)
           - Verify pass
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger("paperless_ai.paddle_ocr")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_paddleocr_available() -> bool:
    try:
        import paddleocr  # noqa: F401
        return True
    except ImportError:
        return False


def _extract_digital_text(pdf_path: Path) -> str:
    """
    Thá»­ trÃ­ch xuáº¥t text layer tá»« PDF gá»‘c (born-digital).
    Tráº£ vá» chuá»—i rá»—ng náº¿u khÃ´ng Ä‘á»§ cháº¥t lÆ°á»£ng hoáº·c lá»—i.
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        pages_text: list[str] = []
        total_chars = 0

        for page_num, page in enumerate(doc):
            text = page.get_text("text").strip()
            total_chars += len(text)
            if text:
                if len(doc) > 1:
                    pages_text.append(f"## Trang {page_num + 1}\n\n{text}")
                else:
                    pages_text.append(text)

        doc.close()

        # Heuristic: â‰¥ 50 kÃ½ tá»±/trang â†’ Ä‘Ã¢y lÃ  Digital PDF
        min_chars = 50 * max(1, len(pages_text))
        if total_chars >= min_chars:
            logger.info(
                "Digital PDF detected: %d chars, %d pages. Bypass OCR.",
                total_chars, len(pages_text),
            )
            return "\n\n---\n\n".join(pages_text)

    except ImportError:
        logger.debug("PyMuPDF (fitz) chÆ°a cÃ i. Bá» qua digital text extraction.")
    except Exception as e:
        logger.debug("Digital text extraction tháº¥t báº¡i: %s", e)

    return ""


# ---------------------------------------------------------------------------
# Region OCR Engine (PaddleOCR cho text thÆ°á»ng)
# ---------------------------------------------------------------------------

_PADDLE_OCR_INSTANCE = None

def _get_paddle_ocr():
    global _PADDLE_OCR_INSTANCE
    if _PADDLE_OCR_INSTANCE is None:
        try:
            from paddleocr import PaddleOCR
            _PADDLE_OCR_INSTANCE = PaddleOCR(
                use_angle_cls=True,
                lang="vi",
                show_log=False,
                use_gpu=False,
                det_db_thresh=0.3,
                rec_algorithm="SVTR_LCNet",
            )
            logger.info("PaddleOCR (Vietnamese) loaded.")
        except Exception as e:
            logger.error("KhÃ´ng thá»ƒ load PaddleOCR: %s", e)
    return _PADDLE_OCR_INSTANCE


def _ocr_region_image(cropped_img) -> str:
    """OCR má»™t vÃ¹ng áº£nh (numpy array), tráº£ vá» text thÃ´."""
    ocr = _get_paddle_ocr()
    if ocr is None or cropped_img is None:
        return ""
    try:
        result = ocr.ocr(cropped_img, cls=True)
        if not result or not result[0]:
            return ""
        lines = []
        sorted_items = sorted(result[0], key=lambda x: x[0][0][1])
        for item in sorted_items:
            text, conf = item[1]
            if conf >= 0.45 and text.strip():
                lines.append(text.strip())
        return "\n".join(lines)
    except Exception as e:
        logger.warning("OCR region lá»—i: %s", e)
        return ""


# ---------------------------------------------------------------------------
# PaddleOCR Processor v2
# ---------------------------------------------------------------------------

class PaddleOCRProcessor:
    """
    3-Layer Deep Layout Analysis Pipeline cho OCR tiáº¿ng Viá»‡t.

    Layer 1 (Hybrid): PyMuPDF digital text â†’ bypass náº¿u Ä‘á»§ cháº¥t lÆ°á»£ng
    Layer 2 (Layout): PP-Structure phÃ¢n vÃ¹ng â†’ SLANet báº£ng â†’ PaddleOCR text
    Layer 3 (AI):     Qwen2.5 context-aware correction + number protection
    """

    def __init__(self, lang: str = "vi") -> None:
        self.lang = lang
        self._corrector = None
        self._layout_analyzer = None
        self._table_extractor = None
        self._assembler = None

    # ------------------------------------------------------------------
    # Lazy loaders
    # ------------------------------------------------------------------

    def _get_corrector(self):
        if self._corrector is None:
            try:
                from paperless.config import OcrCorrectionConfig
                from paperless_ai.vietnamese_corrector import VietnameseOcrCorrector

                cfg = OcrCorrectionConfig()
                if not cfg.correction_enabled:
                    return None

                self._corrector = VietnameseOcrCorrector(
                    chunk_size=500,
                    delay_between_chunks=0.2,
                    verify_pass=True,
                )
            except Exception as e:
                logger.warning("KhÃ´ng khá»Ÿi táº¡o Ä‘Æ°á»£c corrector: %s", e)
        return self._corrector

    def _get_layout_analyzer(self):
        if self._layout_analyzer is None:
            try:
                from paperless_ai.layout_analyzer import LayoutAnalyzer
                self._layout_analyzer = LayoutAnalyzer.get_instance()
            except Exception as e:
                logger.warning("KhÃ´ng khá»Ÿi táº¡o Ä‘Æ°á»£c LayoutAnalyzer: %s", e)
        return self._layout_analyzer

    def _get_table_extractor(self):
        if self._table_extractor is None:
            try:
                from paperless_ai.table_extractor import TableExtractor
                self._table_extractor = TableExtractor()
            except Exception as e:
                logger.warning("KhÃ´ng khá»Ÿi táº¡o Ä‘Æ°á»£c TableExtractor: %s", e)
        return self._table_extractor

    def _get_assembler(self, page_height: int = 1400):
        try:
            from paperless_ai.markdown_assembler import MarkdownAssembler
            return MarkdownAssembler(page_height=page_height)
        except Exception as e:
            logger.warning("KhÃ´ng khá»Ÿi táº¡o Ä‘Æ°á»£c MarkdownAssembler: %s", e)
            return None

    # ------------------------------------------------------------------
    # Layer 2: Xá»­ lÃ½ má»™t trang áº£nh
    # ------------------------------------------------------------------

    def _process_image_page(self, image_path: Path) -> str:
        """
        Xá»­ lÃ½ má»™t trang áº£nh qua layout analysis + specialized extraction.
        Tráº£ vá» Markdown thÃ´ cá»§a trang.
        """
        try:
            import cv2
            img = cv2.imread(str(image_path))
            if img is None:
                logger.error("KhÃ´ng Ä‘á»c Ä‘Æ°á»£c áº£nh: %s", image_path)
                return self._fallback_ocr_image(image_path)
            page_h, page_w = img.shape[:2]
        except Exception:
            return self._fallback_ocr_image(image_path)

        analyzer = self._get_layout_analyzer()
        table_extractor = self._get_table_extractor()
        assembler = self._get_assembler(page_height=page_h)

        if analyzer is None or assembler is None:
            return self._fallback_ocr_image(image_path)

        # PhÃ¢n tÃ­ch layout
        regions = analyzer.analyze(image_path)
        logger.debug("Layout: %d regions trÃªn trang %s", len(regions), image_path.name)

        # OCR/extract tá»«ng region
        from paperless_ai.layout_analyzer import RegionType
        from paperless_ai.markdown_assembler import ContentRegion

        content_regions: list[ContentRegion] = []
        for region in regions:
            cropped = analyzer.crop_region(image_path, region)

            if region.region_type == RegionType.TABLE:
                # SLANet tÃ¡i cáº¥u trÃºc báº£ng
                if table_extractor and cropped is not None:
                    content = table_extractor.extract(cropped)
                else:
                    content = _ocr_region_image(cropped)

            elif region.region_type == RegionType.FIGURE:
                content = f"![HÃ¬nh áº£nh táº¡i vá»‹ trÃ­ {region.x1},{region.y1}]"

            elif region.region_type in (RegionType.HEADER, RegionType.FOOTER):
                # Bá» qua header/footer
                content = ""

            else:
                # Text, Title, List â†’ PaddleOCR
                content = _ocr_region_image(cropped) if cropped is not None else ""

            content_regions.append(ContentRegion(region=region, content=content))

        return assembler.assemble(content_regions)

    def _fallback_ocr_image(self, image_path: Path) -> str:
        """
        Fallback: DÃ¹ng PaddleOCR thÃ´ng thÆ°á»ng (khÃ´ng layout analysis).
        Sáº¯p xáº¿p text theo Y-coordinate.
        """
        ocr = _get_paddle_ocr()
        if ocr is None:
            return ""
        try:
            result = ocr.ocr(str(image_path), cls=True)
            if not result or not result[0]:
                return ""
            lines = []
            for page in result:
                if not page:
                    continue
                sorted_items = sorted(page, key=lambda x: x[0][0][1])
                for item in sorted_items:
                    text, conf = item[1]
                    if conf >= 0.45 and text.strip():
                        lines.append(text.strip())
            return "\n".join(lines)
        except Exception as e:
            logger.error("Fallback OCR lá»—i: %s", e)
            return ""

    # ------------------------------------------------------------------
    # Public API: extract tá»« image / PDF
    # ------------------------------------------------------------------

    def extract_from_image(self, image_path: Path) -> Optional[str]:
        """Xá»­ lÃ½ má»™t file áº£nh qua full pipeline."""
        logger.info("Processing image: %s", image_path.name)
        return self._process_image_page(image_path)

    def extract_from_pdf(self, pdf_path: Path) -> str:
        """
        Xá»­ lÃ½ PDF:
        1. Thá»­ trÃ­ch xuáº¥t Digital Text (PyMuPDF) trÆ°á»›c.
        2. Náº¿u khÃ´ng Ä‘á»§ cháº¥t lÆ°á»£ng â†’ Scan OCR tá»«ng trang.
        """
        # Layer 1: Digital PDF bypass
        digital_text = _extract_digital_text(pdf_path)
        if digital_text:
            return digital_text

        # Layer 2: Scan PDF â†’ OCR tá»«ng trang
        logger.info("Scan PDF detected. Running Layout OCR pipeline...")
        try:
            from pdf2image import convert_from_path
        except ImportError:
            logger.error("pdf2image chÆ°a cÃ i. CÃ i: pip install pdf2image")
            return ""

        try:
            images = convert_from_path(str(pdf_path), dpi=300, fmt="png")
        except Exception as e:
            logger.error("pdf2image convert lá»—i: %s", e)
            return ""

        pages_text: list[str] = []
        with tempfile.TemporaryDirectory(prefix="paddle-layout-") as tmpdir:
            for i, img in enumerate(images):
                img_path = Path(tmpdir) / f"page_{i:03d}.png"
                img.save(str(img_path), "PNG")
                page_text = self._process_image_page(img_path)
                if page_text:
                    if len(images) > 1:
                        pages_text.append(f"## Trang {i + 1}\n\n{page_text}")
                    else:
                        pages_text.append(page_text)
                logger.debug("Layout OCR: trang %d/%d xong.", i + 1, len(images))

        return "\n\n---\n\n".join(pages_text)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process(self, file_path: Path, mime_type: str) -> str:
        """
        Pipeline Ä‘áº§y Ä‘á»§:
          OCR (Layer 1+2) â†’ Qwen2.5 Correction (Layer 3)
        """
        logger.info("PaddleOCR v2 processing: %s", file_path.name)

        # Layer 1+2: OCR vá»›i layout analysis
        if mime_type == "application/pdf":
            markdown = self.extract_from_pdf(file_path)
        else:
            markdown = self.extract_from_image(file_path) or ""

        if not markdown:
            logger.warning("KhÃ´ng trÃ­ch xuáº¥t Ä‘Æ°á»£c text tá»«: %s", file_path.name)
            return ""

        logger.info("OCR extracted %d chars from %s", len(markdown), file_path.name)

        # Layer 3: Qwen2.5 context-aware correction
        corrector = self._get_corrector()
        if corrector is not None:
            try:
                logger.info("Qwen2.5 structured correction báº¯t Ä‘áº§u...")
                # DÃ¹ng correct_structured Ä‘á»ƒ báº£o toÃ n layout Markdown
                markdown = corrector.correct_structured(markdown)
                logger.info("Qwen2.5 correction hoÃ n thÃ nh.")
            except Exception as e:
                logger.error("Qwen correction lá»—i, giá»¯ nguyÃªn káº¿t quáº£ OCR: %s", e)

        return markdown
