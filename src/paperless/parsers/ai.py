"""
AI Document Parser
==================
Parser OCR sử dụng AI Vision models (Ollama, OpenAI-like).
Khi người dùng chọn OCR Backend = "AI" trong Settings,
parser này được ưu tiên hơn Tesseract.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Self

from django.conf import settings

from paperless.version import __full_version_str__

if TYPE_CHECKING:
    import datetime
    from types import TracebackType

    from paperless.parsers import MetadataEntry
    from paperless.parsers import ParserContext

logger = logging.getLogger("paperless.parsers.ai")

_SUPPORTED_MIME_TYPES: dict[str, str] = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tif",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}


class AIDocumentParser:
    """
    Parses documents using AI Vision models for OCR and text extraction.

    Activated when Settings → OCR Backend is set to 'ai'.
    Falls back gracefully on any error.
    """

    name: str = "Paperless-ngx AI OCR Parser"
    version: str = __full_version_str__
    author: str = "Paperless-ngx AI Contributors"
    url: str = "https://github.com/paperless-ngx/paperless-ngx"

    # ------------------------------------------------------------------
    # Class methods (required by ParserProtocol)
    # ------------------------------------------------------------------

    @classmethod
    def supported_mime_types(cls) -> dict[str, str]:
        return _SUPPORTED_MIME_TYPES

    @classmethod
    def score(
        cls,
        mime_type: str,
        filename: str,
        path: Path | None = None,
    ) -> int | None:
        """
        Trả về điểm cao hơn Tesseract (10) chỉ khi AI backend được bật.
        Bọc trong try/except để không làm crash registry nếu DB chưa sẵn sàng.
        """
        if mime_type not in _SUPPORTED_MIME_TYPES:
            return None
        try:
            from paperless.config import OcrConfig
            cfg = OcrConfig()
            if cfg.ocr_backend == "ai":
                return 30
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Instance lifecycle
    # ------------------------------------------------------------------

    def __init__(self, logging_group: object = None) -> None:
        settings.SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        self._tempdir = Path(
            tempfile.mkdtemp(prefix="paperless-ai-", dir=settings.SCRATCH_DIR),
        )
        self._logging_group = logging_group
        self._text: str | None = None
        self._archive_path: Path | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        shutil.rmtree(self._tempdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Parser attributes (required by consumer)
    # ------------------------------------------------------------------

    @property
    def can_produce_archive(self) -> bool:
        return True

    @property
    def requires_pdf_rendition(self) -> bool:
        return False

    def configure(self, context: ParserContext) -> None:
        pass

    # ------------------------------------------------------------------
    # Core parse logic
    # ------------------------------------------------------------------

    def parse(
        self,
        document_path: Path,
        mime_type: str,
        *,
        produce_archive: bool = True,
    ) -> None:
        """
        Extract text using AI Vision, then run Vietnamese OCR correction.
        Falls back to returning empty string on any error so reprocess
        never breaks the entire pipeline.
        """
        try:
            from paperless_ai.ocr import AIOCRProcessor
            # Đọc ngôn ngữ OCR từ config để tối ưu prompt Markdown
            try:
                from paperless.config import OcrConfig
                lang = OcrConfig().language or "vie+eng"
            except Exception:
                lang = "vie+eng"

            processor = AIOCRProcessor(language=lang)

            if mime_type == "application/pdf":
                self._text = self._parse_pdf(document_path, processor)
            else:
                self._text = processor.extract_text_from_image(document_path)

            # Vietnamese OCR correction
            if self._text:
                self._text = processor.clean_text(self._text)

        except Exception as e:
            logger.error(
                "AIDocumentParser.parse failed for %s: %s",
                document_path,
                e,
                exc_info=True,
            )
            self._text = ""

        # Archive file
        if produce_archive:
            if mime_type == "application/pdf":
                # Dùng file gốc làm archive
                self._archive_path = document_path
            else:
                archive = self._tempdir / "archive.pdf"
                self._create_pdf_from_image(document_path, archive)
                # _create_pdf_from_image sets self._archive_path

    # ------------------------------------------------------------------
    # Output accessors (required by consumer)
    # ------------------------------------------------------------------

    def get_text(self) -> str | None:
        return self._text

    def get_date(self) -> datetime.datetime | None:
        return None

    def get_archive_path(self) -> Path | None:
        return self._archive_path

    def get_thumbnail(self, document_path: Path, mime_type: str) -> Path:
        """
        Tạo thumbnail. Dùng archive PDF nếu có, fallback về file gốc.
        """
        from documents.parsers import make_thumbnail_from_pdf

        source = self._archive_path or document_path
        # make_thumbnail_from_pdf(doc_path, tempdir, logging_group)
        return make_thumbnail_from_pdf(
            source,
            self._tempdir,
            self._logging_group,
        )

    def get_page_count(self, document_path: Path, mime_type: str) -> int | None:
        if mime_type != "application/pdf":
            return 1
        try:
            from paperless.parsers.utils import get_page_count_for_pdf
            return get_page_count_for_pdf(document_path, log=logger)
        except Exception:
            return None

    def extract_metadata(
        self,
        document_path: Path,
        mime_type: str,
    ) -> list[MetadataEntry]:
        if mime_type != "application/pdf":
            return []
        try:
            from paperless.parsers.utils import extract_pdf_metadata
            return extract_pdf_metadata(document_path, log=logger)
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse_pdf(self, pdf_path: Path, processor: AIOCRProcessor) -> str:
        """Convert each PDF page to image and run AI OCR on each."""
        try:
            from pdf2image import convert_from_path
            images = convert_from_path(str(pdf_path))
        except Exception as e:
            logger.error("pdf2image conversion failed: %s", e)
            return ""

        all_text: list[str] = []
        for i, image in enumerate(images):
            temp_image = self._tempdir / f"page_{i}.png"
            try:
                image.save(str(temp_image), "PNG")
                text = processor.extract_text_from_image(temp_image)
                if text:
                    all_text.append(text)
            except Exception as e:
                logger.warning("Failed to process page %d: %s", i + 1, e)

        return "\n\n".join(all_text)

    def _create_pdf_from_image(self, image_path: Path, output_path: Path) -> None:
        """Convert image to a single-page PDF for the archive."""
        try:
            import img2pdf
            with open(output_path, "wb") as f:
                f.write(img2pdf.convert(str(image_path)))
            self._archive_path = output_path
        except ImportError:
            # img2pdf not installed — try PIL fallback
            try:
                from PIL import Image as PILImage
                img = PILImage.open(image_path).convert("RGB")
                img.save(str(output_path), "PDF", resolution=150)
                self._archive_path = output_path
            except Exception as e:
                logger.warning("Cannot create archive PDF from image: %s", e)
                self._archive_path = None
        except Exception as e:
            logger.warning("img2pdf failed: %s", e)
            self._archive_path = None
