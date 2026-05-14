"""
PaddleOCR Document Parser
=========================
Parser tích hợp PaddleOCR vào pipeline Paperless-ngx.
Được kích hoạt khi Settings → OCR Backend = "paddle".
Score cao hơn Tesseract (10) và AI Vision (30) → ưu tiên cao nhất.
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

logger = logging.getLogger("paperless.parsers.paddle")

_SUPPORTED_MIME_TYPES: dict[str, str] = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tif",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}


class PaddleOCRDocumentParser:
    """
    Parser dùng PaddleOCR để trích xuất văn bản tiếng Việt,
    sau đó Qwen2.5 cleanup & correction.

    Kích hoạt: Settings → OCR Backend = "PaddleOCR (Vietnamese)"
    """

    name: str = "Paperless-ngx PaddleOCR Parser"
    version: str = __full_version_str__
    author: str = "Paperless-ngx AI Contributors"
    url: str = "https://github.com/paperless-ngx/paperless-ngx"

    # ------------------------------------------------------------------
    # Class methods (ParserProtocol)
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
        Score 50 — cao nhất, chỉ kích hoạt khi chọn 'paddle' backend.
        Bọc trong try/except để an toàn khi DB chưa sẵn sàng.
        """
        if mime_type not in _SUPPORTED_MIME_TYPES:
            return None
        try:
            from paperless.config import OcrConfig
            if OcrConfig().ocr_backend == "paddle":
                return 50
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Instance lifecycle
    # ------------------------------------------------------------------

    def __init__(self, logging_group: object = None) -> None:
        settings.SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        self._tempdir = Path(
            tempfile.mkdtemp(prefix="paperless-paddle-", dir=settings.SCRATCH_DIR)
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
    # Parser properties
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
    # Core parse
    # ------------------------------------------------------------------

    def parse(
        self,
        document_path: Path,
        mime_type: str,
        *,
        produce_archive: bool = True,
    ) -> None:
        try:
            from paperless_ai.paddle_ocr import PaddleOCRProcessor
            processor = PaddleOCRProcessor()
            self._text = processor.process(document_path, mime_type)
        except Exception as e:
            logger.error("PaddleOCRDocumentParser.parse lỗi: %s", e, exc_info=True)
            self._text = ""

        # Archive
        if produce_archive:
            if mime_type == "application/pdf":
                self._archive_path = document_path
            else:
                archive = self._tempdir / "archive.pdf"
                self._make_pdf(document_path, archive)

    # ------------------------------------------------------------------
    # Output accessors
    # ------------------------------------------------------------------

    def get_text(self) -> str | None:
        return self._text

    def get_date(self) -> datetime.datetime | None:
        return None

    def get_archive_path(self) -> Path | None:
        return self._archive_path

    def get_thumbnail(self, document_path: Path, mime_type: str) -> Path:
        from documents.parsers import make_thumbnail_from_pdf
        source = self._archive_path or document_path
        return make_thumbnail_from_pdf(source, self._tempdir, self._logging_group)

    def get_page_count(self, document_path: Path, mime_type: str) -> int | None:
        if mime_type != "application/pdf":
            return 1
        try:
            from paperless.parsers.utils import get_page_count_for_pdf
            return get_page_count_for_pdf(document_path, log=logger)
        except Exception:
            return None

    def extract_metadata(self, document_path: Path, mime_type: str) -> list[MetadataEntry]:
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

    def _make_pdf(self, image_path: Path, output_path: Path) -> None:
        """Convert ảnh → PDF cho archive."""
        try:
            import img2pdf
            with open(output_path, "wb") as f:
                f.write(img2pdf.convert(str(image_path)))
            self._archive_path = output_path
        except Exception:
            try:
                from PIL import Image as PILImage
                img = PILImage.open(image_path).convert("RGB")
                img.save(str(output_path), "PDF", resolution=150)
                self._archive_path = output_path
            except Exception as e:
                logger.warning("Không tạo được archive PDF: %s", e)
