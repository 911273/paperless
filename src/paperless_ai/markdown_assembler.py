"""
Markdown Assembler
==================
Lắp ghép các Region đã được OCR/extract thành một văn bản Markdown
hoàn chỉnh, có cấu trúc phân cấp (Headers, Tables, Lists, Paragraphs).

Pipeline:
  1. Nhận vào danh sách Region (đã có reading_order và text/table content)
  2. Áp dụng định dạng Markdown phù hợp cho từng loại Region
  3. Lắp ghép theo reading_order
  4. Post-processing: loại bỏ khoảng trắng thừa, chuẩn hóa newlines
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from paperless_ai.layout_analyzer import Region, RegionType

logger = logging.getLogger("paperless_ai.markdown_assembler")


# ---------------------------------------------------------------------------
# Region with content
# ---------------------------------------------------------------------------

@dataclass
class ContentRegion:
    """Region đã có nội dung sau khi OCR/extract."""
    region: Region
    content: str = ""

    @property
    def region_type(self) -> RegionType:
        return self.region.region_type

    @property
    def reading_order(self) -> int:
        return self.region.reading_order


# ---------------------------------------------------------------------------
# Title level detection
# ---------------------------------------------------------------------------

def _detect_title_level(text: str, region: Region, page_height: int) -> int:
    """
    Xác định cấp độ tiêu đề (1, 2, 3) dựa trên:
    - Vị trí Y trên trang (càng cao → cấp 1)
    - Độ dài text (ngắn hơn → cấp cao hơn)
    - Kích thước vùng (cao hơn → cấp 1)
    """
    text = text.strip()
    y_ratio = region.y1 / max(page_height, 1)

    # Heuristic: tiêu đề đầu trang (< 20%) và ngắn → H1
    if y_ratio < 0.20 and len(text) < 80:
        return 1

    # Văn bản toàn hoa và ngắn → H2
    if text.isupper() and len(text) < 60:
        return 2

    # Tiêu đề bình thường → H3
    if len(text) < 100:
        return 3

    return 2  # mặc định H2


# ---------------------------------------------------------------------------
# List detection
# ---------------------------------------------------------------------------

_LIST_PATTERNS = [
    re.compile(r"^[\-\•\*\▪\►\✓]\s+"),          # Bullet: -, •, *, etc.
    re.compile(r"^\d+[\.\)]\s+"),                 # Số: 1. hoặc 1)
    re.compile(r"^[a-zA-Z][\.\)]\s+"),            # Chữ cái: a. hoặc a)
]

def _is_list_item(text: str) -> bool:
    return any(p.match(text.strip()) for p in _LIST_PATTERNS)

def _normalize_list_item(text: str) -> str:
    """Chuẩn hóa list item về format Markdown."""
    text = text.strip()
    # Nếu đã có bullet → chuẩn hóa thành "- "
    for p in _LIST_PATTERNS:
        if p.match(text):
            return "- " + p.sub("", text).strip()
    return "- " + text


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _clean_text_region(text: str) -> str:
    """Làm sạch văn bản từ OCR: khoảng trắng, newlines thừa."""
    if not text:
        return ""
    # Chuẩn hóa khoảng trắng trong dòng
    lines = [re.sub(r" {2,}", " ", line) for line in text.split("\n")]
    # Loại bỏ dòng chỉ có whitespace
    lines = [line.strip() for line in lines]
    # Không để quá 2 dòng trống liên tiếp
    result_lines: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                result_lines.append("")
        else:
            blank_count = 0
            result_lines.append(line)
    return "\n".join(result_lines).strip()


def _merge_broken_lines(text: str) -> str:
    """
    Ghép các dòng bị ngắt do OCR chia cột.
    Nếu dòng không kết thúc bằng dấu câu và dòng sau không bắt đầu bằng
    chữ hoa/số → ghép vào cùng đoạn.
    """
    lines = text.split("\n")
    merged: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line:
            merged.append("")
            i += 1
            continue

        # Kiểm tra có thể ghép với dòng tiếp theo không
        if i + 1 < len(lines) and lines[i + 1]:
            next_line = lines[i + 1]
            ends_with_punct = bool(re.search(r"[.!?:;,\|]$", line.rstrip()))
            next_starts_upper = bool(re.match(r"^[A-ZÀÁẢÃẠĂẮẶẲẴẰÂẤẦẨẪẬĐ\d]", next_line))
            next_is_list = _is_list_item(next_line)
            next_is_md = next_line.startswith(("#", "|", "```", "---"))

            if not ends_with_punct and not next_starts_upper and not next_is_list and not next_is_md:
                merged.append(line + " " + next_line)
                i += 2
                continue

        merged.append(line)
        i += 1
    return "\n".join(merged)


# ---------------------------------------------------------------------------
# Markdown Assembler
# ---------------------------------------------------------------------------

class MarkdownAssembler:
    """
    Lắp ghép các ContentRegion thành văn bản Markdown hoàn chỉnh.
    """

    def __init__(self, page_height: int = 1400, merge_broken_lines: bool = True) -> None:
        self.page_height = page_height
        self.merge_broken_lines = merge_broken_lines

    def _format_title(self, cr: ContentRegion) -> str:
        text = cr.content.strip()
        if not text:
            return ""
        level = _detect_title_level(text, cr.region, self.page_height)
        prefix = "#" * level
        return f"{prefix} {text}"

    def _format_text(self, cr: ContentRegion) -> str:
        text = _clean_text_region(cr.content)
        if not text:
            return ""
        if self.merge_broken_lines:
            text = _merge_broken_lines(text)
        return text

    def _format_table(self, cr: ContentRegion) -> str:
        """Bảng biểu đã được xử lý bởi TableExtractor → trả về nguyên vẹn."""
        return cr.content.strip()

    def _format_list(self, cr: ContentRegion) -> str:
        lines = cr.content.strip().split("\n")
        result: list[str] = []
        for line in lines:
            if not line.strip():
                result.append("")
                continue
            if _is_list_item(line):
                result.append(_normalize_list_item(line))
            else:
                result.append("- " + line.strip())
        return "\n".join(result)

    def _format_figure(self, cr: ContentRegion) -> str:
        return f"*[Hình ảnh — trang, vị trí: {cr.region.x1},{cr.region.y1}]*"

    def _format_header_footer(self, cr: ContentRegion) -> str:
        """Header/footer: bỏ qua hoặc hiển thị như comment."""
        return ""  # Mặc định bỏ qua header/footer

    def _format_region(self, cr: ContentRegion) -> str:
        """Dispatch định dạng theo loại region."""
        match cr.region_type:
            case RegionType.TITLE | RegionType.HEADER:
                return self._format_title(cr)
            case RegionType.TEXT | RegionType.UNKNOWN:
                return self._format_text(cr)
            case RegionType.TABLE:
                return self._format_table(cr)
            case RegionType.LIST:
                return self._format_list(cr)
            case RegionType.FIGURE:
                return self._format_figure(cr)
            case RegionType.FOOTER:
                return self._format_header_footer(cr)
            case _:
                return self._format_text(cr)

    def assemble(self, content_regions: list[ContentRegion]) -> str:
        """
        Lắp ghép danh sách ContentRegion thành Markdown hoàn chỉnh.

        Args:
            content_regions: Danh sách region đã có nội dung, đã sắp xếp
                             theo reading_order.

        Returns:
            Chuỗi Markdown hoàn chỉnh.
        """
        # Sắp xếp lại theo reading_order (phòng trường hợp chưa sắp xếp)
        sorted_regions = sorted(content_regions, key=lambda cr: cr.reading_order)

        parts: list[str] = []
        prev_type: RegionType | None = None

        for cr in sorted_regions:
            if not cr.content.strip():
                continue

            formatted = self._format_region(cr)
            if not formatted:
                continue

            # Thêm khoảng trống phù hợp giữa các region
            if parts:
                # Trước tiêu đề → 2 dòng trống
                if cr.region_type == RegionType.TITLE:
                    parts.append("\n")
                # Trước bảng → 1 dòng trống
                elif cr.region_type == RegionType.TABLE:
                    if prev_type != RegionType.TABLE:
                        parts.append("")
                # Các loại khác → 1 dòng trống
                else:
                    parts.append("")

            parts.append(formatted)
            prev_type = cr.region_type

        result = "\n".join(parts)
        # Post-processing cuối: chuẩn hóa multiple newlines
        result = re.sub(r"\n{3,}", "\n\n", result)
        return result.strip()

    def assemble_pages(
        self,
        pages: list[list[ContentRegion]],
        separator: str = "\n\n---\n\n",
    ) -> str:
        """
        Lắp ghép nhiều trang thành một văn bản Markdown dài.

        Args:
            pages: Danh sách các trang, mỗi trang là danh sách ContentRegion.
            separator: Dấu phân cách giữa các trang.

        Returns:
            Markdown hoàn chỉnh của tất cả các trang.
        """
        page_texts: list[str] = []
        for i, page_regions in enumerate(pages):
            page_text = self.assemble(page_regions)
            if page_text:
                if len(pages) > 1:
                    page_texts.append(f"## Trang {i + 1}\n\n{page_text}")
                else:
                    page_texts.append(page_text)

        return separator.join(page_texts)
