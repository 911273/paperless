"""
Table Extractor — SLANet Table Reconstruction
==============================================
Trích xuất bảng biểu từ vùng ảnh và tái cấu trúc thành Markdown Table.

Pipeline:
  1. Nhận vào ảnh của vùng bảng (cropped image)
  2. Dùng SLANet (PP-Structure table model) để nhận diện cấu trúc ô
  3. OCR từng ô bảng
  4. Tái cấu trúc thành Markdown Table chuẩn

Fallback: Nếu SLANet không khả dụng, dùng PaddleOCR thông thường
để OCR text trong vùng bảng, sắp xếp theo heuristic tọa độ.
"""
from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger("paperless_ai.table_extractor")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_cell(text: str) -> str:
    """Làm sạch nội dung ô bảng."""
    if not text:
        return ""
    text = text.strip()
    # Escape dấu | trong nội dung ô để không phá vỡ Markdown table
    text = text.replace("|", "\\|")
    # Chuẩn hóa khoảng trắng thừa
    text = re.sub(r"\s+", " ", text)
    return text


def _build_markdown_table(rows: list[list[str]]) -> str:
    """
    Chuyển danh sách hàng thành chuỗi Markdown Table.

    Args:
        rows: Danh sách các hàng, mỗi hàng là danh sách chuỗi ô.

    Returns:
        Chuỗi Markdown table hợp lệ.
    """
    if not rows:
        return ""

    # Cân bằng số cột
    max_cols = max(len(row) for row in rows) if rows else 0
    if max_cols == 0:
        return ""

    normalized: list[list[str]] = []
    for row in rows:
        padded = row + [""] * (max_cols - len(row))
        normalized.append([_normalize_cell(c) for c in padded])

    # Xây dựng Markdown
    lines: list[str] = []

    # Hàng tiêu đề (hàng đầu)
    header = normalized[0]
    lines.append("| " + " | ".join(header) + " |")
    # Dòng phân cách
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    # Các hàng dữ liệu
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _validate_markdown_table(table_md: str) -> str:
    """
    Kiểm tra và sửa lỗi nhỏ trong Markdown table.
    Đảm bảo mỗi hàng có cùng số cột.
    """
    lines = [l.strip() for l in table_md.strip().split("\n") if l.strip()]
    if len(lines) < 2:
        return table_md

    # Đếm số cột từ hàng header
    header_cols = lines[0].count("|") - 1
    if header_cols <= 0:
        return table_md

    fixed: list[str] = []
    for i, line in enumerate(lines):
        if i == 1:  # Dòng separator
            fixed.append("| " + " | ".join(["---"] * header_cols) + " |")
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        # Cân bằng số cột
        while len(cols) < header_cols:
            cols.append("")
        cols = cols[:header_cols]
        fixed.append("| " + " | ".join(cols) + " |")

    return "\n".join(fixed)


# ---------------------------------------------------------------------------
# OCR-based fallback table extraction
# ---------------------------------------------------------------------------

def _ocr_based_table(cropped_img, paddle_ocr_instance) -> str:
    """
    Fallback: Dùng PaddleOCR để lấy text + bounding boxes trong vùng bảng,
    rồi sắp xếp theo lưới (grid) dựa trên tọa độ.
    """
    if cropped_img is None:
        return ""

    try:
        result = paddle_ocr_instance.ocr(cropped_img, cls=True)
        if not result or not result[0]:
            return ""

        items = result[0]  # list of [box, (text, conf)]
        if not items:
            return ""

        # Lấy tất cả text + vị trí
        cells: list[dict] = []
        for item in items:
            box, (text, conf) = item
            if conf < 0.4 or not text.strip():
                continue
            y_center = (box[0][1] + box[2][1]) / 2
            x_center = (box[0][0] + box[2][0]) / 2
            cells.append({
                "text": text.strip(),
                "y": y_center,
                "x": x_center,
            })

        if not cells:
            return ""

        # Phân hàng theo clustering Y (tolerance = 20px)
        cells.sort(key=lambda c: c["y"])
        tolerance = 20
        rows: list[list[dict]] = []
        current_row: list[dict] = [cells[0]]
        for cell in cells[1:]:
            if abs(cell["y"] - current_row[-1]["y"]) <= tolerance:
                current_row.append(cell)
            else:
                rows.append(sorted(current_row, key=lambda c: c["x"]))
                current_row = [cell]
        rows.append(sorted(current_row, key=lambda c: c["x"]))

        # Chuyển thành list[list[str]]
        text_rows = [[c["text"] for c in row] for row in rows]
        return _build_markdown_table(text_rows)

    except Exception as e:
        logger.error("OCR-based table fallback lỗi: %s", e)
        return ""


# ---------------------------------------------------------------------------
# SLANet Table Extractor
# ---------------------------------------------------------------------------

class TableExtractor:
    """
    Tái cấu trúc bảng biểu từ ảnh thành Markdown Table.
    Dùng SLANet (PP-Structure) nếu có, fallback sang OCR heuristic.
    """

    _ocr_instance = None

    def __init__(self) -> None:
        self._structure_engine = None
        self._slaner_available = self._check_slaner()

    def _check_slaner(self) -> bool:
        try:
            from paddleocr import PPStructure  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_structure_engine(self):
        """Lazy-load PPStructure dành cho table."""
        if self._structure_engine is not None:
            return self._structure_engine
        if not self._slaner_available:
            return None
        try:
            from paddleocr import PPStructure
            self._structure_engine = PPStructure(
                lang="vi",
                show_log=False,
                use_gpu=False,
                layout=False,
                table=True,
                ocr=True,
                structure_version="PP-StructureV2",
            )
            logger.info("SLANet table engine loaded.")
        except Exception as e:
            logger.error("Không thể load SLANet: %s", e)
            self._slaner_available = False
        return self._structure_engine

    def _get_ocr(self):
        """Lazy-load PaddleOCR singleton cho fallback."""
        if TableExtractor._ocr_instance is None:
            try:
                from paddleocr import PaddleOCR
                TableExtractor._ocr_instance = PaddleOCR(
                    use_angle_cls=True,
                    lang="vi",
                    show_log=False,
                    use_gpu=False,
                )
            except Exception as e:
                logger.error("Không thể load PaddleOCR: %s", e)
        return TableExtractor._ocr_instance

    def extract(self, cropped_img: Any, context_text: str = "") -> str:
        """
        Trích xuất bảng từ ảnh đã crop và trả về Markdown Table.

        Args:
            cropped_img: numpy array ảnh vùng bảng.
            context_text: Văn bản ngữ cảnh (không dùng hiện tại, dự phòng).

        Returns:
            Chuỗi Markdown Table hoặc text thô nếu không phải bảng.
        """
        engine = self._get_structure_engine()

        # --- SLANet path ---
        if engine is not None and cropped_img is not None:
            try:
                result = engine(cropped_img)
                if result and len(result) > 0:
                    # PP-Structure table trả về HTML hoặc cell list
                    for item in result:
                        if item.get("type") == "table":
                            res = item.get("res", {})
                            # Thử lấy cell list
                            cell_bbox_list = res.get("cell_bbox", [])
                            rec_res = res.get("rec_res", [])
                            if cell_bbox_list and rec_res:
                                md = self._cells_to_markdown(
                                    cell_bbox_list, rec_res, cropped_img
                                )
                                if md:
                                    return _validate_markdown_table(md)
                            # Thử HTML fallback
                            html = res.get("html", "")
                            if html:
                                md = self._html_to_markdown(html)
                                if md:
                                    return _validate_markdown_table(md)
            except Exception as e:
                logger.warning("SLANet extract lỗi, dùng OCR fallback: %s", e)

        # --- OCR heuristic fallback ---
        logger.debug("Dùng OCR heuristic cho bảng.")
        ocr = self._get_ocr()
        if ocr is not None and cropped_img is not None:
            return _ocr_based_table(cropped_img, ocr)

        return ""

    def _cells_to_markdown(
        self,
        cell_bboxes: list,
        rec_res: list,
        img: Any,
    ) -> str:
        """Chuyển danh sách ô (bounding box + text) thành Markdown table."""
        if not cell_bboxes or not rec_res:
            return ""

        # Gắn text vào từng ô theo thứ tự
        cells: list[dict] = []
        for i, bbox in enumerate(cell_bboxes):
            if i < len(rec_res):
                text = rec_res[i][0] if rec_res[i] else ""
                conf = rec_res[i][1] if rec_res[i] else 0
            else:
                text, conf = "", 0

            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                cells.append({
                    "text": text,
                    "conf": conf,
                    "y": (y1 + y2) / 2,
                    "x": (x1 + x2) / 2,
                })

        if not cells:
            return ""

        # Phân hàng
        cells.sort(key=lambda c: c["y"])
        tolerance = 15
        rows: list[list[dict]] = []
        current: list[dict] = [cells[0]]
        for c in cells[1:]:
            if abs(c["y"] - current[-1]["y"]) <= tolerance:
                current.append(c)
            else:
                rows.append(sorted(current, key=lambda x: x["x"]))
                current = [c]
        rows.append(sorted(current, key=lambda x: x["x"]))

        text_rows = [[c["text"] for c in row] for row in rows]
        return _build_markdown_table(text_rows)

    def _html_to_markdown(self, html: str) -> str:
        """Chuyển HTML table từ SLANet sang Markdown table."""
        try:
            import re
            rows: list[list[str]] = []
            # Tìm tất cả hàng <tr>
            tr_pattern = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
            td_pattern = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
            tag_pattern = re.compile(r"<[^>]+>")

            for tr_match in tr_pattern.finditer(html):
                tr_content = tr_match.group(1)
                cells: list[str] = []
                for td_match in td_pattern.finditer(tr_content):
                    cell_html = td_match.group(1)
                    # Loại bỏ HTML tags
                    cell_text = tag_pattern.sub("", cell_html).strip()
                    cells.append(cell_text)
                if cells:
                    rows.append(cells)

            if rows:
                return _build_markdown_table(rows)
        except Exception as e:
            logger.warning("HTML→Markdown conversion lỗi: %s", e)
        return ""

    def extract_from_file(self, image_path: Path) -> str:
        """
        Trích xuất bảng từ file ảnh (không phải cropped region).
        Dùng khi cần xử lý toàn bộ ảnh chứa bảng.
        """
        try:
            import cv2
            img = cv2.imread(str(image_path))
            if img is None:
                logger.error("Không đọc được file ảnh: %s", image_path)
                return ""
            return self.extract(img)
        except Exception as e:
            logger.error("extract_from_file lỗi: %s", e)
            return ""
