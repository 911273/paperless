"""
Layout Analyzer — PP-Structure Integration
==========================================
Phân tích bố cục tài liệu, phân vùng (Title/Text/Table/List/Figure),
xác định thứ tự đọc (Reading Order) theo thuật toán XY-Cut.

Pipeline:
  1. Nhận vào ảnh (numpy array hoặc đường dẫn file)
  2. Chạy PP-Structure để phân loại vùng
  3. Sắp xếp vùng theo thứ tự đọc (trái→phải, trên→dưới)
  4. Trả về danh sách Region objects có nhãn và vị trí
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("paperless_ai.layout_analyzer")


# ---------------------------------------------------------------------------
# Kiểu vùng (Region Type)
# ---------------------------------------------------------------------------

class RegionType(str, Enum):
    TITLE   = "title"
    TEXT    = "text"
    TABLE   = "table"
    LIST    = "list"
    FIGURE  = "figure"
    HEADER  = "header"
    FOOTER  = "footer"
    UNKNOWN = "unknown"


_LABEL_MAP: dict[str, RegionType] = {
    "title":   RegionType.TITLE,
    "text":    RegionType.TEXT,
    "table":   RegionType.TABLE,
    "list":    RegionType.LIST,
    "figure":  RegionType.FIGURE,
    "header":  RegionType.HEADER,
    "footer":  RegionType.FOOTER,
}


# ---------------------------------------------------------------------------
# Region dataclass
# ---------------------------------------------------------------------------

@dataclass
class Region:
    """Đại diện cho một vùng được phát hiện trong tài liệu."""
    region_type: RegionType
    bbox: tuple[int, int, int, int]   # (x1, y1, x2, y2)
    score: float = 1.0
    raw_data: Any = field(default=None, repr=False)  # dữ liệu gốc từ PP-Structure
    reading_order: int = 0            # thứ tự đọc sau khi sắp xếp

    @property
    def x1(self) -> int: return self.bbox[0]
    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def x2(self) -> int: return self.bbox[2]
    @property
    def y2(self) -> int: return self.bbox[3]
    @property
    def width(self) -> int: return self.x2 - self.x1
    @property
    def height(self) -> int: return self.y2 - self.y1


# ---------------------------------------------------------------------------
# Fallback: Phân tích đơn giản khi PP-Structure chưa sẵn sàng
# ---------------------------------------------------------------------------

def _simple_layout(image_path: Path) -> list[Region]:
    """
    Fallback: Coi toàn bộ ảnh là một vùng Text.
    Được dùng khi PP-Structure không khả dụng.
    """
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            w, h = img.size
        return [Region(
            region_type=RegionType.TEXT,
            bbox=(0, 0, w, h),
            score=1.0,
            reading_order=0,
        )]
    except Exception:
        return [Region(
            region_type=RegionType.TEXT,
            bbox=(0, 0, 1000, 1400),
            score=1.0,
            reading_order=0,
        )]


# ---------------------------------------------------------------------------
# XY-Cut Reading Order
# ---------------------------------------------------------------------------

def _assign_reading_order(regions: list[Region], page_width: int) -> list[Region]:
    """
    Sắp xếp regions theo thứ tự đọc tự nhiên (Reading Order).
    Dùng thuật toán XY-Cut đơn giản:
      - Chia cột: nếu hai regions không overlap theo trục X → thuộc cột khác nhau
      - Trong cùng cột: sắp xếp theo Y (từ trên xuống)
      - Cột trái trước, cột phải sau
    """
    if not regions:
        return regions

    # Xác định mid-point X của trang để phân cột
    mid_x = page_width // 2

    left_col: list[Region] = []
    right_col: list[Region] = []
    full_width: list[Region] = []

    for r in regions:
        # Loại bỏ header/footer khỏi reading order chính
        if r.region_type in (RegionType.HEADER, RegionType.FOOTER):
            full_width.append(r)
            continue

        center_x = (r.x1 + r.x2) // 2
        # Vùng đủ rộng (> 60% trang) → full-width
        if r.width > page_width * 0.6:
            full_width.append(r)
        elif center_x <= mid_x:
            left_col.append(r)
        else:
            right_col.append(r)

    # Sắp xếp trong mỗi cột theo Y
    left_col.sort(key=lambda r: r.y1)
    right_col.sort(key=lambda r: r.y1)
    full_width.sort(key=lambda r: r.y1)

    # Ghép lại: full-width items chen vào đúng vị trí Y của chúng
    ordered: list[Region] = []
    all_with_cols = [(r, "left") for r in left_col] + \
                   [(r, "right") for r in right_col] + \
                   [(r, "full") for r in full_width]
    all_with_cols.sort(key=lambda x: (x[0].y1, 0 if x[1] in ("full", "left") else 1))

    for i, (r, _) in enumerate(all_with_cols):
        r.reading_order = i

    ordered = [r for r, _ in all_with_cols]
    return ordered


# ---------------------------------------------------------------------------
# Hàm kiểm tra PP-Structure có sẵn không
# ---------------------------------------------------------------------------

_PPSTRUCTURE_AVAILABLE: bool | None = None

def _is_ppstructure_available() -> bool:
    global _PPSTRUCTURE_AVAILABLE
    if _PPSTRUCTURE_AVAILABLE is None:
        try:
            from paddleocr import PPStructure  # noqa: F401
            _PPSTRUCTURE_AVAILABLE = True
        except ImportError:
            _PPSTRUCTURE_AVAILABLE = False
    return _PPSTRUCTURE_AVAILABLE


# ---------------------------------------------------------------------------
# LayoutAnalyzer
# ---------------------------------------------------------------------------

class LayoutAnalyzer:
    """
    Phân tích bố cục tài liệu bằng PP-Structure.
    Fallback sang đơn giản khi thư viện chưa sẵn sàng.
    """

    _instance: "LayoutAnalyzer | None" = None  # singleton

    def __init__(self) -> None:
        self._engine = None
        self._use_fallback = not _is_ppstructure_available()
        if self._use_fallback:
            logger.warning(
                "PP-Structure không khả dụng. Dùng fallback layout đơn giản. "
                "Cài đặt: pip install paddleocr"
            )

    @classmethod
    def get_instance(cls) -> "LayoutAnalyzer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_engine(self):
        """Lazy-load PPStructure engine."""
        if self._engine is not None:
            return self._engine
        if self._use_fallback:
            return None
        try:
            from paddleocr import PPStructure
            self._engine = PPStructure(
                lang="vi",
                show_log=False,
                use_gpu=False,
                layout=True,
                table=True,
                ocr=True,
                structure_version="PP-StructureV2",
            )
            logger.info("PP-Structure engine loaded successfully.")
        except Exception as e:
            logger.error("Không thể load PP-Structure: %s", e)
            self._use_fallback = True
        return self._engine

    def analyze(self, image_path: Path) -> list[Region]:
        """
        Phân tích một trang ảnh và trả về danh sách Region đã sắp xếp.

        Args:
            image_path: Đường dẫn tới file ảnh trang (PNG/JPG).

        Returns:
            Danh sách Region đã được sắp xếp theo reading order.
        """
        engine = self._get_engine()

        if engine is None or self._use_fallback:
            logger.debug("Dùng fallback layout cho: %s", image_path)
            regions = _simple_layout(image_path)
            for i, r in enumerate(regions):
                r.reading_order = i
            return regions

        try:
            import cv2
            import numpy as np
            img = cv2.imread(str(image_path))
            if img is None:
                logger.error("Không đọc được ảnh: %s", image_path)
                return _simple_layout(image_path)

            page_h, page_w = img.shape[:2]
            result = engine(img)

            regions: list[Region] = []
            for item in result:
                region_type_str = item.get("type", "unknown").lower()
                region_type = _LABEL_MAP.get(region_type_str, RegionType.UNKNOWN)

                # bbox từ PP-Structure: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
                bbox_raw = item.get("bbox", [0, 0, page_w, page_h])
                if len(bbox_raw) == 4 and isinstance(bbox_raw[0], list):
                    x1 = int(bbox_raw[0][0])
                    y1 = int(bbox_raw[0][1])
                    x2 = int(bbox_raw[2][0])
                    y2 = int(bbox_raw[2][1])
                else:
                    # Format flat [x1, y1, x2, y2]
                    x1, y1, x2, y2 = (int(v) for v in bbox_raw[:4])

                score = float(item.get("score", 1.0))
                region = Region(
                    region_type=region_type,
                    bbox=(x1, y1, x2, y2),
                    score=score,
                    raw_data=item,
                )
                regions.append(region)

            logger.debug(
                "PP-Structure: %d regions detected in %s", len(regions), image_path.name
            )
            return _assign_reading_order(regions, page_w)

        except Exception as e:
            logger.error("PP-Structure analyze lỗi: %s. Dùng fallback.", e)
            return _simple_layout(image_path)

    def crop_region(self, image_path: Path, region: Region):
        """
        Cắt vùng ảnh tương ứng với một Region.
        Trả về numpy array hoặc None nếu lỗi.
        """
        try:
            import cv2
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            x1, y1, x2, y2 = region.bbox
            # Thêm padding nhỏ
            pad = 3
            h, w = img.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            return img[y1:y2, x1:x2]
        except Exception as e:
            logger.warning("Không thể crop region: %s", e)
            return None
