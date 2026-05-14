"""
AI OCR Processor
================
Trích xuất văn bản từ hình ảnh/PDF bằng AI Vision models.
Output dạng Markdown để dễ đọc và tìm kiếm.
Tích hợp LLM cleanup + Vietnamese OCR correction.
"""
import base64
import logging
from pathlib import Path
from typing import Optional

from paperless_ai.client import AIClient

logger = logging.getLogger("paperless_ai.ocr")


# ---------------------------------------------------------------------------
# Prompt templates — yêu cầu output Markdown
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT_VI = """\
Bạn là công cụ OCR chuyên nghiệp. Hãy trích xuất TOÀN BỘ văn bản từ hình ảnh này và trả về dưới dạng **Markdown**.

Quy tắc định dạng:
- Tiêu đề tài liệu → dùng `# Tiêu đề`
- Tiêu đề phần, mục → dùng `## Mục` hoặc `### Tiểu mục`
- Bảng biểu → dùng bảng Markdown `| Cột 1 | Cột 2 |`
- Danh sách gạch đầu dòng → `- item`
- Danh sách số thứ tự → `1. item`
- In đậm/gạch chân trong tài liệu → `**văn bản**`
- Giữ đầy đủ dấu thanh tiếng Việt (sắc, huyền, hỏi, ngã, nặng) và dấu mũ (â, ê, ô, ă, ơ, ư, đ)
- Giữ nguyên số liệu, ngày tháng, mã số, ký hiệu

Chỉ trả về nội dung Markdown, KHÔNG thêm giải thích hay chú thích.
"""

_EXTRACT_PROMPT_EN = """\
You are a professional OCR tool. Extract ALL text from this image and format it as **Markdown**.

Formatting rules:
- Document title → `# Title`
- Section headings → `## Section` or `### Subsection`
- Tables → Markdown table format `| Col 1 | Col 2 |`
- Bullet lists → `- item`
- Numbered lists → `1. item`
- Bold/underlined text → `**text**`
- Preserve all numbers, dates, codes, and symbols exactly

Return only the Markdown content, NO additional commentary.
"""

_CLEANUP_PROMPT_VI = """\
Bạn là chuyên gia hiệu đính văn bản tiếng Việt OCR dạng Markdown. Hãy:

1. **Sửa lỗi OCR**: Sửa dấu thanh sai/thiếu, ký tự bị nhầm (0↔O, 1↔l, d↔đ...)
2. **Chuẩn hóa Markdown**: Đảm bảo bảng biểu, tiêu đề, danh sách đúng cú pháp Markdown
3. **Giữ nguyên**: Số liệu, ngày tháng, mã số, tên riêng — không tự ý sửa
4. **Không thêm/bớt nội dung**: Chỉ sửa lỗi, không diễn giải hay tóm tắt

Văn bản cần hiệu đính:
{text}

Trả về văn bản Markdown đã hiệu đính, không giải thích.
"""

_CLEANUP_PROMPT_EN = """\
You are an expert at correcting OCR output in Markdown format. Please:

1. **Fix OCR errors**: Correct misread characters, spacing, and formatting issues
2. **Normalize Markdown**: Ensure tables, headings, and lists use correct Markdown syntax
3. **Preserve exactly**: All numbers, dates, codes, and proper nouns
4. **No additions**: Only fix errors, do not summarize or rephrase

Text to correct:
{text}

Return only the corrected Markdown, no explanations.
"""


# ---------------------------------------------------------------------------
# AIOCRProcessor
# ---------------------------------------------------------------------------

class AIOCRProcessor:
    """
    Trích xuất văn bản từ hình ảnh/PDF bằng AI Vision,
    output Markdown, và cleanup bằng LLM.
    """

    def __init__(self, language: str = "vie+eng") -> None:
        self.client = AIClient()
        self.language = language
        self.is_vietnamese = "vie" in language.lower()

        # Vietnamese corrector 3 lớp
        try:
            from paperless_ai.vietnamese_corrector import VietnameseOcrCorrector
            self._corrector = VietnameseOcrCorrector(
                chunk_size=600,          # chunk nhỏ để LLM tập trung hơn
                delay_between_chunks=0.5,
                verify_pass=True,        # bật verification pass
            )
        except Exception as e:
            logger.warning("Không thể khởi tạo VietnameseOcrCorrector: %s", e)
            self._corrector = None

    # ------------------------------------------------------------------
    # Public: Extract
    # ------------------------------------------------------------------

    def extract_text_from_image(self, image_path: Path) -> Optional[str]:
        """Gửi ảnh cho AI Vision model và nhận Markdown."""
        logger.info("AI OCR (Markdown): %s", image_path)
        prompt = _EXTRACT_PROMPT_VI if self.is_vietnamese else _EXTRACT_PROMPT_EN
        try:
            return self._run_vision_query(prompt, image_path)
        except Exception as e:
            logger.error("AI Vision OCR thất bại: %s", e, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Public: Cleanup
    # ------------------------------------------------------------------

    def clean_text(self, text: str) -> str:
        """
        Pipeline làm sạch văn bản OCR Markdown 3 lớp:
        1. Rule-based dictionary correction (tức thì)
        2. LLM phục hồi dấu thanh per chunk 600 ký tự
        3. LLM verification pass toàn bộ đoạn
        """
        if not text or not text.strip():
            return text

        if self._corrector is not None:
            try:
                logger.info("Bắt đầu Vietnamese OCR correction pipeline...")
                return self._corrector.correct(text, force_ai=self.is_vietnamese)
            except Exception as e:
                logger.error("Correction pipeline lỗi, fallback rule-based: %s", e)
                return self._corrector.correct_fast(text)
        return text

    # ------------------------------------------------------------------
    # Internal: Vision query
    # ------------------------------------------------------------------

    def _run_vision_query(self, prompt: str, image_path: Path) -> Optional[str]:
        """Dispatch đến backend phù hợp (Ollama hoặc OpenAI-like)."""
        from paperless.models import LLMBackend

        backend = self.client.settings.llm_backend

        if backend == LLMBackend.OLLAMA:
            return self._ollama_vision(prompt, image_path)
        elif backend == LLMBackend.OPENAI_LIKE:
            return self._openai_vision(prompt, image_path)
        else:
            logger.warning("Backend không hỗ trợ vision: %s", backend)
            return None

    def _ollama_vision(self, prompt: str, image_path: Path) -> Optional[str]:
        """Ollama multimodal (llama3.2-vision, qwen2-vl, ...)"""
        try:
            from llama_index.multi_modal_llms.ollama import OllamaMultiModal
            from llama_index.core.schema import ImageDocument

            mm_llm = OllamaMultiModal(
                model=self.client.settings.llm_model or "llama3.2-vision",
                base_url=self.client.settings.llm_endpoint or "http://localhost:11434",
                request_timeout=300,
            )
            image_doc = ImageDocument(image_path=str(image_path))
            response = mm_llm.complete(prompt=prompt, image_documents=[image_doc])
            return response.text
        except Exception as e:
            logger.error("Ollama vision lỗi: %s", e, exc_info=True)
            return None

    def _openai_vision(self, prompt: str, image_path: Path) -> Optional[str]:
        """OpenAI-compatible vision (GPT-4o, Gemini, LM Studio, ...)"""
        try:
            import openai

            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")

            # Detect image MIME type
            ext = image_path.suffix.lower()
            mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png", ".webp": "image/webp",
                        ".gif": "image/gif", ".bmp": "image/bmp"}
            mime = mime_map.get(ext, "image/png")

            client = openai.OpenAI(
                api_key=self.client.settings.llm_api_key or "dummy",
                base_url=self.client.settings.llm_endpoint or None,
            )
            response = client.chat.completions.create(
                model=self.client.settings.llm_model or "gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                        }},
                    ],
                }],
                max_tokens=4096,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error("OpenAI vision lỗi: %s", e, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Internal: LLM Markdown cleanup
    # ------------------------------------------------------------------

    def _llm_markdown_cleanup(self, text: str) -> str:
        """
        Gọi LLM text model (Qwen hoặc bất kỳ model nào trong OcrCorrectionConfig)
        để cleanup Markdown và sửa lỗi tiếng Việt theo chunk.
        """
        try:
            from paperless.config import OcrCorrectionConfig
            cfg = OcrCorrectionConfig()
        except Exception as e:
            logger.warning("Không đọc được OcrCorrectionConfig: %s", e)
            return text

        if not cfg.correction_enabled:
            logger.debug("LLM correction bị tắt trong cấu hình.")
            return text

        # Chia thành chunks để tránh vượt token limit
        chunks = self._split_markdown_chunks(text, max_chars=2000)
        logger.info(
            "LLM cleanup: %d chunk(s), model=%s", len(chunks), cfg.correction_model
        )

        llm = self._build_correction_llm(cfg)
        if llm is None:
            return text

        corrected_parts: list[str] = []
        import time
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 50:
                corrected_parts.append(chunk)
                continue
            try:
                prompt_text = (
                    _CLEANUP_PROMPT_VI if self.is_vietnamese else _CLEANUP_PROMPT_EN
                ).format(text=chunk)

                from llama_index.core.llms import ChatMessage, MessageRole
                messages = [
                    ChatMessage(role=MessageRole.SYSTEM, content=(
                        "Bạn là trợ lý hiệu đính văn bản OCR. Chỉ trả về văn bản đã sửa."
                        if self.is_vietnamese else
                        "You are an OCR correction assistant. Return only the corrected text."
                    )),
                    ChatMessage(role=MessageRole.USER, content=prompt_text),
                ]
                response = llm.chat(messages)
                corrected_parts.append(response.message.content.strip())
                logger.debug("Chunk %d/%d hoàn thành.", i + 1, len(chunks))
            except Exception as e:
                logger.warning("Chunk %d/%d thất bại: %s", i + 1, len(chunks), e)
                corrected_parts.append(chunk)

            # Rate-limit delay
            if i < len(chunks) - 1:
                time.sleep(0.5)

        return "\n\n".join(corrected_parts)

    def _build_correction_llm(self, cfg):
        """Tạo LLM client cho text correction."""
        backend = (cfg.llm_backend or "ollama").lower()
        try:
            if "ollama" in backend:
                from llama_index.llms.ollama import Ollama
                return Ollama(
                    model=cfg.correction_model,
                    base_url=cfg.correction_endpoint or "http://localhost:11434",
                    request_timeout=120,
                )
            else:
                from llama_index.llms.openai_like import OpenAILike
                return OpenAILike(
                    model=cfg.correction_model,
                    api_base=cfg.correction_endpoint,
                    api_key=cfg.llm_api_key or "dummy",
                    is_chat_model=True,
                    is_function_calling_model=False,
                    request_timeout=120,
                )
        except Exception as e:
            logger.error("Không thể tạo LLM correction client: %s", e)
            return None

    @staticmethod
    def _split_markdown_chunks(text: str, max_chars: int = 2000) -> list[str]:
        """
        Chia Markdown theo ranh giới đoạn/heading để giữ cấu trúc.
        Ưu tiên cắt ở dòng trống hoặc trước heading (#).
        """
        import re
        # Tách theo đoạn văn (2 dòng trống) hoặc heading
        parts = re.split(r"(\n{2,}|\n(?=#+\s))", text)
        chunks: list[str] = []
        current = ""

        for part in parts:
            if len(current) + len(part) <= max_chars:
                current += part
            else:
                if current.strip():
                    chunks.append(current)
                current = part

        if current.strip():
            chunks.append(current)

        return chunks or [text]
