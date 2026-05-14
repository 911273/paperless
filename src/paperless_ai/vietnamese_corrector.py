"""
Vietnamese OCR Corrector â€” Qwen2.5 optimized
=============================================
DÃ¹ng Qwen2.5:7b vá»›i few-shot prompting Ä‘á»ƒ phá»¥c há»“i dáº¥u tiáº¿ng Viá»‡t.
Pipeline:
  Lá»›p 1: Rule-based dictionary (tá»©c thÃ¬)
  Lá»›p 2: Qwen2.5 few-shot diacritic restoration (chunk 400 kÃ½ tá»±)
  Lá»›p 3: Qwen2.5 final verification pass
"""
from __future__ import annotations

import logging
import re
import time

logger = logging.getLogger("paperless_ai.vietnamese_corrector")

# ---------------------------------------------------------------------------
# Few-shot examples â€” cáº·p máº«u input/output Ä‘á»ƒ model há»c ngá»¯ cáº£nh
# ---------------------------------------------------------------------------

_FEW_SHOT_PAIRS = [
    (
        "cong ty tnhh thuong mai dich vu abc",
        "CÃ´ng ty TNHH ThÆ°Æ¡ng máº¡i Dá»‹ch vá»¥ ABC",
    ),
    (
        "hoa don gia tri gia tang so 0001234",
        "HÃ³a Ä‘Æ¡n GiÃ¡ trá»‹ Gia tÄƒng sá»‘ 0001234",
    ),
    (
        "nguoi mua hang: nguyen van a\ndia chi: 123 duong le loi, quan 1, tp hcm",
        "NgÆ°á»i mua hÃ ng: Nguyá»…n VÄƒn A\nÄá»‹a chá»‰: 123 Ä‘Æ°á»ng LÃª Lá»£i, Quáº­n 1, TP HCM",
    ),
    (
        "| stt | ten hang hoa dich vu | don vi | so luong | don gia | thanh tien |",
        "| STT | TÃªn hÃ ng hÃ³a dá»‹ch vá»¥ | ÄÆ¡n vá»‹ | Sá»‘ lÆ°á»£ng | ÄÆ¡n giÃ¡ | ThÃ nh tiá»n |",
    ),
    (
        "tong cong tien thanh toan (da bao gom thue gtgt 10%)",
        "Tá»•ng cá»™ng tiá»n thanh toÃ¡n (Ä‘Ã£ bao gá»“m thuáº¿ GTGT 10%)",
    ),
    (
        "phieu xuat kho\nngay: 12/05/2026\nkho xuat: kho chinh\nnguo nhan: nguyen thi b",
        "Phiáº¿u xuáº¥t kho\nNgÃ y: 12/05/2026\nKho xuáº¥t: Kho chÃ­nh\nNgÆ°á»i nháº­n: Nguyá»…n Thá»‹ B",
    ),
    (
        "ma so thue: 0123456789\nso dien thoai: 028 1234 5678\nemail: info@example.com",
        "MÃ£ sá»‘ thuáº¿: 0123456789\nSá»‘ Ä‘iá»‡n thoáº¡i: 028 1234 5678\nEmail: info@example.com",
    ),
    (
        "## bao cao tai chinh quy 1 nam 2026\n- doanh thu: 1.500.000.000 dong\n- chi phi: 900.000.000 dong\n- loi nhuan: 600.000.000 dong",
        "## BÃ¡o cÃ¡o TÃ i chÃ­nh QuÃ½ 1 NÄƒm 2026\n- Doanh thu: 1.500.000.000 Ä‘á»“ng\n- Chi phÃ­: 900.000.000 Ä‘á»“ng\n- Lá»£i nhuáº­n: 600.000.000 Ä‘á»“ng",
    ),
]

_FEW_SHOT_TEXT = "\n\n".join(
    f"INPUT:\n{inp}\nOUTPUT:\n{out}"
    for inp, out in _FEW_SHOT_PAIRS
)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Document type detection (Ä‘á»ƒ AI dÃ¹ng ngá»¯ cáº£nh Ä‘Ãºng)
# ---------------------------------------------------------------------------

_DOC_TYPE_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"hÃ³a Ä‘Æ¡n|hoa don|gtgt|vat", re.I), "hÃ³a Ä‘Æ¡n thuáº¿ GTGT"),
    (re.compile(r"há»£p Ä‘á»“ng|hop dong", re.I), "há»£p Ä‘á»“ng kinh táº¿"),
    (re.compile(r"phiáº¿u (xuáº¥t|nháº­p|thu|chi)|phieu", re.I), "phiáº¿u kho/káº¿ toÃ¡n"),
    (re.compile(r"bÃ¡o cÃ¡o|bao cao|tÃ i chÃ­nh|tai chinh", re.I), "bÃ¡o cÃ¡o tÃ i chÃ­nh"),
    (re.compile(r"biÃªn báº£n|bien ban", re.I), "biÃªn báº£n hÃ nh chÃ­nh"),
    (re.compile(r"quyáº¿t Ä‘á»‹nh|quyet dinh", re.I), "quyáº¿t Ä‘á»‹nh hÃ nh chÃ­nh"),
]

def _detect_doc_type(text: str) -> str:
    """Nháº­n diá»‡n loáº¡i tÃ i liá»‡u Ä‘á»ƒ há»— trá»£ AI dÃ¹ng ngá»¯ cáº£nh Ä‘Ãºng."""
    for pattern, doc_type in _DOC_TYPE_HINTS:
        if pattern.search(text[:500]):
            return doc_type
    return "vÄƒn báº£n tiáº¿ng Viá»‡t"


# ---------------------------------------------------------------------------
# Number Protection â€” báº£o vá»‡ cÃ¡c con sá»‘ khá»i bá»‹ AI thay Ä‘á»•i
# ---------------------------------------------------------------------------

_NUMBER_PATTERN = re.compile(
    r"""(
        \d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?  # Sá»‘ tiá»n: 1.000.000 hoáº·c 1,000,000
    |   \d+[.,]\d+                           # Sá»‘ tháº­p phÃ¢n
    |   \d{1,2}/\d{1,2}/\d{2,4}             # NgÃ y thÃ¡ng: 12/05/2026
    |   \d{10,13}                            # MST, SÄT, sá»‘ dÃ i
    |   \d+\.?\d*%                           # Pháº§n trÄƒm
    |   \d+                                  # Sá»‘ nguyÃªn báº¥t ká»³
    )""",
    re.VERBOSE,
)

def _protect_numbers(text: str) -> tuple[str, dict[str, str]]:
    """Thay tháº¿ cÃ¡c con sá»‘ báº±ng placeholder Ä‘á»ƒ báº£o vá»‡ khá»i AI."""
    protected: dict[str, str] = {}
    counter = 0

    def replace_num(m: re.Match) -> str:
        nonlocal counter
        key = f"__NUM_{counter}__"
        protected[key] = m.group(0)
        counter += 1
        return key

    masked = _NUMBER_PATTERN.sub(replace_num, text)
    return masked, protected


def _restore_numbers(text: str, protected: dict[str, str]) -> str:
    """Phá»¥c há»“i cÃ¡c con sá»‘ Ä‘Ã£ Ä‘Æ°á»£c báº£o vá»‡."""
    for key, value in protected.items():
        text = text.replace(key, value)
    return text


# ---------------------------------------------------------------------------
# Prompt templates (Context-aware)
# ---------------------------------------------------------------------------

_SYSTEM_RESTORE = """\
Báº¡n lÃ  trá»£ lÃ½ AI chuyÃªn dá»¥ng phá»¥c há»“i dáº¥u tiáº¿ng Viá»‡t cho vÄƒn báº£n OCR.
NHIá»†M Vá»¤: ThÃªm Ä‘áº§y Ä‘á»§ dáº¥u thanh (sáº¯c/huyá»n/há»i/ngÃ£/náº·ng) vÃ  dáº¥u phá»¥ (Ã¢,Ãª,Ã´,Äƒ,Æ¡,Æ°,Ä‘) cho tá»« khÃ´ng dáº¥u.

QUY Táº®C NGHIÃŠM NGáº¶T (vi pháº¡m = tháº¥t báº¡i):
1. CHá»ˆ phá»¥c há»“i dáº¥u. KHÃ”NG thÃªm, bá»›t, hoáº·c thay Ä‘á»•i tá»« ngá»¯.
2. GIá»® NGUYÃŠN TUYá»†T Äá»I: placeholder __NUM_X__, sá»‘, ngÃ y thÃ¡ng, mÃ£ sá»‘, email, URL.
3. Báº¢O Tá»’N MARKDOWN: #, ##, |, -, *, **, ```, ---, dáº¥u phÃ¢n cÃ¡ch báº£ng.
4. Chá»‰ tráº£ vá» vÄƒn báº£n Ä‘Ã£ sá»­a. KHÃ”NG giáº£i thÃ­ch, KHÃ”NG thÃªm báº¥t ká»³ chÃº thÃ­ch nÃ o."""

_USER_RESTORE = """\
TÃ i liá»‡u loáº¡i: {doc_type}

VÃ­ dá»¥ phá»¥c há»“i dáº¥u:
{few_shot}

---
Phá»¥c há»“i dáº¥u cho vÄƒn báº£n OCR sau (giá»¯ nguyÃªn __NUM_X__):

INPUT:
{text}

OUTPUT:"""

_SYSTEM_VERIFY = """\
Báº¡n lÃ  chuyÃªn gia kiá»ƒm tra chÃ­nh táº£ tiáº¿ng Viá»‡t cho vÄƒn báº£n {doc_type}.
Nhiá»‡m vá»¥: RÃ  soÃ¡t vÃ  sá»­a cÃ¡c tá»« cÃ²n sai dáº¥u hoáº·c sai chÃ­nh táº£.
Quy táº¯c báº¯t buá»™c:
- Chá»‰ sá»­a tá»« sai dáº¥u rÃµ rÃ ng.
- GIá»® NGUYÃŠN: placeholder __NUM_X__, Ä‘á»‹nh dáº¡ng Markdown, kÃ½ hiá»‡u Ä‘áº·c biá»‡t.
- KHÃ”NG giáº£i thÃ­ch, KHÃ”NG thÃªm ná»™i dung."""

_USER_VERIFY = """\
Kiá»ƒm tra lá»—i dáº¥u/chÃ­nh táº£ trong vÄƒn báº£n sau (giá»¯ nguyÃªn __NUM_X__).
Tráº£ vá» vÄƒn báº£n Ä‘Ã£ sá»­a:

{text}"""

# ---------------------------------------------------------------------------
# Rule-based (lá»›p 1)
# ---------------------------------------------------------------------------

_WORD_FIXES: dict[str, str] = {
    "viet nam": "Viá»‡t Nam", "ha noi": "HÃ  Ná»™i", "ho chi minh": "Há»“ ChÃ­ Minh",
    "da nang": "ÄÃ  Náºµng", "can tho": "Cáº§n ThÆ¡", "hai phong": "Háº£i PhÃ²ng",
    "hoa don": "hÃ³a Ä‘Æ¡n", "bien lai": "biÃªn lai", "phieu thu": "phiáº¿u thu",
    "phieu chi": "phiáº¿u chi", "phieu xuat": "phiáº¿u xuáº¥t", "phieu nhap": "phiáº¿u nháº­p",
    "hop dong": "há»£p Ä‘á»“ng", "bao gia": "bÃ¡o giÃ¡", "du toan": "dá»± toÃ¡n",
    "thanh toan": "thanh toÃ¡n", "ngan hang": "ngÃ¢n hÃ ng", "tai khoan": "tÃ i khoáº£n",
    "thue gtgt": "thuáº¿ GTGT", "ma so thue": "mÃ£ sá»‘ thuáº¿",
    "tong cong": "tá»•ng cá»™ng", "tong tien": "tá»•ng tiá»n", "thanh tien": "thÃ nh tiá»n",
    "don gia": "Ä‘Æ¡n giÃ¡", "so luong": "sá»‘ lÆ°á»£ng", "don vi": "Ä‘Æ¡n vá»‹",
    "cong ty": "cÃ´ng ty", "co phan": "cá»• pháº§n", "tnhh": "TNHH",
    "giam doc": "giÃ¡m Ä‘á»‘c", "ke toan": "káº¿ toÃ¡n", "chu tich": "chá»§ tá»‹ch",
    "nhan vien": "nhÃ¢n viÃªn", "khach hang": "khÃ¡ch hÃ ng",
    "dia chi": "Ä‘á»‹a chá»‰", "dien thoai": "Ä‘iá»‡n thoáº¡i", "chu ky": "chá»¯ kÃ½",
    "ngay thang nam": "ngÃ y thÃ¡ng nÄƒm",
    "quan ly": "quáº£n lÃ½", "bao cao": "bÃ¡o cÃ¡o", "tai lieu": "tÃ i liá»‡u",
    "thong tin": "thÃ´ng tin", "du lieu": "dá»¯ liá»‡u", "ket qua": "káº¿t quáº£",
    "san pham": "sáº£n pháº©m", "dich vu": "dá»‹ch vá»¥", "he thong": "há»‡ thá»‘ng",
    "nguoi dung": "ngÆ°á»i dÃ¹ng", "cong nghe": "cÃ´ng nghá»‡",
    "so du": "sá»‘ dÆ°", "lai suat": "lÃ£i suáº¥t", "chiet khau": "chiáº¿t kháº¥u",
    "gia tri": "giÃ¡ trá»‹", "doanh thu": "doanh thu", "chi phi": "chi phÃ­",
    "loi nhuan": "lá»£i nhuáº­n", "von dieu le": "vá»‘n Ä‘iá»u lá»‡",
    "nguoi ban": "ngÆ°á»i bÃ¡n", "nguoi mua": "ngÆ°á»i mua",
    "ten hang": "tÃªn hÃ ng", "mo ta": "mÃ´ táº£", "ghi chu": "ghi chÃº",
    "ngay cap": "ngÃ y cáº¥p", "noi cap": "nÆ¡i cáº¥p", "so cmnd": "sá»‘ CMND",
    "so cccd": "sá»‘ CCCD",
}

_CHAR_FIXES = [
    (r" {2,}", " "),
    (r"\n{3,}", "\n\n"),
    (r"(?<=\d)O(?=\d)", "0"),
    (r"(?<=\d)[lI](?=\d)", "1"),
    (r"([.,;:!?])\s+\1", r"\1"),  # Double punctuation
]

_PUNCTUATION_RULES = [
    (r"\s+([.,;:!?])", r"\1"),      # No space before punctuation
    (r"([.,;:!?])(?=[a-zA-ZÃ€-á»¹])", r"\1 "),  # Space after punctuation if followed by letter
]

_WORD_FIX_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _WORD_FIXES.keys()) + r")\b",
    re.IGNORECASE
)

def _replace_word(match: re.Match) -> str:
    word = match.group(0).lower()
    return _WORD_FIXES.get(word, match.group(0))

_VN_CHAR = re.compile(
    r"[Ã Ã¡áº£Ã£áº¡Äƒáº¯áº·áº³áºµáº±Ã¢áº¥áº§áº©áº«áº­Ã¨Ã©áº»áº½áº¹Ãªáº¿á»á»ƒá»…á»‡Ã¬Ã­á»‰Ä©á»‹Ã²Ã³á»Ãµá»Ã´á»‘á»“á»•á»—á»™Æ¡á»›á»á»Ÿá»¡á»£Ã¹Ãºá»§Å©á»¥Æ°á»©á»«á»­á»¯á»±á»³Ã½á»·á»¹á»µÄ‘"
    r"Ã€Ãáº¢Ãƒáº Ä‚áº®áº¶áº²áº´áº°Ã‚áº¤áº¦áº¨áºªáº¬ÃˆÃ‰áººáº¼áº¸ÃŠáº¾á»€á»‚á»„á»†ÃŒÃá»ˆÄ¨á»ŠÃ’Ã“á»ŽÃ•á»ŒÃ”á»á»’á»”á»–á»˜Æ á»šá»œá»žá» á»¢Ã™Ãšá»¦Å¨á»¤Æ¯á»¨á»ªá»¬á»®á»°á»²Ãá»¶á»¸á»´Ä]"
)


def apply_rule_corrections(text: str) -> str:
    """Lá»›p 1: Sá»­a lá»—i nhanh báº±ng Rule-based vÃ  Punctuation normalization."""
    if not text:
        return text

    # 1. Fix common OCR character swaps
    for p, r in _CHAR_FIXES:
        text = re.sub(p, r, text)

    # 2. Punctuation normalization (spacing)
    for p, r in _PUNCTUATION_RULES:
        text = re.sub(p, r, text)

    # 3. Optimized dictionary lookup (single pass)
    text = _WORD_FIX_RE.sub(_replace_word, text)

    return text.strip()


def is_vietnamese_text(text: str) -> bool:
    return bool(_VN_CHAR.search(text))


def needs_diacritic_restoration(text: str, threshold: float = 0.25) -> bool:
    """True náº¿u < threshold tá»· lá»‡ tá»« cÃ³ dáº¥u â†’ bá»‹ máº¥t dáº¥u."""
    words = re.findall(r"[a-zA-ZÃ€-á»¹]{2,}", text)
    if len(words) < 5:
        return False
    ratio = sum(1 for w in words if _VN_CHAR.search(w)) / len(words)
    return ratio < threshold


def _split_chunks(text: str, size: int = 400) -> list[str]:
    """Chia vÄƒn báº£n thÃ nh cÃ¡c Ä‘oáº¡n nhá» Ä‘á»ƒ LLM xá»­ lÃ½ tá»‘t nháº¥t."""
    if len(text) <= size:
        return [text]

    chunks = []
    lines = text.split("\n")
    current_chunk = []
    current_length = 0

    for line in lines:
        # Náº¿u má»™t dÃ²ng Ä‘Æ¡n láº» Ä‘Ã£ vÆ°á»£t quÃ¡ size, cáº§n cáº¯t nhá» dÃ²ng Ä‘Ã³
        if len(line) > size:
            if current_chunk:
                chunks.append("\n".join(current_chunk))
                current_chunk = []
                current_length = 0

            # Cáº¯t dÃ²ng dÃ i theo khoáº£ng tráº¯ng
            words = line.split(" ")
            temp_line = ""
            for word in words:
                if len(temp_line) + len(word) + 1 > size:
                    chunks.append(temp_line)
                    temp_line = word
                else:
                    temp_line = (temp_line + " " + word).strip()
            if temp_line:
                chunks.append(temp_line)
            continue

        if current_length + len(line) + 1 > size:
            chunks.append("\n".join(current_chunk))
            current_chunk = [line]
            current_length = len(line)
        else:
            current_chunk.append(line)
            current_length += len(line) + 1

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    return chunks


def _strip_code_fence(text: str) -> str:
    """XÃ³a markdown code fence náº¿u model tráº£ vá» thá»«a."""
    text = re.sub(r"^```[a-z]*\n?", "", text.strip())
    text = re.sub(r"\n?```$", "", text)
    # Bá» prefix "OUTPUT:" náº¿u model láº·p láº¡i
    text = re.sub(r"^OUTPUT:\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


# ---------------------------------------------------------------------------
# LLM client builder
# ---------------------------------------------------------------------------

def _build_llm(cfg):
    """Táº¡o Ollama/OpenAI-like LLM config object."""
    backend = (cfg.llm_backend or "ollama").lower()
    model = cfg.correction_model or "qwen2.5:7b"
    endpoint = cfg.correction_endpoint or "http://localhost:11434"

    if "ollama" in backend:
        # Return dict config for native requests
        return {
            "type": "ollama",
            "model": model,
            "url": f"{endpoint.rstrip('/')}/api/chat"
        }
    else:
        # Tá»± Ä‘á»™ng thÃªm /v1 náº¿u dÃ¹ng Ollama qua OpenAI API mÃ  quÃªn
        if "11434" in endpoint and not endpoint.endswith("/v1") and not endpoint.endswith("/api"):
            endpoint = f"{endpoint.rstrip('/')}/v1"

        from llama_index.llms.openai_like import OpenAILike
        return OpenAILike(
            model=model,
            api_base=endpoint,
            api_key=cfg.llm_api_key or "dummy",
            is_chat_model=True,
            is_function_calling_model=False,
            request_timeout=180,
            temperature=0.0,
        )


def _chat(llm, system: str, user: str) -> str | None:
    """Gá»i LLM vÃ  tráº£ vá» text output."""
    try:
        if isinstance(llm, dict) and llm.get("type") == "ollama":
            import requests
            payload = {
                "model": llm["model"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                "stream": False,
                "options": {"temperature": 0.0}
            }
            resp = requests.post(llm["url"], json=payload, timeout=180)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return _strip_code_fence(content)
        else:
            from llama_index.core.llms import ChatMessage, MessageRole
            resp = llm.chat([
                ChatMessage(role=MessageRole.SYSTEM, content=system),
                ChatMessage(role=MessageRole.USER, content=user),
            ])
            return _strip_code_fence(resp.message.content or "")
    except Exception as e:
        logger.warning("LLM chat failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# VietnameseOcrCorrector
# ---------------------------------------------------------------------------

class VietnameseOcrCorrector:
    """
    Pipeline 3 lá»›p phá»¥c há»“i dáº¥u tiáº¿ng Viá»‡t â€” tá»‘i Æ°u cho Qwen2.5.

    Lá»›p 1: Rule-based dictionary
    Lá»›p 2: Few-shot LLM diacritic restoration (chunk 400 kÃ½ tá»±)
    Lá»›p 3: LLM verification pass
    """

    def __init__(
        self,
        use_ai: bool | None = None,
        chunk_size: int = 400,
        delay_between_chunks: float = 0.3,
        verify_pass: bool = True,
    ) -> None:
        self.chunk_size = chunk_size
        self.delay = delay_between_chunks
        self.verify_pass = verify_pass
        self._llm = None

        try:
            from paperless.config import OcrCorrectionConfig
            self._cfg = OcrCorrectionConfig()
            self.use_ai = use_ai if use_ai is not None else self._cfg.correction_enabled
        except Exception as e:
            logger.warning("OcrCorrectionConfig unavailable: %s", e)
            self._cfg = None
            self.use_ai = False

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        if self._cfg is None:
            return None
        try:
            self._llm = _build_llm(self._cfg)
            logger.info(
                "OCR Corrector: model=%s endpoint=%s",
                self._cfg.correction_model,
                self._cfg.correction_endpoint,
            )
        except Exception as e:
            logger.error("Cannot init LLM corrector: %s", e)
            self.use_ai = False
        return self._llm

    def _restore_chunk(self, chunk: str, doc_type: str = "vÄƒn báº£n tiáº¿ng Viá»‡t") -> str:
        """Lá»›p 2: few-shot restoration cho 1 chunk vá»›i number protection."""
        llm = self._get_llm()
        if llm is None:
            return chunk

        # Báº£o vá»‡ sá»‘ trÆ°á»›c khi gá»­i AI
        masked, protected = _protect_numbers(chunk)

        user_prompt = _USER_RESTORE.format(
            doc_type=doc_type,
            few_shot=_FEW_SHOT_TEXT,
            text=masked,
        )
        result = _chat(llm, _SYSTEM_RESTORE, user_prompt)
        if not result:
            return chunk

        # Phá»¥c há»“i sá»‘ nguyÃªn váº¹n
        result = _restore_numbers(result, protected)

        # Sanity check: khÃ´ng Ä‘Æ°á»£c ngáº¯n hÆ¡n 50%
        if len(result) < len(chunk) * 0.5:
            logger.warning("LLM output quÃ¡ ngáº¯n, giá»¯ nguyÃªn chunk gá»‘c.")
            return chunk

        return result

    def _verify(self, text: str, doc_type: str = "vÄƒn báº£n tiáº¿ng Viá»‡t") -> str:
        """Lá»›p 3: verification â€” kiá»ƒm tra láº¡i toÃ n bá»™ vá»›i number protection."""
        llm = self._get_llm()
        if llm is None:
            return text

        masked, protected = _protect_numbers(text)
        system = _SYSTEM_VERIFY.format(doc_type=doc_type)
        result = _chat(llm, system, _USER_VERIFY.format(text=masked))
        if not result:
            return text
        return _restore_numbers(result, protected)

    def correct(self, text: str, *, force_ai: bool = False) -> str:
        """Pipeline Ä‘áº§y Ä‘á»§ 3 lá»›p vá»›i context-aware correction."""
        if not text or not text.strip():
            return text

        # Lá»›p 1: Rule-based
        text = apply_rule_corrections(text)
        logger.debug("Rule-based done.")

        if not self.use_ai:
            return text

        # Nháº­n diá»‡n loáº¡i tÃ i liá»‡u Ä‘á»ƒ AI dÃ¹ng ngá»¯ cáº£nh Ä‘Ãºng
        doc_type = _detect_doc_type(text)
        logger.debug("Detected doc type: %s", doc_type)

        missing = needs_diacritic_restoration(text)
        has_vn = is_vietnamese_text(text)
        if not force_ai and not has_vn and not missing:
            logger.debug("No Vietnamese detected, skip LLM.")
            return text

        model = self._cfg.correction_model if self._cfg else "N/A"
        logger.info(
            "LLM correction: model=%s, doc_type=%s, missing=%s, chunks=%d",
            model, doc_type, missing,
            len(_split_chunks(text, self.chunk_size)),
        )

        # Lá»›p 2: chunk-by-chunk few-shot restoration
        chunks = _split_chunks(text, self.chunk_size)
        parts: list[str] = []
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 20:
                parts.append(chunk)
                continue
            restored = self._restore_chunk(chunk, doc_type=doc_type)
            parts.append(restored)
            logger.debug("Chunk %d/%d done.", i + 1, len(chunks))
            if i < len(chunks) - 1 and self.delay > 0:
                time.sleep(self.delay)

        result = "\n".join(parts)

        # Lá»›p 3: verification
        if self.verify_pass and 50 < len(result) < 4000:
            logger.debug("Verification pass...")
            result = self._verify(result, doc_type=doc_type)

        logger.info("Vietnamese correction hoÃ n thÃ nh (doc_type=%s).", doc_type)
        return result

    def correct_structured(self, markdown: str) -> str:
        """
        Sá»­a vÄƒn báº£n Markdown cÃ³ cáº¥u trÃºc tá»« pipeline má»›i.
        Xá»­ lÃ½ tá»«ng section (tiÃªu Ä‘á» + ná»™i dung) riÃªng biá»‡t Ä‘á»ƒ báº£o toÃ n cáº¥u trÃºc.
        Báº£ng biá»ƒu (lines báº¯t Ä‘áº§u báº±ng |) Ä‘Æ°á»£c xá»­ lÃ½ Ã´-by-Ã´.
        """
        if not markdown or not markdown.strip():
            return markdown

        lines = markdown.split("\n")
        result_lines: list[str] = []
        buffer: list[str] = []
        in_table = False

        def flush_buffer() -> None:
            if buffer:
                chunk_text = "\n".join(buffer)
                corrected = self.correct(chunk_text, force_ai=True)
                result_lines.append(corrected)
                buffer.clear()

        for line in lines:
            stripped = line.strip()

            # DÃ²ng Markdown Ä‘áº·c biá»‡t: giá»¯ nguyÃªn hoÃ n toÃ n
            if stripped.startswith("```") or stripped == "---":
                flush_buffer()
                result_lines.append(line)
                continue

            # Báº£ng biá»ƒu: sá»­a tá»«ng Ã´, khÃ´ng pháº£i cáº£ dÃ²ng
            if stripped.startswith("|"):
                if not in_table:
                    flush_buffer()
                    in_table = True
                # Sá»­a tá»«ng Ã´ trong hÃ ng báº£ng
                if "|---" in stripped or "| ---" in stripped:
                    result_lines.append(line)  # DÃ²ng separator
                    continue
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                corrected_cells: list[str] = []
                for cell in cells:
                    if cell and not cell.replace("-", "").strip() == "":
                        corrected_cells.append(apply_rule_corrections(cell))
                    else:
                        corrected_cells.append(cell)
                result_lines.append("| " + " | ".join(corrected_cells) + " |")
                continue
            else:
                in_table = False

            # TiÃªu Ä‘á» Markdown: flush buffer, sá»­a pháº§n text sau #
            if stripped.startswith("#"):
                flush_buffer()
                hash_part = re.match(r"^(#+)\s*", stripped)
                if hash_part:
                    hashes = hash_part.group(1)
                    title_text = stripped[len(hash_part.group(0)):]
                    corrected_title = apply_rule_corrections(title_text)
                    result_lines.append(f"{hashes} {corrected_title}")
                else:
                    result_lines.append(line)
                continue

            # DÃ²ng trá»‘ng: flush buffer
            if not stripped:
                flush_buffer()
                result_lines.append("")
                continue

            # VÄƒn báº£n thÃ´ng thÆ°á»ng: tÃ­ch lÅ©y vÃ o buffer
            buffer.append(line)

        flush_buffer()
        return "\n".join(result_lines)

    def correct_fast(self, text: str) -> str:
        """Chá»‰ rule-based, khÃ´ng gá»i LLM."""
        return apply_rule_corrections(text)
