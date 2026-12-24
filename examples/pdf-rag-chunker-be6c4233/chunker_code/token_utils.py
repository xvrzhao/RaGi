"""Tokenizer-based counting/splitting and protected text segmentation.

Token counts always use the chosen embedding model's tokenizer (BAAI/bge-m3,
an XLM-RoBERTa SentencePiece tokenizer) and always include the prepended heading
path, because that is what will be embedded later.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, Optional



# ---------------------------------------------------------------------------
# Heading / OCR text normalization
# ---------------------------------------------------------------------------

def normalize_heading_key(text: str) -> str:
    """Normalize heading text for matching (strip spaces/punctuation/case)."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower()
    return re.sub(r"[^0-9a-z一-鿿]+", "", text)


def apply_ocr_corrections(text: str, corrections: list[tuple[str, str, str]] | None = None) -> tuple[str, list[str]]:
    """Apply conservative, logged OCR corrections. Returns (new_text, notes)."""
    rules = OCR_CORRECTIONS if corrections is None else corrections
    notes: list[str] = []
    out = text
    for pattern, repl, reason in rules:
        new = re.sub(pattern, repl, out)
        if new != out:
            notes.append(f"{pattern!r} -> {repl!r} ({reason})")
            out = new
    return out, notes


# ---------------------------------------------------------------------------
# Paragraph line joining (handles hyphenation, URLs, CJK/Latin boundaries)
# ---------------------------------------------------------------------------

_URL_TAIL_RE = re.compile(r"(?:https?://|www\.)[^\s]*$")
_NO_SPACE_END = set("「『《（【([{“‘/")
_NO_SPACE_START = set("，。！？、；：）】」』》”’.,!?;:)]}%°")


def join_lines(left: str, right: str) -> str:
    """Join two wrapped lines into flowing text without breaking words/URLs."""
    left = left.rstrip()
    right = right.lstrip()
    if not left:
        return right
    if not right:
        return left

    # A URL continued on the next line: never insert a space inside it.  If the
    # next line starts CJK text, it is a new phrase (e.g. ".../downloads" +
    # "下载并安装..."), not a URL continuation, so separate it with a space.
    if _URL_TAIL_RE.search(left):
        if right[0].isascii() and not right[0].isspace():
            return left + right
        return left + " " + right

    # English hyphenation: "inter-\nnational" -> "international".
    if len(left) >= 2 and left.endswith("-") and left[-2].isalpha() and right[0].islower():
        return left[:-1] + right
    # Keep a hyphen at line end before an uppercase token/digit, no extra space.
    if len(left) >= 2 and left.endswith("-") and left[-2].isalpha() and (right[0].isupper() or right[0].isdigit()):
        return left + right

    a, b = left[-1], right[0]
    if b in _NO_SPACE_START or a in _NO_SPACE_END:
        return left + right
    # Slash / dash continuation or decimal split across lines.
    if a in "/-–—." and not a == "." or (a == "." and left[-2:-1].isdigit() and b.isdigit()):
        return left + right
    if a.isascii() and a.isalnum() and b.isascii() and b.isalnum():
        return left + " " + right
    # ASCII word/punctuation boundary.
    if a.isascii() and a in "%),.;:!?]" and b.isascii() and b.isalnum():
        return left + " " + right
    # Closing quote / CJK followed by an ASCII word at a line break keeps a space
    # (e.g. “Mylar”⏎is -> “Mylar” is).
    if b.isascii() and b.isalnum() and (a in "”’」』）】》" or "\u4e00" <= a <= "\u9fff"):
        return left + " " + right
    # CJK next to Latin: follow the document's compact style (no added space).
    return left + right


# ---------------------------------------------------------------------------
# Protected spans: URLs, decimals, abbreviations, domains, thousands
# ---------------------------------------------------------------------------

_ABBREV = (
    r"e\.g|i\.e|etc|vs|cf|approx|Fig|No|Dr|Mr|Mrs|Ms|St|Inc|Ltd|Co|Vol|pp|Sec|min|max|"
    r"U\.S|U\.K|a\.m|p\.m"
)
_PROTECTED_RE = re.compile(
    r"(?:https?://|ftp://|www\.)[^\s，。；、）)】」》\"']+"
    r"|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)+(?:[A-Za-z%]+)?\b"
    r"|\b(?:" + _ABBREV + r")\."
    r"|\b[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)+\b"
    r"|\b(?:No|Fig|Vol|Sec|pp)\.\s*\d+",
    re.IGNORECASE,
)


def protected_mask(text: str) -> list[bool]:
    mask = [False] * len(text)
    # Iterate in priority order: URLs first, then the rest. re.finditer on the
    # combined pattern alternation already gives leftmost-first semantics.
    for m in _PROTECTED_RE.finditer(text):
        for i in range(m.start(), m.end()):
            mask[i] = True
    return mask


def _append_with_closer(text: str, idx: int) -> int:
    """Include trailing closing quotes/brackets after a terminator."""
    closers = "”’」』）)】》\"'"
    while idx < len(text) and text[idx] in closers:
        idx += 1
    return idx


def split_sentences(text: str) -> list[str]:
    """Split at sentence terminators (。！？.!?) without breaking decimals,
    abbreviations or URLs. Newlines are preserved inside the returned units."""
    if not text:
        return []
    mask = protected_mask(text)
    out: list[str] = []
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        cut_end = None
        if ch in "。！？":
            cut_end = _append_with_closer(text, i + 1)
        elif ch in ".!?":
            if not mask[i]:
                nxt = text[i + 1] if i + 1 < n else ""
                prev = text[i - 1] if i > 0 else ""
                # "." inside numbers / between ASCII letters is protected by mask.
                if nxt == "" or nxt.isspace() or nxt in "「『《（【([{“‘\"'」』）)】" or ord(nxt) > 127:
                    # Do not split "3.5" or "e.g." (already masked) or initials like "J. K."
                    if ch == "." and prev.isdigit() and nxt.isdigit():
                        pass
                    elif ch == "." and prev.isupper() and (nxt.isupper() or nxt == "."):
                        pass
                    else:
                        cut_end = _append_with_closer(text, i + 1)
        if cut_end is not None:
            seg = text[start:cut_end]
            if seg.strip():
                out.append(seg.strip())
            start = cut_end
            i = cut_end
            continue
        i += 1
    tail = text[start:]
    if tail.strip():
        out.append(tail.strip())
    return out


def split_clauses(text: str) -> list[str]:
    """Split a sentence at semicolons first, then commas, respecting protected spans."""
    mask = protected_mask(text)

    def _split_at(chars: set[str]) -> list[str]:
        res, start = [], 0
        for i, ch in enumerate(text):
            if ch in chars and not mask[i]:
                # keep terminator with the left part
                seg = text[start:i + 1].strip()
                if seg:
                    res.append(seg)
                start = i + 1
        tail = text[start:].strip()
        if tail:
            res.append(tail)
        return res

    parts = _split_at({";", "；"})
    final: list[str] = []
    for p in parts:
        if len(p) <= 1:
            final.append(p)
            continue
        # recompute mask for each part so offsets stay valid
        sub_mask = protected_mask(p)
        res, start = [], 0
        for i, ch in enumerate(p):
            if ch in {",", "，", "、"} and not sub_mask[i]:
                seg = p[start:i + 1].strip()
                if seg:
                    res.append(seg)
                start = i + 1
        tail = p[start:].strip()
        if tail:
            res.append(tail)
        final.extend(res)
    return final


# ---------------------------------------------------------------------------
# Token counter
# ---------------------------------------------------------------------------

class TokenCounter:
    """Tokenizer wrapper using the embedding model's own tokenizer."""

    def __init__(self, model_name: str, local_only: bool = True):
        from transformers import AutoTokenizer

        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        except Exception as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                f"Could not load tokenizer for embedding model {model_name!r}. "
                "The tokenizer must be available locally because chunk sizes are measured with it."
            ) from exc

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def hard_split(self, text: str, max_tokens: int) -> list[str]:
        """Split text by tokenizer token boundaries, never splitting a token."""
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.count(text) <= max_tokens:
            return [text]
        pieces: list[str] = []
        remaining = text
        while remaining:
            if self.count(remaining) <= max_tokens:
                pieces.append(remaining)
                break
            ids, offsets = self.tokenize_with_offsets(remaining)
            if not offsets:
                pieces.append(remaining)
                break
            # Find a char cut whose prefix token count is <= max_tokens.
            k = min(max_tokens, len(offsets)) - 1
            cut = offsets[k][1]
            if cut <= 0:
                # Token with empty/zero offset (rare prefix token); advance to next.
                for j in range(k + 1, len(offsets)):
                    if offsets[j][1] > 0:
                        cut = offsets[j][1]
                        break
            if cut <= 0:
                cut = max(1, len(remaining) // 2)
            # Verify count (boundary effects) and shrink if needed.
            guard = 0
            while cut > 1 and self.count(remaining[:cut]) > max_tokens and guard < 64:
                k -= 1
                if k < 0:
                    break
                cut = offsets[k][1]
                if cut <= 0:
                    continue
                guard += 1
            if cut <= 0:
                cut = offsets[0][1] or 1
                if cut <= 0:
                    cut = 1
                while self.count(remaining[:cut]) > max_tokens and cut > 1:
                    cut -= 1
            # Prefer a nearby natural boundary without shrinking below 60%.
            window = remaining[:cut]
            best = max(window.rfind("\n"), window.rfind(" "), window.rfind("，"), window.rfind("。"), window.rfind("；"))
            if best >= int(cut * 0.6):
                cut = best + 1
                while cut > 1 and self.count(remaining[:cut]) > max_tokens:
                    cut -= 1
            piece = remaining[:cut]
            pieces.append(piece)
            remaining = remaining[cut:]
        return [p for p in pieces if p.strip()]


def build_embedding_text(heading_path: Iterable[str], content: str) -> str:
    path = " > ".join(h.strip() for h in heading_path if h and h.strip())
    if path:
        return f"{path}\n{content}"
    return content


def sha256_hex(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
