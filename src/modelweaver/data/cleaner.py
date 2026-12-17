"""Text normalization, HTML/noise stripping, control-char cleanup, and PII scrubbing."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field


@dataclass
class CleanStats:
    """Tracks cleaning transformations applied across a dataset."""

    texts_processed: int = 0
    html_blocks_stripped: int = 0
    control_chars_removed: int = 0
    nfkc_changed: int = 0
    pii_redactions: dict[str, int] = field(
        default_factory=lambda: {
            "api_key": 0,
            "email": 0,
            "phone": 0,
            "id_card": 0,
        }
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "texts_processed": self.texts_processed,
            "html_blocks_stripped": self.html_blocks_stripped,
            "control_chars_removed": self.control_chars_removed,
            "nfkc_changed": self.nfkc_changed,
            "pii_redactions": dict(self.pii_redactions),
            "total_pii_redacted": sum(self.pii_redactions.values()),
        }


class TextCleaner:
    """Deterministic text cleaner tailored for noisy enterprise vertical corpora."""

    _SCRIPT_STYLE_RE = re.compile(
        r"<(script|style)\b[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL
    )
    _HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*?>")
    _CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
    _MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

    # PII & secret patterns
    _API_KEY_RE = re.compile(
        r"(?:Bearer\s+[A-Za-z0-9._\-]{16,}|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})"
    )
    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
    _CN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
    _CN_ID_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")

    _SMART_QUOTE_MAP = str.maketrans(
        {
            "\u201c": '"',
            "\u201d": '"',
            "\u2018": "'",
            "\u2019": "'",
            "\u00a0": " ",
        }
    )

    def __init__(self, scrub_pii: bool = True, normalize_nfkc: bool = True) -> None:
        self.scrub_pii = scrub_pii
        self.normalize_nfkc = normalize_nfkc
        self.stats = CleanStats()

    def clean(self, text: str) -> str:
        """Apply full cleaning pipeline to a single text string."""
        if not text:
            return ""
        self.stats.texts_processed += 1
        cleaned = text

        # 1. Strip script/style blocks and HTML tags, then decode HTML entities
        cleaned, script_n = self._SCRIPT_STYLE_RE.subn(" ", cleaned)
        cleaned, tag_n = self._HTML_TAG_RE.subn(" ", cleaned)
        if script_n or tag_n:
            self.stats.html_blocks_stripped += script_n + tag_n
        cleaned = html.unescape(cleaned)

        # 2. Remove invisible control & zero-width characters
        cleaned, ctrl_n = self._CONTROL_CHAR_RE.subn("", cleaned)
        if ctrl_n:
            self.stats.control_chars_removed += ctrl_n

        # 3. Unicode NFKC normalization + smart quote standardization
        if self.normalize_nfkc:
            nfkc = unicodedata.normalize("NFKC", cleaned).translate(self._SMART_QUOTE_MAP)
            if nfkc != cleaned:
                self.stats.nfkc_changed += 1
            cleaned = nfkc

        # 4. PII & secret scrubbing
        if self.scrub_pii:
            cleaned, n_key = self._API_KEY_RE.subn("[REDACTED_API_KEY]", cleaned)
            cleaned, n_email = self._EMAIL_RE.subn("[REDACTED_EMAIL]", cleaned)
            cleaned, n_phone = self._CN_PHONE_RE.subn("[REDACTED_PHONE]", cleaned)
            cleaned, n_id = self._CN_ID_RE.subn("[REDACTED_ID]", cleaned)
            self.stats.pii_redactions["api_key"] += n_key
            self.stats.pii_redactions["email"] += n_email
            self.stats.pii_redactions["phone"] += n_phone
            self.stats.pii_redactions["id_card"] += n_id

        # 5. Canonicalize line endings and collapse noisy whitespace
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = self._MULTI_SPACE_RE.sub(" ", cleaned)
        cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
        cleaned = self._MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        return cleaned.strip()
