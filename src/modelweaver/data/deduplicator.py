"""Exact SHA-256 and 64-bit SimHash near-duplicate removal with banded LSH indexing."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

_WS_RE = re.compile(r"\s+")
_LATIN_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def canonicalize_for_hash(text: str) -> str:
    """Normalize casing and whitespace for deterministic duplicate fingerprinting."""
    return _WS_RE.sub(" ", text.strip().lower())


def extract_shingles(text: str) -> list[str]:
    """Extract mixed Latin word 2-shingles and CJK character 2-grams."""
    norm = canonicalize_for_hash(text)
    if not norm:
        return []

    features: list[str] = []
    words = _LATIN_WORD_RE.findall(norm)
    if len(words) == 1:
        features.append(f"w:{words[0]}")
    else:
        for i in range(len(words)):
            features.append(f"w:{words[i]}")
            if i + 1 < len(words):
                features.append(f"w2:{words[i]}_{words[i + 1]}")

    for span in _CJK_SPAN_RE.findall(norm):
        if len(span) == 1:
            features.append(f"c:{span}")
        else:
            for i in range(len(span) - 1):
                features.append(f"c2:{span[i : i + 2]}")

    if not features:
        # Fallback for symbol-heavy snippets
        features = [f"g:{norm[i : i + 3]}" for i in range(max(1, len(norm) - 2))]
    return features


def compute_simhash64(text: str) -> int:
    """Compute a deterministic 64-bit SimHash fingerprint using BLAKE2b."""
    shingles = extract_shingles(text)
    if not shingles:
        return 0

    bit_weights = [0] * 64
    for token in shingles:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, byteorder="big", signed=False)
        for bit in range(64):
            if (h >> bit) & 1:
                bit_weights[bit] += 1
            else:
                bit_weights[bit] -= 1

    fingerprint = 0
    for bit, weight in enumerate(bit_weights):
        if weight >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance64(a: int, b: int) -> int:
    """Fast 64-bit Hamming distance via Python int.bit_count()."""
    return (a ^ b).bit_count()


@dataclass
class DedupStats:
    total_seen: int = 0
    duplicates_removed: int = 0

    @property
    def kept(self) -> int:
        return self.total_seen - self.duplicates_removed


class ExactDeduplicator:
    """Removes exact duplicates via SHA-256 over canonicalized payloads."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.stats = DedupStats()

    def is_duplicate(self, text: str) -> bool:
        self.stats.total_seen += 1
        digest = hashlib.sha256(canonicalize_for_hash(text).encode("utf-8")).hexdigest()
        if digest in self._seen:
            self.stats.duplicates_removed += 1
            return True
        self._seen.add(digest)
        return False


class SimHashDeduplicator:
    """Near-duplicate detector using 64-bit SimHash + banded inverted index.

    For hamming_threshold <= 3, splitting 64 bits into 4 bands of 16 bits guarantees
    by the pigeonhole principle that any near-duplicate shares at least one exact band.
    For larger thresholds, falls back cleanly to exact scan over stored fingerprints.
    """

    def __init__(self, hamming_threshold: int = 3) -> None:
        if not 0 <= hamming_threshold <= 16:
            raise ValueError("hamming_threshold must be between 0 and 16")
        self.hamming_threshold = hamming_threshold
        self._num_bands = 4
        self._band_bits = 16
        self._band_mask = (1 << self._band_bits) - 1
        self._buckets: list[dict[int, list[int]]] = [
            defaultdict(list) for _ in range(self._num_bands)
        ]
        self._fingerprints: list[int] = []
        self.stats = DedupStats()

    def _bands(self, fp: int) -> list[int]:
        return [(fp >> (i * self._band_bits)) & self._band_mask for i in range(self._num_bands)]

    def is_duplicate(self, text: str) -> bool:
        self.stats.total_seen += 1
        fp = compute_simhash64(text)

        if self.hamming_threshold < self._num_bands:
            candidates: set[int] = set()
            bands = self._bands(fp)
            for idx, band_val in enumerate(bands):
                candidates.update(self._buckets[idx].get(band_val, ()))
            for cand_idx in candidates:
                if hamming_distance64(fp, self._fingerprints[cand_idx]) <= self.hamming_threshold:
                    self.stats.duplicates_removed += 1
                    return True
            new_idx = len(self._fingerprints)
            self._fingerprints.append(fp)
            for idx, band_val in enumerate(bands):
                self._buckets[idx][band_val].append(new_idx)
            return False

        # Larger threshold fallback
        for existing in self._fingerprints:
            if hamming_distance64(fp, existing) <= self.hamming_threshold:
                self.stats.duplicates_removed += 1
                return True
        self._fingerprints.append(fp)
        return False
