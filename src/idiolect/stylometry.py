"""Deterministic 16-dimensional interpretable stylometric feature extractor."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

type RegisterName = Literal[
    "general",
    "chat",
    "email",
    "technical-review",
    "academic-essay",
    "spoken-narration",
]

REGISTER_NAMES: tuple[RegisterName, ...] = (
    "general",
    "chat",
    "email",
    "technical-review",
    "academic-essay",
    "spoken-narration",
)

FEATURE_NAMES: tuple[str, ...] = (
    "sent_mean_words",
    "sent_std_words",
    "sent_q25_words",
    "sent_q50_words",
    "sent_q75_words",
    "burstiness",
    "short_sentence_rate",
    "avg_word_length",
    "lexical_mattr",
    "em_dash_per_1k",
    "hyphen_dash_per_1k",
    "semicolon_per_1k",
    "question_per_1k",
    "lowercase_start_rate",
    "contraction_per_100w",
    "hedge_per_100w",
)

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE_RE = re.compile(r"`[^`\n]{1,120}`")
_INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
_HEADING_LINE_RE = re.compile(r"^#{1,6}[ \t]+.*$", re.MULTILINE)
_SALUTATION_LINE_RE = re.compile(
    r"^[ \t]*(?:hi|hey|hello|dear|merhaba|selam|good (?:morning|afternoon|evening))"
    r"(?:[ \t]+[^\s,!:]{1,24}){0,3}[,!:]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_SIGNOFF_BLOCK_RE = re.compile(
    r"^[ \t]*(?:best|best regards|thanks|thank you|cheers|regards|kind regards|"
    r"warm regards|sincerely|selamlar|teşekkürler)[,!]?[ \t]*"
    r"(?:\n[ \t]*[^\s,!:]{1,24}(?:[ \t]+[^\s,!:]{1,24}){0,2}[ \t]*)*$",
    re.IGNORECASE | re.MULTILINE,
)
_BARE_EMAIL_LINE_RE = re.compile(
    r"^[A-Za-z0-9_%+-]{1,64}(?:\.[A-Za-z0-9_%+-]{1,64}){0,8}"
    r"@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24}$"
)
_BARE_URL_LINE_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_BARE_PHONE_LINE_RE = re.compile(r"^\+?\d[\d \t().-]{7,}$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
_BULLET_CODE_LEAD_RE = re.compile(r"^(?:[-*\u2022]|\d+\.)[ \t]+(?:\*\*|CODE_REF)")
_LEAD_TOKEN_RE = re.compile(
    r"^[\"'(\[\u2018\u201c \t]*([^\s\"'()\[\]\u2018\u201c]+)",
    re.UNICODE,
)

_HEDGE_WORDS: frozenset[str] = frozenset(
    {
        "perhaps",
        "somewhat",
        "arguably",
        "potentially",
        "seemingly",
        "generally",
        "typically",
        "essentially",
        "basically",
        "slightly",
        "fairly",
        "relatively",
    }
)


@dataclass(frozen=True, slots=True)
class StylometricVector:
    """Interpretable 16-dimensional stylometric coordinates for a text or author centroid."""

    coords: tuple[float, ...]
    word_count: int
    sentence_count: int

    def __post_init__(self) -> None:
        if len(self.coords) != len(FEATURE_NAMES):
            msg = f"Expected {len(FEATURE_NAMES)} coordinates, got {len(self.coords)}"
            raise ValueError(msg)

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.coords, strict=True))

    def l2_distance(
        self, other: StylometricVector, scales: tuple[float, ...] | None = None
    ) -> float:
        """Compute scale-normalized Euclidean distance between two stylometric vectors."""
        weights = scales or _DEFAULT_FEATURE_SCALES
        sq = 0.0
        for a, b, s in zip(self.coords, other.coords, weights, strict=True):
            denom = s if s > 1e-6 else 1.0
            sq += ((a - b) / denom) ** 2
        return math.sqrt(sq / len(self.coords))


_DEFAULT_FEATURE_SCALES: tuple[float, ...] = (
    8.0,  # sent_mean_words
    5.0,  # sent_std_words
    6.0,  # sent_q25_words
    8.0,  # sent_q50_words
    10.0,  # sent_q75_words
    0.25,  # burstiness
    0.25,  # short_sentence_rate
    0.8,  # avg_word_length
    0.15,  # lexical_mattr
    6.0,  # em_dash_per_1k
    6.0,  # hyphen_dash_per_1k
    5.0,  # semicolon_per_1k
    8.0,  # question_per_1k
    0.25,  # lowercase_start_rate
    2.0,  # contraction_per_100w
    1.5,  # hedge_per_100w
)


def extract_prose(raw_text: str) -> str:
    """Strip fenced code blocks, quoted replies, email thread dividers, and contact footers."""
    text = raw_text.replace("\r\n", "\n")
    text = _FENCED_CODE_RE.sub(" ", text)
    text = _INLINE_CODE_RE.sub("CODE_REF", text)
    text = _INLINE_URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)

    kept: list[str] = []
    for line in text.split("\n"):
        trimmed = line.strip()
        if trimmed.startswith(">"):
            continue
        if len(trimmed) >= 6 and set(trimmed) == {"_"}:
            break
        if trimmed.lower().startswith("on ") and trimmed.lower().endswith("wrote:"):
            break
        if trimmed.startswith("---") and "original message" in trimmed.lower():
            break
        if kept and re.match(r"^(?:from|sent|to|subject):\s+.+$", trimmed, re.IGNORECASE):
            break
        kept.append(line)

    while kept:
        tail = kept[-1].strip()
        if not tail:
            kept.pop()
            continue
        if (
            _BARE_URL_LINE_RE.match(tail)
            or _BARE_EMAIL_LINE_RE.match(tail)
            or _BARE_PHONE_LINE_RE.match(tail)
        ):
            kept.pop()
            continue
        break

    return "\n".join(kept).strip()


def _quantile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    base = math.floor(pos)
    rest = pos - base
    lo = float(sorted_vals[base])
    hi = float(sorted_vals[min(base + 1, len(sorted_vals) - 1)])
    return lo + rest * (hi - lo)


def _moving_average_ttr(words: list[str], window: int = 50) -> float:
    if not words:
        return 0.0
    lowered = [w.lower() for w in words]
    if len(lowered) <= window:
        return len(set(lowered)) / len(lowered)
    total = 0.0
    steps = 0
    for idx in range(0, len(lowered) - window + 1, 10):
        chunk = lowered[idx : idx + window]
        total += len(set(chunk)) / window
        steps += 1
    return total / steps if steps > 0 else len(set(lowered)) / len(lowered)


def _split_body_sentences(prose: str) -> list[str]:
    without_envelope = _HEADING_LINE_RE.sub(" ", prose)
    without_envelope = _SIGNOFF_BLOCK_RE.sub(" ", without_envelope)
    without_envelope = _SALUTATION_LINE_RE.sub(" ", without_envelope)
    sentences: list[str] = []
    for line in re.sub(r"\n{2,}", "\n", without_envelope).split("\n"):
        for piece in _SENT_SPLIT_RE.split(line):
            cleaned = piece.strip()
            if cleaned and any(ch.isalnum() for ch in cleaned):
                sentences.append(cleaned)
    return sentences


def extract_stylometric_vector(
    raw_text: str,
    *,
    already_extracted_prose: bool = False,
) -> StylometricVector:
    """Compute the 16-dimensional StylometricVector for a single text sample."""
    prose = raw_text if already_extracted_prose else extract_prose(raw_text)
    sentences = _split_body_sentences(prose)
    all_words = [w for w in _WORD_RE.findall(prose) if w != "CODE_REF"]
    word_count = len(all_words)

    sent_counts = [len([w for w in _WORD_RE.findall(s) if w != "CODE_REF"]) for s in sentences]
    sent_counts = [c for c in sent_counts if c > 0]
    sorted_counts = sorted(sent_counts)
    n_sent = len(sent_counts)

    mean_w = sum(sent_counts) / n_sent if n_sent > 0 else 0.0
    var_w = sum((c - mean_w) ** 2 for c in sent_counts) / n_sent if n_sent > 1 else 0.0
    std_w = math.sqrt(var_w)
    burstiness = (std_w - mean_w) / (std_w + mean_w) if (mean_w + std_w) > 0 else 0.0
    short_rate = sum(1 for c in sent_counts if c <= 6) / n_sent if n_sent > 0 else 0.0

    scale_1k = 1000.0 / word_count if word_count > 0 else 0.0
    scale_100 = 100.0 / word_count if word_count > 0 else 0.0

    lowercase_starts = 0
    alpha_starts = 0
    for sent in sentences:
        if _BULLET_CODE_LEAD_RE.match(sent):
            continue
        lead_match = _LEAD_TOKEN_RE.match(sent)
        lead = lead_match.group(1) if lead_match else ""
        if lead and "_" not in lead and "-" not in lead and lead != "CODE_REF":
            first_alpha = next((ch for ch in lead if ch.isalpha()), "")
            if first_alpha:
                alpha_starts += 1
                if first_alpha.islower():
                    lowercase_starts += 1

    contractions = sum(1 for w in all_words if "'" in w or "\u2019" in w)
    hedges = sum(1 for w in all_words if w.lower() in _HEDGE_WORDS)
    avg_word_len = sum(len(w) for w in all_words) / word_count if word_count > 0 else 0.0

    em_dashes = prose.count("—") + prose.count("--")
    hyphen_dashes = prose.count(" - ")
    semicolons = prose.count(";")
    questions = prose.count("?")

    coords: tuple[float, ...] = (
        mean_w,
        std_w,
        _quantile(sorted_counts, 0.25),
        _quantile(sorted_counts, 0.50),
        _quantile(sorted_counts, 0.75),
        burstiness,
        short_rate,
        avg_word_len,
        _moving_average_ttr(all_words),
        em_dashes * scale_1k,
        hyphen_dashes * scale_1k,
        semicolons * scale_1k,
        questions * scale_1k,
        lowercase_starts / alpha_starts if alpha_starts > 0 else 0.0,
        contractions * scale_100,
        hedges * scale_100,
    )
    return StylometricVector(coords=coords, word_count=word_count, sentence_count=n_sent)


def mean_vector(vectors: list[StylometricVector]) -> StylometricVector:
    """Compute the word-weighted centroid of multiple stylometric vectors."""
    if not vectors:
        return StylometricVector(
            coords=tuple(0.0 for _ in FEATURE_NAMES),
            word_count=0,
            sentence_count=0,
        )
    total_words = sum(max(1, v.word_count) for v in vectors)
    acc = [0.0] * len(FEATURE_NAMES)
    for vec in vectors:
        weight = max(1, vec.word_count) / total_words
        for idx, val in enumerate(vec.coords):
            acc[idx] += val * weight
    return StylometricVector(
        coords=tuple(acc),
        word_count=sum(v.word_count for v in vectors),
        sentence_count=sum(v.sentence_count for v in vectors),
    )


def _median_sorted(vals: list[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    return vals[mid] if n % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])


def median_vector(vectors: list[StylometricVector]) -> tuple[StylometricVector, float]:
    """Compute the coordinate-wise median vector and median word count."""
    if not vectors:
        empty = StylometricVector(
            coords=tuple(0.0 for _ in FEATURE_NAMES),
            word_count=0,
            sentence_count=0,
        )
        return empty, 0.0
    coords = tuple(
        _median_sorted(sorted(v.coords[d] for v in vectors)) for d in range(len(FEATURE_NAMES))
    )
    med_wc = _median_sorted(sorted(float(v.word_count) for v in vectors))
    med_sc = round(_median_sorted(sorted(float(v.sentence_count) for v in vectors)))
    return (
        StylometricVector(
            coords=coords,
            word_count=round(med_wc),
            sentence_count=int(med_sc),
        ),
        med_wc,
    )
