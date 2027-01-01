"""Two-pass Huber epsilon-contamination filter for mixed human + RLHF user corpora."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from idiolect.stylometry import (
    RegisterName,
    StylometricVector,
    extract_prose,
    extract_stylometric_vector,
    mean_vector,
)

type AuthenticityVerdict = Literal["accepted", "quarantined", "rejected_ai"]

_AI_CLICHE_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "hope-finds-you-well",
        re.compile(r"\bi hope this (?:email|message|note) finds you well\b", re.IGNORECASE),
        0.28,
    ),
    (
        "dont-hesitate-to-reach-out",
        re.compile(r"\bplease (?:do not|don't) hesitate to reach out\b", re.IGNORECASE),
        0.20,
    ),
    (
        "worth-noting",
        re.compile(
            r"\bit(?:'s| is) worth (?:noting|mentioning|highlighting) that\b", re.IGNORECASE
        ),
        0.22,
    ),
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE), 0.26),
    (
        "tapestry-or-testament",
        re.compile(r"\b(?:rich tapestry|tapestry of|testament to)\b", re.IGNORECASE),
        0.28,
    ),
    (
        "underscores-importance",
        re.compile(r"\bunderscores? the (?:importance|need|significance|value)\b", re.IGNORECASE),
        0.24,
    ),
    (
        "pivotal-multifaceted",
        re.compile(
            r"\b(?:pivotal role|multifaceted|meticulously|seamlessly integrat)", re.IGNORECASE
        ),
        0.22,
    ),
    (
        "upfront-time-saver",
        re.compile(r"\b(?:to save us both time|i want to be upfront[ \t]*[—,-])", re.IGNORECASE),
        0.28,
    ),
    (
        "right-in-wheelhouse",
        re.compile(r"\bright in (?:my|our) wheelhouse\b", re.IGNORECASE),
        0.26,
    ),
    (
        "appreciate-wishing",
        re.compile(r"\bappreciate you reaching out,? and wishing you\b", re.IGNORECASE),
        0.22,
    ),
)

_BOLD_LEAD_BULLET_RE = re.compile(
    r"^[ \t]*(?:[-*•]|\d+\.)[ \t]+\*\*[^*\n]{2,60}?(?::\*\*|\*\*[ \t]*[-—:])",
    re.MULTILINE,
)
_TEMPLATE_HEADING_RE = re.compile(
    r"^#{2,3}[ \t]+(?:Summary|Scope|Purpose|Goal|Acceptance [Cc]riteria|"
    r"Implemented Tools|Changes|Product decisions|Release gates|Test [Pp]lan|Verification)\b",
    re.MULTILINE,
)
_CHECKBOX_RE = re.compile(r"^[ \t]*-[ \t]+\[[ xX]\][ \t]+", re.MULTILINE)
_UNSPACED_EM_PIVOT_RE = re.compile(r"[^\W_]\u2014[^\W_]", re.UNICODE)


@dataclass(frozen=True, slots=True)
class CorpusSample:
    """Single historical text sample authored under a user's account."""

    sample_id: str
    author_id: str
    register: RegisterName
    text: str
    trusted_human: bool = False
    ground_truth_ai: bool | None = None


@dataclass(frozen=True, slots=True)
class AuthenticityReport:
    """Authenticity assessment for one candidate sample."""

    human_score: float
    verdict: AuthenticityVerdict
    signals: tuple[str, ...]
    vector: StylometricVector


@dataclass(frozen=True, slots=True)
class FilteredCorpus:
    """Result of two-pass AI-contamination filtering over an author's corpus."""

    accepted: tuple[CorpusSample, ...]
    rejected: tuple[CorpusSample, ...]
    reports: dict[str, AuthenticityReport]


def assess_authenticity(
    text: str,
    *,
    register: RegisterName = "general",
    trusted_human: bool = False,
    anchor: StylometricVector | None = None,
    min_human_score: float = 0.65,
    precomputed_prose: str | None = None,
    precomputed_vector: StylometricVector | None = None,
) -> AuthenticityReport:
    """Score whether a sample is organic user writing vs. RLHF-generated/polished."""
    prose = precomputed_prose if precomputed_prose is not None else extract_prose(text)
    vec = (
        precomputed_vector
        if precomputed_vector is not None
        else extract_stylometric_vector(prose, already_extracted_prose=True)
    )
    if trusted_human:
        return AuthenticityReport(
            human_score=1.0,
            verdict="accepted",
            signals=("trusted-human-anchor",),
            vector=vec,
        )

    feats = vec.as_dict()
    penalty = 0.0
    bonus = 0.0
    signals: list[str] = []

    for label, pattern, weight in _AI_CLICHE_PATTERNS:
        if pattern.search(prose):
            penalty += weight
            signals.append(f"ai-phrase:{label}")

    bold_bullets = len(_BOLD_LEAD_BULLET_RE.findall(prose))
    if bold_bullets >= 2:
        penalty += 0.42 if register in ("email", "chat") else 0.36
        signals.append(f"bold-lead-listicle({bold_bullets})")

    headings = len(_TEMPLATE_HEADING_RE.findall(prose))
    checkboxes = len(_CHECKBOX_RE.findall(prose))
    if headings >= 2 or (headings >= 1 and (checkboxes >= 2 or bold_bullets >= 1)):
        penalty += 0.58 if headings >= 3 else 0.45
        signals.append(f"structured-template(h={headings},cb={checkboxes})")

    em_pivots = len(_UNSPACED_EM_PIVOT_RE.findall(prose))
    if prose.count("—") >= 2 and feats["em_dash_per_1k"] >= 12.0:
        penalty += 0.18
        signals.append("high-em-dash-density")
    elif em_pivots >= 1 and register in ("email", "chat"):
        penalty += 0.16
        signals.append("unspaced-em-dash-pivot")

    sent_mean = feats["sent_mean_words"]
    sent_std = feats["sent_std_words"]
    if (
        vec.sentence_count >= 4
        and 15.0 <= sent_mean <= 27.0
        and (sent_std / max(1.0, sent_mean)) < 0.26
        and feats["short_sentence_rate"] == 0.0
    ):
        penalty += 0.20
        signals.append("uniform-medium-long-sentences")

    if feats["hedge_per_100w"] >= 2.2 and vec.word_count >= 30:
        penalty += 0.12
        signals.append("elevated-hedging")

    if bold_bullets < 2 and headings == 0:
        if feats["lowercase_start_rate"] >= 0.18 and vec.sentence_count >= 2:
            bonus += 0.14
            signals.append("organic-lowercase-starts")
        if (
            vec.sentence_count >= 3
            and feats["short_sentence_rate"] >= 0.25
            and (sent_std / max(1.0, sent_mean)) >= 0.45
            and penalty == 0.0
        ):
            bonus += 0.10
            signals.append("organic-high-burstiness")

    if anchor is not None and anchor.word_count >= 30 and vec.word_count >= 20:
        anchor_feats = anchor.as_dict()
        if anchor_feats["em_dash_per_1k"] < 1.0 and prose.count("—") >= 1:
            penalty += 0.22
            signals.append("anchor-mismatch:unexpected-em-dash")
        if anchor_feats["contraction_per_100w"] < 0.8 and feats["contraction_per_100w"] >= 2.5:
            penalty += 0.22
            signals.append("anchor-mismatch:elevated-contractions")
        if (
            anchor_feats["sent_mean_words"] <= 13.0
            and sent_mean >= anchor_feats["sent_mean_words"] + 8.0
        ):
            penalty += 0.14
            signals.append("anchor-mismatch:inflated-sentence-length")

    score = max(0.0, min(1.0, 1.0 - penalty + bonus))
    verdict: AuthenticityVerdict
    if score >= min_human_score:
        verdict = "accepted"
    elif score >= 0.45:
        verdict = "quarantined"
    else:
        verdict = "rejected_ai"

    return AuthenticityReport(
        human_score=round(score, 4),
        verdict=verdict,
        signals=tuple(signals),
        vector=vec,
    )


def filter_contaminated_corpus(
    samples: list[CorpusSample],
    *,
    min_human_score: float = 0.65,
) -> FilteredCorpus:
    """Two-pass robust filter separating organic author samples from AI-contaminated items."""
    cached: list[tuple[CorpusSample, str, StylometricVector]] = []
    anchor_candidates: list[StylometricVector] = []

    for sample in samples:
        prose = extract_prose(sample.text)
        vec = extract_stylometric_vector(prose, already_extracted_prose=True)
        cached.append((sample, prose, vec))
        pass1 = assess_authenticity(
            prose,
            register=sample.register,
            trusted_human=sample.trusted_human,
            min_human_score=min_human_score,
            precomputed_prose=prose,
            precomputed_vector=vec,
        )
        if pass1.human_score >= 0.82 and vec.word_count >= 12:
            anchor_candidates.append(vec)

    anchor = mean_vector(anchor_candidates) if anchor_candidates else None

    accepted: list[CorpusSample] = []
    rejected: list[CorpusSample] = []
    reports: dict[str, AuthenticityReport] = {}

    for sample, prose, vec in cached:
        final_report = assess_authenticity(
            prose,
            register=sample.register,
            trusted_human=sample.trusted_human,
            anchor=anchor,
            min_human_score=min_human_score,
            precomputed_prose=prose,
            precomputed_vector=vec,
        )
        reports[sample.sample_id] = final_report
        if final_report.verdict == "accepted" and vec.word_count >= 3:
            accepted.append(sample)
        else:
            rejected.append(sample)

    return FilteredCorpus(
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        reports=reports,
    )
