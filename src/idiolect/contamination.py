"""Two-pass Huber epsilon-contamination filter for mixed human + RLHF user corpora."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from idiolect.stylometry import (
    RegisterName,
    StylometricVector,
    extract_prose,
    extract_stylometric_vector,
    median_vector,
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


def _anchor_drift_penalty(
    vec: StylometricVector,
    anchor: StylometricVector,
    anchor_word_count: float | None,
) -> tuple[float, list[str]]:
    """Measure directional non-template LLM polish/verbosity drift relative to an organic anchor."""
    feats = vec.as_dict()
    anchor_feats = anchor.as_dict()
    drift = 0.0
    signals: list[str] = []

    if (
        anchor_word_count is not None
        and anchor_word_count > 0.0
        and vec.word_count >= 55
        and vec.word_count >= 1.8 * anchor_word_count
    ):
        drift += min(0.30, 0.16 * math.log(vec.word_count / anchor_word_count))
        signals.append("anchor-drift:verbosity-surge")

    awl_diff = feats["avg_word_length"] - anchor_feats["avg_word_length"]
    if awl_diff >= 0.35 and vec.word_count >= 40:
        drift += min(0.25, 0.25 * (awl_diff / 0.8))
        signals.append("anchor-drift:word-length-inflation")

    if (
        vec.sentence_count >= 3
        and feats["short_sentence_rate"] <= 0.05
        and feats["sent_q25_words"] >= 14.0
    ):
        drift += 0.22
        if feats["lowercase_start_rate"] == 0.0 and anchor_feats["lowercase_start_rate"] >= 0.05:
            drift += 0.10
        signals.append("anchor-drift:polished-uniformity")

    q25_diff = feats["sent_q25_words"] - anchor_feats["sent_q25_words"]
    if q25_diff >= 6.0 and vec.sentence_count >= 3:
        drift += min(0.20, 0.12 * (q25_diff / 8.0))
        signals.append("anchor-drift:sentence-floor-inflation")

    return drift, signals


def assess_authenticity(
    text: str,
    *,
    register: RegisterName = "general",
    trusted_human: bool = False,
    anchor: StylometricVector | None = None,
    anchor_word_count: float | None = None,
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

    if (
        anchor is not None
        and (anchor.word_count >= 12 or anchor_word_count is not None)
        and vec.word_count >= 10
    ):
        anchor_feats = anchor.as_dict()
        if anchor.word_count >= 30 and vec.word_count >= 20:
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

        drift, drift_signals = _anchor_drift_penalty(vec, anchor, anchor_word_count)
        if drift >= 0.30:
            # Map the calibrated 0.30 drift threshold past min_human_score (0.65) when bonus <= 0.10.
            penalty += min(0.58, drift * 1.25)
            signals.extend(drift_signals)
        elif drift >= 0.20:
            penalty += drift * 0.55
            signals.extend(drift_signals)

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
    cell_candidates: dict[tuple[str, RegisterName], list[StylometricVector]] = defaultdict(list)
    author_candidates: dict[str, list[StylometricVector]] = defaultdict(list)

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
        if pass1.human_score >= 0.80 and vec.word_count >= 8:
            cell_candidates[(sample.author_id, sample.register)].append(vec)
            author_candidates[sample.author_id].append(vec)

    def _refine_anchor(vecs: list[StylometricVector]) -> tuple[StylometricVector, float] | None:
        if not vecs:
            return None
        med1, med_wc1 = median_vector(vecs)
        if len(vecs) >= 5:
            ranked = sorted(vecs, key=lambda v: _anchor_drift_penalty(v, med1, med_wc1)[0])
            core = ranked[: max(3, int(len(ranked) * 0.65))]
            return median_vector(core)
        return med1, med_wc1

    cell_anchors: dict[tuple[str, RegisterName], tuple[StylometricVector, float]] = {}
    for key, vecs in cell_candidates.items():
        refined = _refine_anchor(vecs)
        if refined is not None:
            cell_anchors[key] = refined

    author_anchors: dict[str, tuple[StylometricVector, float]] = {}
    for author_id, vecs in author_candidates.items():
        refined = _refine_anchor(vecs)
        if refined is not None:
            author_anchors[author_id] = refined

    accepted: list[CorpusSample] = []
    rejected: list[CorpusSample] = []
    reports: dict[str, AuthenticityReport] = {}

    for sample, prose, vec in cached:
        anchor_pair = cell_anchors.get((sample.author_id, sample.register))
        if anchor_pair is None or len(cell_candidates[(sample.author_id, sample.register)]) < 2:
            anchor_pair = author_anchors.get(sample.author_id)
        anchor_vec, anchor_wc = anchor_pair if anchor_pair is not None else (None, None)

        final_report = assess_authenticity(
            prose,
            register=sample.register,
            trusted_human=sample.trusted_human,
            anchor=anchor_vec,
            anchor_word_count=anchor_wc,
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
