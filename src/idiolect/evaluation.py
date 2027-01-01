"""Four-arm zero-shot cross-register & AI-contamination benchmark harness."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from idiolect.contamination import CorpusSample, filter_contaminated_corpus
from idiolect.factorization import FactorizedIdiolectModel
from idiolect.stylometry import (
    RegisterName,
    StylometricVector,
    extract_stylometric_vector,
    mean_vector,
)


@dataclass(frozen=True, slots=True)
class ArmMetrics:
    """Quantitative metrics for one experimental arm on held-out register predictions."""

    arm_name: str
    heldout_register_distance: float
    rlhf_collapse_ratio: float
    contamination_filter_f1: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Reproducible comparison across all 4 experimental arms."""

    n_authors: int
    contamination_rate: float
    heldout_register: RegisterName
    arms: tuple[ArmMetrics, ...]


_RLHF_TEMPLATES: tuple[str, ...] = (
    (
        "Hi team,\n\nI hope this email finds you well! It's worth noting that this multifaceted "
        "architecture plays a pivotal role in scaling our pipeline — and underscores the importance "
        "of seamless integration.\n\n- **Scalability:** Fosters a comprehensive foundation.\n"
        "- **Velocity:** Please don't hesitate to reach out.\n\nBest,\nAssistant"
    ),
    (
        "Thanks for following up. To save us both time, I want to be upfront—this isn't something "
        "we're evaluating right now, so I'll pass on setting up a call. Appreciate you reaching out, "
        "and wishing you a great start to the quarter."
    ),
    (
        "## Summary\nDelve into the rich tapestry of our distributed runtime.\n\n## Scope\n"
        "- **Core Engine:** Meticulously crafted for throughput.\n"
        "- **Observability:** Seamlessly integrated telemetry.\n\n"
        "## Acceptance criteria\n- [ ] All checks pass\n- [ ] Docs updated"
    ),
)


def _synthesize_organic_sample(
    rng: random.Random,
    *,
    author_idx: int,
    register: RegisterName,
) -> str:
    """Generate distinct synthetic author voices across registers with consistent idiolect traits."""
    terse_non_contracting = author_idx % 2 == 0
    uses_lowercase_chat = author_idx % 3 == 0

    if register == "chat":
        if terse_non_contracting:
            lines = [
                "agreed with the plan. check the open reports before merging.",
                "should we remove the unused adapter? it does not add value here.",
                "merged #42. run the verification suite next.",
            ]
        else:
            lines = [
                "Hey, I'm looking at the staging trace right now; can't reproduce the timeout yet?",
                "Let's keep the cache TTL around five minutes so we don't thrash the database.",
            ]
        chosen = rng.choice(lines)
        return chosen.lower() if uses_lowercase_chat else chosen

    if register == "email":
        if terse_non_contracting:
            body = rng.choice(
                [
                    "Hi Alex,\n\nMy calendar is full today. It is an active week for the team. "
                    "Side note, I cannot join during work hours. What do you think?\n\nBest regards,\n\nAuthor",
                    "Hi Sam,\n\nThis rate will not work for a senior role. I left the proposal at two pages; "
                    "I can trim it down with feedback.\n\nBest regards,\n\nAuthor",
                ]
            )
            return body
        return rng.choice(
            [
                "Hi Jordan,\n\nI've reviewed the draft and think we're close! Could you double-check "
                "whether the latency numbers include cold starts; I'd love to share this by Friday?\n\nCheers,\nAuthor",
                "Hi Taylor,\n\nThanks for sending the updated schedule - I'm free tomorrow afternoon if "
                "you'd like to walk through the rollout plan together?\n\nThanks,\nAuthor",
            ]
        )

    # technical-review (held-out register in benchmark: more formal, multi-clause technical prose)
    if terse_non_contracting:
        return rng.choice(
            [
                "Split the lock helper into a separate module before merging. The current retry path "
                "does not release the handle on timeout. Which version of the driver did you test?",
                "Drop the compatibility wrapper and update the three callers directly. We do not keep "
                "unused fallback branches in the tree. Add a unit test for the empty-input case.",
            ]
        )
    return rng.choice(
        [
            "I've walked through the migration diff and haven't spotted any schema regressions; however, "
            "couldn't we batch the index lookup so we're not querying once per row during backfill?",
            "Nice improvement on the parser throughput - I'd still add a guard around malformed headers "
            "so callers don't hit an unhandled exception when upstream payloads drift?",
        ]
    )


def _compute_filter_f1(samples: list[CorpusSample]) -> float:
    filtered = filter_contaminated_corpus(samples)
    rejected_ids = {s.sample_id for s in filtered.rejected}
    tp = sum(1 for s in samples if s.ground_truth_ai and s.sample_id in rejected_ids)
    fp = sum(1 for s in samples if not s.ground_truth_ai and s.sample_id in rejected_ids)
    fn = sum(1 for s in samples if s.ground_truth_ai and s.sample_id not in rejected_ids)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 1.0


def run_synthetic_cross_register_benchmark(
    *,
    n_authors: int = 8,
    contamination_rate: float = 0.30,
    seed: int = 42,
) -> BenchmarkReport:
    """Evaluate 4 arms on zero-shot held-out register prediction under epsilon AI contamination.

    Protocol:
    - Training registers for target authors: {'chat', 'email'}, corrupted with `contamination_rate`
      RLHF-generated samples under the same author_id.
    - Reference population on `technical-review` (held-out for each evaluated author in leave-one-out)
      supplies register shift estimation beta_{technical-review} without leaking the target author's
      held-out texts.
    """
    rng = random.Random(seed)  # noqa: S311
    heldout_reg: RegisterName = "technical-review"
    train_regs: tuple[RegisterName, ...] = ("chat", "email")

    train_corpus: list[CorpusSample] = []
    heldout_truth: dict[str, StylometricVector] = {}
    per_author_train: dict[str, list[CorpusSample]] = {}

    sample_seq = 0
    for idx in range(n_authors):
        author_id = f"author-{idx:02d}"
        author_train: list[CorpusSample] = []
        for reg in train_regs:
            for _ in range(6):
                sample_seq += 1
                is_ai = rng.random() < contamination_rate
                text = (
                    rng.choice(_RLHF_TEMPLATES)
                    if is_ai
                    else _synthesize_organic_sample(rng, author_idx=idx, register=reg)
                )
                item = CorpusSample(
                    sample_id=f"s-{sample_seq:04d}",
                    author_id=author_id,
                    register=reg,
                    text=text,
                    ground_truth_ai=is_ai,
                )
                author_train.append(item)
                train_corpus.append(item)
        per_author_train[author_id] = author_train

        heldout_vecs = [
            extract_stylometric_vector(
                _synthesize_organic_sample(rng, author_idx=idx, register=heldout_reg)
            )
            for _ in range(5)
        ]
        heldout_truth[author_id] = mean_vector(heldout_vecs)

    # Population reference on held-out register from disjoint reference authors for leave-one-out.
    ref_review_samples: list[CorpusSample] = []
    for idx in range(n_authors):
        author_id = f"author-{idx:02d}"
        for _ in range(3):
            sample_seq += 1
            ref_review_samples.append(
                CorpusSample(
                    sample_id=f"ref-{sample_seq:04d}",
                    author_id=author_id,
                    register=heldout_reg,
                    text=_synthesize_organic_sample(rng, author_idx=idx, register=heldout_reg),
                    ground_truth_ai=False,
                )
            )

    rlhf_prior = mean_vector([extract_stylometric_vector(t) for t in _RLHF_TEMPLATES])
    f1_scores = [_compute_filter_f1(items) for items in per_author_train.values()]
    avg_f1 = sum(f1_scores) / len(f1_scores)

    def _eval_predictions(preds: dict[str, StylometricVector]) -> tuple[float, float]:
        dists: list[float] = []
        collapse_ratios: list[float] = []
        for author_id, truth in heldout_truth.items():
            pred = preds[author_id]
            d_truth = pred.l2_distance(truth)
            d_rlhf = pred.l2_distance(rlhf_prior)
            dists.append(d_truth)
            collapse_ratios.append(d_truth / max(1e-6, d_truth + d_rlhf))
        return sum(dists) / len(dists), sum(collapse_ratios) / len(collapse_ratios)

    # Arm 0: Unconditioned RLHF baseline.
    arm0_preds = dict.fromkeys(heldout_truth, rlhf_prior)
    d0, c0 = _eval_predictions(arm0_preds)

    # Arm 1: Unfiltered monolithic static centroid (poisoned by AI history, ignores register shift).
    arm1_preds = {
        u: mean_vector([extract_stylometric_vector(s.text) for s in items])
        for u, items in per_author_train.items()
    }
    d1, c1 = _eval_predictions(arm1_preds)

    # Arm 2: Filtered monolithic static centroid (removes AI history, still single static vector).
    arm2_preds: dict[str, StylometricVector] = {}
    for u, items in per_author_train.items():
        clean = filter_contaminated_corpus(items).accepted or tuple(items)
        arm2_preds[u] = mean_vector([extract_stylometric_vector(s.text) for s in clean])
    d2, c2 = _eval_predictions(arm2_preds)

    # Arm 3: Leave-one-author-out zero-shot factorized idiolect (filter AI + mu_0 + beta_r + alpha_u).
    arm3_preds: dict[str, StylometricVector] = {}
    for target_u in heldout_truth:
        loo_samples = list(train_corpus) + [
            s for s in ref_review_samples if s.author_id != target_u
        ]
        model = FactorizedIdiolectModel.fit(loo_samples, filter_ai=True)
        arm3_preds[target_u] = model.predict_target(target_u, heldout_reg)
    d3, c3 = _eval_predictions(arm3_preds)

    if math.isnan(d3):
        msg = "NaN held-out distance in factorized idiolect benchmark"
        raise RuntimeError(msg)
    return BenchmarkReport(
        n_authors=n_authors,
        contamination_rate=contamination_rate,
        heldout_register=heldout_reg,
        arms=(
            ArmMetrics("Arm 0: Unconditioned-RLHF", round(d0, 4), round(c0, 4), None),
            ArmMetrics("Arm 1: Unfiltered-Monolithic", round(d1, 4), round(c1, 4), None),
            ArmMetrics("Arm 2: Filtered-Monolithic", round(d2, 4), round(c2, 4), round(avg_f1, 4)),
            ArmMetrics("Arm 3: Idiolect-Factorized", round(d3, 4), round(c3, 4), round(avg_f1, 4)),
        ),
    )
