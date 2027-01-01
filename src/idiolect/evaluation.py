"""Multi-arm zero-shot cross-register, AI-contamination, and cross-lingual evaluation harness."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from idiolect.contamination import CorpusSample, filter_contaminated_corpus
from idiolect.corpora import (
    MultiRegisterCorpus,
    load_authbench_crosslingual,
    load_beemo_contamination,
    load_crossnews,
    load_mac_en,
    load_mage_contamination,
)
from idiolect.factorization import FactorizedIdiolectModel
from idiolect.stylometry import (
    FEATURE_NAMES,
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
    """Reproducible comparison across all 4 synthetic experimental arms."""

    n_authors: int
    contamination_rate: float
    heldout_register: RegisterName
    arms: tuple[ArmMetrics, ...]


@dataclass(frozen=True, slots=True)
class MultiSeedArmMetrics:
    """Multi-seed mean and 95% confidence interval for one experimental arm."""

    arm_name: str
    heldout_l2_mean: float
    heldout_l2_ci95: float
    collapse_mean: float
    collapse_ci95: float
    filter_precision: float | None = None
    filter_recall: float | None = None
    filter_f1: float | None = None
    clean_fpr: float | None = None


@dataclass(frozen=True, slots=True)
class RealBenchmarkReport:
    """Reproducible real-corpus cross-register evaluation across 7 experimental arms."""

    corpus_name: str
    contamination_source: str
    source_register: RegisterName
    target_register: RegisterName
    n_authors: int
    contamination_rate: float
    min_human_score: float
    seeds: tuple[int, ...]
    arms: tuple[MultiSeedArmMetrics, ...]


@dataclass(frozen=True, slots=True)
class CrossLingualResult:
    """Leave-one-author-out cross-lingual L1->L2 transfer evaluation."""

    source_lang: str
    target_lang: str
    n_authors: int
    monolithic_l2: float
    pop_lang_mean_l2: float
    unshrunk_l2: float
    factorized_eb_l2: float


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

RLHF_TEMPLATE_POOL: tuple[str, ...] = _RLHF_TEMPLATES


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
            return rng.choice(
                [
                    "Hi Alex,\n\nMy calendar is full today. It is an active week for the team. "
                    "Side note, I cannot join during work hours. What do you think?\n\nBest regards,\n\nAuthor",
                    "Hi Sam,\n\nThis rate will not work for a senior role. I left the proposal at two pages; "
                    "I can trim it down with feedback.\n\nBest regards,\n\nAuthor",
                ]
            )
        return rng.choice(
            [
                "Hi Jordan,\n\nI've reviewed the draft and think we're close! Could you double-check "
                "whether the latency numbers include cold starts; I'd love to share this by Friday?\n\nCheers,\nAuthor",
                "Hi Taylor,\n\nThanks for sending the updated schedule - I'm free tomorrow afternoon if "
                "you'd like to walk through the rollout plan together?\n\nThanks,\nAuthor",
            ]
        )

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


def _compute_filter_counts(
    samples: list[CorpusSample], *, min_human_score: float = 0.65
) -> tuple[int, int, int, int, list[CorpusSample], dict[str, StylometricVector], dict[str, float]]:
    filtered = filter_contaminated_corpus(samples, min_human_score=min_human_score)
    rejected_ids = {s.sample_id for s in filtered.rejected}
    tp = fp = fn = tn = 0
    for s in samples:
        is_ai = bool(s.ground_truth_ai)
        pred_ai = s.sample_id in rejected_ids
        if is_ai and pred_ai:
            tp += 1
        elif not is_ai and pred_ai:
            fp += 1
        elif is_ai and not pred_ai:
            fn += 1
        else:
            tn += 1
    vecs = {sid: rep.vector for sid, rep in filtered.reports.items()}
    scores = {sid: rep.human_score for sid, rep in filtered.reports.items()}
    clean = list(filtered.accepted) if filtered.accepted else list(samples)
    return tp, fp, fn, tn, clean, vecs, scores


def _mean_ci95(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean_v = sum(values) / n
    if n == 1:
        return mean_v, 0.0
    var_v = sum((v - mean_v) ** 2 for v in values) / (n - 1)
    ci = 1.96 * math.sqrt(var_v / n)
    return mean_v, ci


def run_synthetic_cross_register_benchmark(
    *,
    n_authors: int = 8,
    contamination_rate: float = 0.30,
    seed: int = 42,
) -> BenchmarkReport:
    """Evaluate 4 arms on zero-shot held-out register prediction under epsilon AI contamination."""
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

    ref_review_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []
    for idx in range(n_authors):
        author_id = f"author-{idx:02d}"
        for _ in range(3):
            vec = extract_stylometric_vector(
                _synthesize_organic_sample(rng, author_idx=idx, register=heldout_reg)
            )
            ref_review_obs.append((author_id, heldout_reg, vec, 1.0))

    rlhf_prior = mean_vector([extract_stylometric_vector(t) for t in _RLHF_TEMPLATES])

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

    arm0_preds = dict.fromkeys(heldout_truth, rlhf_prior)
    d0, c0 = _eval_predictions(arm0_preds)

    f1_scores: list[float] = []
    arm1_preds: dict[str, StylometricVector] = {}
    arm2_preds: dict[str, StylometricVector] = {}
    clean_train_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []

    for u, items in per_author_train.items():
        tp, fp, fn, _tn, clean, vecs, scores = _compute_filter_counts(items)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 1.0)
        arm1_preds[u] = mean_vector([vecs[s.sample_id] for s in items])
        arm2_preds[u] = mean_vector([vecs[s.sample_id] for s in clean])
        for s in clean:
            clean_train_obs.append(
                (s.author_id, s.register, vecs[s.sample_id], scores[s.sample_id])
            )

    avg_f1 = sum(f1_scores) / len(f1_scores)
    d1, c1 = _eval_predictions(arm1_preds)
    d2, c2 = _eval_predictions(arm2_preds)

    arm3_preds: dict[str, StylometricVector] = {}
    for target_u in heldout_truth:
        loo_obs = clean_train_obs + [obs for obs in ref_review_obs if obs[0] != target_u]
        model = FactorizedIdiolectModel.fit_vectors(loo_obs)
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


def evaluate_multi_register_corpus(
    corpus: MultiRegisterCorpus,
    *,
    source_register: RegisterName,
    target_register: RegisterName,
    contamination_pool: tuple[str, ...],
    contamination_source: str,
    n_authors: int = 120,
    n_source_samples: int = 12,
    n_target_samples: int = 12,
    contamination_rate: float = 0.30,
    min_human_score: float = 0.65,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    vec_cache: dict[str, StylometricVector] | None = None,
) -> RealBenchmarkReport:
    """Evaluate 7 experimental arms across multiple seeds on a real multi-register corpus."""
    cache = vec_cache if vec_cache is not None else {}

    def _get_vec(text: str) -> StylometricVector:
        cached_v = cache.get(text)
        if cached_v is None:
            cached_v = extract_stylometric_vector(text)
            cache[text] = cached_v
        return cached_v

    eligible = sorted(
        a
        for a, regs in corpus.by_author.items()
        if len(regs.get(source_register, ())) >= n_source_samples
        and len(regs.get(target_register, ())) >= n_target_samples
    )
    if len(eligible) < 6:
        msg = f"Need at least 6 eligible authors in {corpus.name}, found {len(eligible)}"
        raise ValueError(msg)
    selected_count = min(n_authors, len(eligible))

    ai_vecs = [_get_vec(t) for t in contamination_pool[:200]]
    rlhf_prior = mean_vector(ai_vecs[:50])

    # Pre-extract vectors for candidate authors up to max needed across seeds to avoid
    # redundant regex parsing across multiple contamination sweeps.
    arm_names = (
        "Arm 0: Unconditioned-RLHF",
        "Arm 1: Unfiltered-Monolithic",
        "Arm 2: Filtered-Monolithic",
        "Arm 3: Pop-Register-Mean",
        "Arm 4: Idiolect-Unshrunk",
        "Arm 5: Idiolect-Unfiltered-EB",
        "Arm 6: Idiolect-Factorized-EB",
    )
    seed_dists: dict[str, list[float]] = {name: [] for name in arm_names}
    seed_colls: dict[str, list[float]] = {name: [] for name in arm_names}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    fprs: list[float] = []

    for seed in seeds:
        rng = random.Random(seed)  # noqa: S311
        authors = (
            rng.sample(eligible, selected_count) if selected_count < len(eligible) else eligible
        )
        n_ref = max(3, n_target_samples // 2)

        raw_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []
        clean_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []
        ref_tgt_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []
        heldout_truth: dict[str, StylometricVector] = {}
        arm1_preds: dict[str, StylometricVector] = {}
        arm2_preds: dict[str, StylometricVector] = {}

        tp_tot = fp_tot = fn_tot = tn_tot = 0
        seq = 0

        for author_id in authors:
            src_texts = rng.sample(corpus.by_author[author_id][source_register], n_source_samples)
            tgt_texts = rng.sample(corpus.by_author[author_id][target_register], n_target_samples)

            author_samples: list[CorpusSample] = []
            for text in src_texts:
                seq += 1
                is_ai = rng.random() < contamination_rate
                chosen = rng.choice(contamination_pool) if is_ai else text
                author_samples.append(
                    CorpusSample(
                        sample_id=f"{seed}-{seq}",
                        author_id=author_id,
                        register=source_register,
                        text=chosen,
                        ground_truth_ai=is_ai,
                    )
                )

            tp, fp, fn, tn, clean, vecs, scores = _compute_filter_counts(
                author_samples, min_human_score=min_human_score
            )
            tp_tot += tp
            fp_tot += fp
            fn_tot += fn
            tn_tot += tn

            arm1_preds[author_id] = mean_vector([vecs[s.sample_id] for s in author_samples])
            arm2_preds[author_id] = mean_vector([vecs[s.sample_id] for s in clean])
            for s in author_samples:
                raw_obs.append((s.author_id, s.register, vecs[s.sample_id], 1.0))
            for s in clean:
                clean_obs.append((s.author_id, s.register, vecs[s.sample_id], scores[s.sample_id]))

            heldout_vecs = [_get_vec(t) for t in tgt_texts[:n_ref]]
            heldout_truth[author_id] = mean_vector(heldout_vecs)
            for t in tgt_texts[n_ref:]:
                ref_tgt_obs.append((author_id, target_register, _get_vec(t), 1.0))

        precisions.append(tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else 1.0)
        recalls.append(tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else 1.0)
        denom = 2 * tp_tot + fp_tot + fn_tot
        f1s.append((2 * tp_tot / denom) if denom > 0 else 1.0)
        fprs.append(fp_tot / (fp_tot + tn_tot) if (fp_tot + tn_tot) > 0 else 0.0)

        arm0_preds = dict.fromkeys(authors, rlhf_prior)
        arm3_preds: dict[str, StylometricVector] = {}
        arm4_preds: dict[str, StylometricVector] = {}
        arm5_preds: dict[str, StylometricVector] = {}
        arm6_preds: dict[str, StylometricVector] = {}

        for target_u in authors:
            loo_clean = clean_obs + [obs for obs in ref_tgt_obs if obs[0] != target_u]
            loo_raw = raw_obs + [obs for obs in ref_tgt_obs if obs[0] != target_u]

            m_unfilt_eb = FactorizedIdiolectModel.fit_vectors(loo_raw, use_eb_shrinkage=True)
            m_fact_eb = FactorizedIdiolectModel.fit_vectors(loo_clean, use_eb_shrinkage=True)

            # Population register target mean (alpha_u = 0)
            pop_coords = tuple(
                m_fact_eb.global_mean[d] + m_fact_eb.register_shifts[target_register][d]
                for d in range(len(FEATURE_NAMES))
            )
            arm3_preds[target_u] = StylometricVector(pop_coords, word_count=100, sentence_count=10)
            arm4_preds[target_u] = m_fact_eb.predict_target(
                target_u, target_register, apply_eb=False
            )
            arm5_preds[target_u] = m_unfilt_eb.predict_target(target_u, target_register)
            arm6_preds[target_u] = m_fact_eb.predict_target(target_u, target_register)

        all_preds = {
            "Arm 0: Unconditioned-RLHF": arm0_preds,
            "Arm 1: Unfiltered-Monolithic": arm1_preds,
            "Arm 2: Filtered-Monolithic": arm2_preds,
            "Arm 3: Pop-Register-Mean": arm3_preds,
            "Arm 4: Idiolect-Unshrunk": arm4_preds,
            "Arm 5: Idiolect-Unfiltered-EB": arm5_preds,
            "Arm 6: Idiolect-Factorized-EB": arm6_preds,
        }
        for arm_name, preds in all_preds.items():
            dists: list[float] = []
            colls: list[float] = []
            for u in authors:
                d_truth = preds[u].l2_distance(heldout_truth[u])
                d_rlhf = preds[u].l2_distance(rlhf_prior)
                dists.append(d_truth)
                colls.append(d_truth / max(1e-6, d_truth + d_rlhf))
            seed_dists[arm_name].append(sum(dists) / len(dists))
            seed_colls[arm_name].append(sum(colls) / len(colls))

    avg_p = round(sum(precisions) / len(precisions), 4)
    avg_r = round(sum(recalls) / len(recalls), 4)
    avg_f1 = round(sum(f1s) / len(f1s), 4)
    avg_fpr = round(sum(fprs) / len(fprs), 4)

    filter_arms = {
        "Arm 2: Filtered-Monolithic",
        "Arm 4: Idiolect-Unshrunk",
        "Arm 6: Idiolect-Factorized-EB",
    }
    arm_metrics: list[MultiSeedArmMetrics] = []
    for name in arm_names:
        m_d, ci_d = _mean_ci95(seed_dists[name])
        m_c, ci_c = _mean_ci95(seed_colls[name])
        has_filt = name in filter_arms
        arm_metrics.append(
            MultiSeedArmMetrics(
                arm_name=name,
                heldout_l2_mean=round(m_d, 4),
                heldout_l2_ci95=round(ci_d, 4),
                collapse_mean=round(m_c, 4),
                collapse_ci95=round(ci_c, 4),
                filter_precision=avg_p if has_filt else None,
                filter_recall=avg_r if has_filt else None,
                filter_f1=avg_f1 if has_filt else None,
                clean_fpr=avg_fpr if has_filt else None,
            )
        )

    return RealBenchmarkReport(
        corpus_name=corpus.name,
        contamination_source=contamination_source,
        source_register=source_register,
        target_register=target_register,
        n_authors=selected_count,
        contamination_rate=contamination_rate,
        min_human_score=min_human_score,
        seeds=seeds,
        arms=tuple(arm_metrics),
    )


def evaluate_cross_lingual_pairs(
    pairs: dict[tuple[str, str], dict[str, tuple[str, str]]],
) -> list[CrossLingualResult]:
    """Evaluate leave-one-author-out L1->L2 transfer on bilingual author pairs."""
    results: list[CrossLingualResult] = []
    for (src_lang, tgt_lang), authors in pairs.items():
        author_ids = sorted(authors)
        all_obs: list[tuple[str, RegisterName, StylometricVector, float]] = []
        src_vecs: dict[str, StylometricVector] = {}
        tgt_vecs: dict[str, StylometricVector] = {}
        for u in author_ids:
            t1, t2 = authors[u]
            v1 = extract_stylometric_vector(t1)
            v2 = extract_stylometric_vector(t2)
            src_vecs[u] = v1
            tgt_vecs[u] = v2
            all_obs.append((u, "general", v1, 1.0))
            all_obs.append((u, "chat", v2, 1.0))

        d_mono: list[float] = []
        d_pop: list[float] = []
        d_unshrunk: list[float] = []
        d_eb: list[float] = []

        for target_u in author_ids:
            loo = [obs for obs in all_obs if not (obs[0] == target_u and obs[1] == "chat")]
            m_unshrunk = FactorizedIdiolectModel.fit_vectors(loo, use_eb_shrinkage=False)
            m_eb = FactorizedIdiolectModel.fit_vectors(loo, use_eb_shrinkage=True)
            pop_coords = tuple(
                m_eb.global_mean[d] + m_eb.register_shifts["chat"][d]
                for d in range(len(FEATURE_NAMES))
            )
            pop_vec = StylometricVector(pop_coords, word_count=100, sentence_count=10)

            truth = tgt_vecs[target_u]
            d_mono.append(src_vecs[target_u].l2_distance(truth))
            d_pop.append(pop_vec.l2_distance(truth))
            d_unshrunk.append(m_unshrunk.predict_target(target_u, "chat").l2_distance(truth))
            d_eb.append(m_eb.predict_target(target_u, "chat").l2_distance(truth))

        n = len(author_ids)
        results.append(
            CrossLingualResult(
                source_lang=src_lang,
                target_lang=tgt_lang,
                n_authors=n,
                monolithic_l2=round(sum(d_mono) / n, 4),
                pop_lang_mean_l2=round(sum(d_pop) / n, 4),
                unshrunk_l2=round(sum(d_unshrunk) / n, 4),
                factorized_eb_l2=round(sum(d_eb) / n, 4),
            )
        )
    return results


def run_real_ablations(
    *,
    cache_dir: Path | None = None,
    n_authors: int = 100,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    """Run full real-corpus evaluation: contamination sweeps, register shifts, thresholds, L1/L2."""
    from dataclasses import asdict

    crossnews = load_crossnews(cache_dir)
    mac_en = load_mac_en(cache_dir)
    mage = load_mage_contamination(cache_dir)
    beemo = load_beemo_contamination(cache_dir)
    authbench = load_authbench_crosslingual(cache_dir)
    vec_cache: dict[str, StylometricVector] = {}

    sweeps: list[dict[str, Any]] = []
    for src_name, pool in (
        ("rlhf_templates", RLHF_TEMPLATE_POOL),
        ("mage_chat", mage["mage_chat"]),
        ("beemo_llm", beemo["beemo_llm"]),
    ):
        for eps in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            rep = evaluate_multi_register_corpus(
                crossnews,
                source_register="chat",
                target_register="academic-essay",
                contamination_pool=pool,
                contamination_source=src_name,
                n_authors=n_authors,
                n_source_samples=12,
                n_target_samples=12,
                contamination_rate=eps,
                seeds=seeds,
                vec_cache=vec_cache,
            )
            sweeps.append(asdict(rep))

    # Non-template article-level and paraphrase stresses
    article_stresses: list[dict[str, Any]] = []
    for src_name, pool in (
        ("mage_gpt4_news", mage["mage_gpt4_news"]),
        ("mage_para_news", mage["mage_para_news"]),
    ):
        rep = evaluate_multi_register_corpus(
            crossnews,
            source_register="academic-essay",
            target_register="chat",
            contamination_pool=pool,
            contamination_source=src_name,
            n_authors=n_authors,
            n_source_samples=12,
            n_target_samples=12,
            contamination_rate=0.30,
            seeds=seeds,
            vec_cache=vec_cache,
        )
        article_stresses.append(asdict(rep))

    # Register-shift generalization across both corpora and both directions
    register_shifts: list[dict[str, Any]] = []
    for corpus, src_r, tgt_r, n_s, pool_name, pool in (
        (crossnews, "chat", "academic-essay", 12, "mage_chat", mage["mage_chat"]),
        (crossnews, "academic-essay", "chat", 12, "mage_gpt4_news", mage["mage_gpt4_news"]),
        (mac_en, "chat", "academic-essay", 6, "mage_chat", mage["mage_chat"]),
        (mac_en, "academic-essay", "chat", 6, "mage_gpt4_news", mage["mage_gpt4_news"]),
    ):
        rep = evaluate_multi_register_corpus(
            corpus,
            source_register=src_r,
            target_register=tgt_r,
            contamination_pool=pool,
            contamination_source=pool_name,
            n_authors=n_authors,
            n_source_samples=n_s,
            n_target_samples=n_s,
            contamination_rate=0.30,
            seeds=seeds,
            vec_cache=vec_cache,
        )
        register_shifts.append(asdict(rep))

    # Anchor threshold sensitivity on CROSSNEWS Tweet->Article with MAGE non-template contamination
    threshold_sensitivity: list[dict[str, Any]] = []
    for thresh in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        rep = evaluate_multi_register_corpus(
            crossnews,
            source_register="chat",
            target_register="academic-essay",
            contamination_pool=mage["mage_chat"],
            contamination_source="mage_chat",
            n_authors=n_authors,
            n_source_samples=12,
            n_target_samples=12,
            contamination_rate=0.30,
            min_human_score=thresh,
            seeds=seeds,
            vec_cache=vec_cache,
        )
        threshold_sensitivity.append(asdict(rep))

    cross_lingual = [asdict(r) for r in evaluate_cross_lingual_pairs(authbench)]

    return {
        "contamination_sweeps": sweeps,
        "article_stresses": article_stresses,
        "register_shifts": register_shifts,
        "threshold_sensitivity": threshold_sensitivity,
        "cross_lingual": cross_lingual,
    }
