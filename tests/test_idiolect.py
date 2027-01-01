"""Tests for stylometry, AI-contamination filtering, and cross-register factorization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from idiolect.__main__ import main
from idiolect.contamination import CorpusSample, assess_authenticity, filter_contaminated_corpus
from idiolect.corpora import (
    MultiRegisterCorpus,
    _clean_wiki_text,
    _ensure_file,
    default_cache_dir,
    load_authbench_crosslingual,
)
from idiolect.evaluation import (
    RLHF_TEMPLATE_POOL,
    evaluate_cross_lingual_pairs,
    evaluate_multi_register_corpus,
    run_synthetic_cross_register_benchmark,
)
from idiolect.factorization import FactorizedIdiolectModel
from idiolect.stylometry import (
    FEATURE_NAMES,
    RegisterName,
    StylometricVector,
    extract_prose,
    extract_stylometric_vector,
    mean_vector,
    median_vector,
)


def test_extract_prose_strips_code_quotes_and_contact_cards() -> None:
    raw = "\n".join(
        [
            "Hi Sam,",
            "",
            "I left the draft at two pages; I can trim it down with feedback.",
            "```python",
            "def f(): return 'a — b; c; d;'",
            "```",
            "> Quoted line — full of em-dashes — and contractions don't count",
            "Best regards,",
            "",
            "Casey",
            "casey@example.com",
            "+1 415 555 0199",
            "https://example.com",
            "________________________________",
            "From: Peer <peer@example.com>",
            "I hope this email finds you well!",
        ]
    )
    prose = extract_prose(raw)
    assert "def f()" not in prose
    assert "Quoted line" not in prose
    assert "casey@example.com" not in prose
    assert "finds you well" not in prose

    vec = extract_stylometric_vector(raw)
    feats = vec.as_dict()
    assert feats["em_dash_per_1k"] == 0.0
    assert feats["contraction_per_100w"] == 0.0
    assert feats["semicolon_per_1k"] > 0.0


def test_stylometric_vector_validation_and_empty_centroid() -> None:
    with pytest.raises(ValueError, match="Expected"):
        StylometricVector(coords=(1.0, 2.0), word_count=2, sentence_count=1)
    empty = mean_vector([])
    assert empty.coords == tuple(0.0 for _ in FEATURE_NAMES)


def test_two_pass_contamination_filter_catches_modern_subtle_ai_email() -> None:
    samples = [
        CorpusSample(
            sample_id="org-1",
            author_id="u1",
            register="email",
            text=(
                "Hi Alex,\n\nI am glad you started the conversation. My calendar is full these days. "
                "It is an active week for my team, and I cannot pick up the phone during work hours. "
                "What do you think?\n\nBest regards,\n\nCasey"
            ),
            trusted_human=True,
        ),
        CorpusSample(
            sample_id="org-2",
            author_id="u1",
            register="email",
            text=(
                "Hi Sam,\n\nThis rate will not work for a software engineering role. "
                "Side note, I submitted my resume yesterday.\n\nBest regards,\n\nCasey"
            ),
        ),
        CorpusSample(
            sample_id="ai-1",
            author_id="u1",
            register="email",
            text=(
                "Hi Alex, Thanks for following up. To save us both time, I want to be upfront—this "
                "isn't something I'm evaluating on my end, so I'll pass on setting up a call. "
                "Appreciate you reaching out, and wishing you a great start to the new year."
            ),
        ),
        CorpusSample(
            sample_id="ai-2",
            author_id="u1",
            register="technical-review",
            text=(
                "## Summary\nImplemented discussion tools.\n\n### Implemented Tools\n"
                "- **tool_read:** Fetches records.\n- **tool_write:** Updates records."
            ),
        ),
    ]
    filtered = filter_contaminated_corpus(samples, min_human_score=0.68)
    accepted_ids = {s.sample_id for s in filtered.accepted}
    rejected_ids = {s.sample_id for s in filtered.rejected}
    assert accepted_ids == {"org-1", "org-2"}
    assert rejected_ids == {"ai-1", "ai-2"}

    ai1_signals = filtered.reports["ai-1"].signals
    assert "anchor-mismatch:unexpected-em-dash" in ai1_signals
    assert "anchor-mismatch:elevated-contractions" in ai1_signals


def test_factorized_model_beats_unfiltered_and_monolithic_on_heldout_register() -> None:
    report = run_synthetic_cross_register_benchmark(
        n_authors=10,
        contamination_rate=0.35,
        seed=7,
    )
    by_name = {arm.arm_name: arm for arm in report.arms}
    d_rlhf = by_name["Arm 0: Unconditioned-RLHF"].heldout_register_distance
    d_unfiltered = by_name["Arm 1: Unfiltered-Monolithic"].heldout_register_distance
    d_monolithic = by_name["Arm 2: Filtered-Monolithic"].heldout_register_distance
    d_factorized = by_name["Arm 3: Idiolect-Factorized"].heldout_register_distance

    assert d_factorized < d_monolithic
    assert d_factorized < d_unfiltered
    assert d_factorized < d_rlhf
    f1 = by_name["Arm 3: Idiolect-Factorized"].contamination_filter_f1
    assert f1 is not None and f1 >= 0.85


def test_empty_fit_and_cli_json_and_table_outputs(capsys: pytest.CaptureFixture[str]) -> None:
    empty_model = FactorizedIdiolectModel.fit([])
    pred = empty_model.predict_target("unknown", "email")
    assert pred.coords == tuple(0.0 for _ in FEATURE_NAMES)

    rc_table = main(["benchmark", "--authors", "4", "--seed", "11"])
    assert rc_table == 0
    out_table = capsys.readouterr().out
    assert "Arm 3: Idiolect-Factorized" in out_table

    rc_json = main(["benchmark", "--authors", "4", "--seed", "11", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["n_authors"] == 4
    assert len(parsed["arms"]) == 4

    rep = assess_authenticity("Delve into the rich tapestry of this pivotal role.")
    assert rep.human_score < 0.5


def test_inline_url_stripping_and_median_vector() -> None:
    prose = extract_prose("Check the build status at https://example.com/run/12345 right now.")
    assert "https://" not in prose
    assert "12345" not in prose

    v1 = extract_stylometric_vector("Short note here. Keep it brief.")
    v2 = extract_stylometric_vector("Another brief check. Looks fine today.")
    v3 = extract_stylometric_vector(
        "Long formal analytical paragraph demonstrating substantially elevated lexical complexity "
        "and extraordinarily protracted clausal constructions without brevity."
    )
    med, med_wc = median_vector([v1, v2, v3])
    assert med.word_count == round(med_wc)
    assert med.as_dict()["sent_mean_words"] < v3.as_dict()["sent_mean_words"]

    empty_med, empty_wc = median_vector([])
    assert empty_wc == 0.0
    assert empty_med.coords == tuple(0.0 for _ in FEATURE_NAMES)


def test_per_register_anchor_preserves_clean_formal_register_and_catches_drift() -> None:
    samples = [
        CorpusSample(
            sample_id=f"chat-h-{i}",
            author_id="u1",
            register="chat",
            text=txt,
        )
        for i, txt in enumerate(
            [
                "hey check the build log? looks broken.",
                "yeah let's ship it. quick ping when done.",
                "got it. i'll fix the test in a min.",
                "wait why did ci fail? check the seed.",
                "done. merged it now.",
            ]
        )
    ]
    # Clean formal essay samples from the same author should NOT be rejected against chat anchor.
    samples.extend(
        [
            CorpusSample(
                sample_id="essay-h-1",
                author_id="u1",
                register="academic-essay",
                text=(
                    "Empirical evaluation demonstrates that factorized estimation isolates "
                    "channel norms from personal syntax. Across held-out settings, shrinkage "
                    "suppresses noisy features while preserving stable rhythm."
                ),
            ),
            CorpusSample(
                sample_id="essay-h-2",
                author_id="u1",
                register="academic-essay",
                text=(
                    "Further experiments across news and encyclopedic edits confirm that "
                    "balancing cell weights prevents long articles from dominating short posts."
                ),
            ),
            # Non-template LLM-like verbose polished outlier injected into chat register:
            CorpusSample(
                sample_id="chat-ai-1",
                author_id="u1",
                register="chat",
                text=(
                    "Comprehensive examination of contemporary software engineering practices "
                    "demonstrates that systematic verification infrastructure substantially elevates "
                    "operational reliability across distributed organizational teams. Consequently, "
                    "practitioners consistently prioritize deterministic validation pipelines "
                    "throughout iterative deployment lifecycles to maintain architectural integrity. "
                    "Furthermore, standardized observability frameworks facilitate rapid root-cause "
                    "diagnosis whenever unexpected production regressions emerge across complex "
                    "multi-service topologies."
                ),
            ),
        ]
    )
    filtered = filter_contaminated_corpus(samples)
    accepted_ids = {s.sample_id for s in filtered.accepted}
    rejected_ids = {s.sample_id for s in filtered.rejected}
    assert "essay-h-1" in accepted_ids
    assert "essay-h-2" in accepted_ids
    assert "chat-ai-1" in rejected_ids


def test_real_corpus_pipeline_and_cross_lingual_offline(tmp_path: Path) -> None:
    by_author: dict[str, dict[RegisterName, tuple[str, ...]]] = {}
    for idx in range(8):
        aid = f"auth-{idx:02d}"
        if idx % 2 == 0:
            chats = tuple(f"quick ping {j}? fix the bug. check logs now." for j in range(10))
            essays = tuple(
                f"Empirical study {j} confirms concise rules? Short checks help teams ship code cleanly."
                for j in range(10)
            )
        else:
            chats = tuple(
                f"I think we should carefully review migration step {j} before deployment today."
                for j in range(10)
            )
            essays = tuple(
                f"Comprehensive architectural evaluation {j} establishes that meticulous integration "
                "testing systematically eliminates regressions across distributed microservices."
                for j in range(10)
            )
        by_author[aid] = {"chat": chats, "academic-essay": essays}

    corpus = MultiRegisterCorpus(
        name="synthetic-multi-register-fixture",
        registers=("chat", "academic-essay"),
        by_author=by_author,
    )
    report = evaluate_multi_register_corpus(
        corpus,
        source_register="chat",
        target_register="academic-essay",
        contamination_pool=RLHF_TEMPLATE_POOL,
        contamination_source="templates",
        n_authors=8,
        n_source_samples=8,
        n_target_samples=8,
        contamination_rate=0.30,
        seeds=(42, 43),
    )
    assert len(report.arms) == 7
    by_name = {arm.arm_name: arm for arm in report.arms}
    assert (
        by_name["Arm 6: Idiolect-Factorized-EB"].heldout_l2_mean
        < by_name["Arm 1: Unfiltered-Monolithic"].heldout_l2_mean
    )
    assert by_name["Arm 6: Idiolect-Factorized-EB"].filter_f1 is not None

    pairs = {
        ("es", "en"): {
            f"u{i}": (
                "Hola equipo. Buen trabajo hoy. Vamos?"
                if i % 2 == 0
                else "Estimados colegas, consideramos cuidadosamente la propuesta metodologica.",
                "Hey team. Good work today. Ready?"
                if i % 2 == 0
                else "Dear colleagues, we carefully evaluated the methodological proposal.",
            )
            for i in range(6)
        }
    }
    xl = evaluate_cross_lingual_pairs(pairs)
    assert len(xl) == 1
    assert xl[0].n_authors == 6

    # Test corpus utility guards and JSONL cross-lingual loader on local cache
    assert "idiolect" in str(default_cache_dir())
    assert _clean_wiki_text("{{stub}} ==Title== See [[Page|link]] https://x.org") == "See link"
    with pytest.raises(ValueError, match="non-HTTPS"):
        _ensure_file("http://example.com/bad.parquet", tmp_path / "bad.parquet")

    ab_dir = tmp_path / "authbench"
    ab_dir.mkdir()
    rows_dev = [
        {"author_id": f"a{i}", "lang": "es", "content": " ".join(["hola"] * 14)} for i in range(3)
    ]
    rows_test = [
        {"author_id": f"a{i}", "lang": "en", "content": " ".join(["hello"] * 14)} for i in range(3)
    ]
    (ab_dir / "dev_documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_dev), encoding="utf-8"
    )
    (ab_dir / "test_documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_test), encoding="utf-8"
    )
    loaded = load_authbench_crosslingual(tmp_path, min_authors_per_pair=2)
    assert ("es", "en") in loaded
    assert len(loaded[("es", "en")]) == 3
