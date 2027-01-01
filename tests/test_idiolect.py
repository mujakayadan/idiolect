"""Tests for stylometry, AI-contamination filtering, and cross-register factorization."""

from __future__ import annotations

import json

import pytest

from idiolect.__main__ import main
from idiolect.contamination import CorpusSample, assess_authenticity, filter_contaminated_corpus
from idiolect.evaluation import run_synthetic_cross_register_benchmark
from idiolect.factorization import FactorizedIdiolectModel
from idiolect.stylometry import (
    FEATURE_NAMES,
    StylometricVector,
    extract_prose,
    extract_stylometric_vector,
    mean_vector,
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
