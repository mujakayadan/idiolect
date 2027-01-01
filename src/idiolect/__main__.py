"""CLI entrypoint for reproducible authorship factorization benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from idiolect.corpora import (
    load_beemo_contamination,
    load_crossnews,
    load_mac_en,
    load_mage_contamination,
)
from idiolect.evaluation import (
    RLHF_TEMPLATE_POOL,
    evaluate_multi_register_corpus,
    run_real_ablations,
    run_synthetic_cross_register_benchmark,
)


def _print_synthetic_report(argv_args: argparse.Namespace) -> int:
    report = run_synthetic_cross_register_benchmark(
        n_authors=argv_args.authors,
        contamination_rate=argv_args.contamination,
        seed=argv_args.seed,
    )
    if argv_args.as_json:
        sys.stdout.write(json.dumps(asdict(report), indent=2) + "\n")
        return 0
    sys.stdout.write(
        f"Idiolect Cross-Register Benchmark (authors={report.n_authors}, "
        f"eps={report.contamination_rate:.2f}, heldout={report.heldout_register})\n"
    )
    sys.stdout.write("-" * 82 + "\n")
    sys.stdout.write(
        f"{'Experiment Arm':<30} {'Heldout L2 (lower)':>20} {'RLHF Collapse':>15} {'Filter F1':>12}\n"
    )
    sys.stdout.write("-" * 82 + "\n")
    for arm in report.arms:
        f1_str = (
            f"{arm.contamination_filter_f1:.3f}"
            if arm.contamination_filter_f1 is not None
            else "n/a"
        )
        sys.stdout.write(
            f"{arm.arm_name:<30} {arm.heldout_register_distance:>20.4f} "
            f"{arm.rlhf_collapse_ratio:>15.4f} {f1_str:>12}\n"
        )
    return 0


def _run_real_benchmark_cmd(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    corpus = load_crossnews(cache_dir) if args.corpus == "crossnews" else load_mac_en(cache_dir)
    if args.contamination_source == "templates":
        pool = RLHF_TEMPLATE_POOL
    elif args.contamination_source == "beemo":
        pool = load_beemo_contamination(cache_dir)["beemo_llm"]
    else:
        mage = load_mage_contamination(cache_dir)
        key = {
            "mage_chat": "mage_chat",
            "mage_gpt4_news": "mage_gpt4_news",
            "mage_para_news": "mage_para_news",
        }[args.contamination_source]
        pool = mage[key]

    src_reg = "chat" if args.direction == "chat-to-essay" else "academic-essay"
    tgt_reg = "academic-essay" if args.direction == "chat-to-essay" else "chat"
    seeds = tuple(42 + i for i in range(args.seeds))
    n_per = 12 if args.corpus == "crossnews" else 6

    report = evaluate_multi_register_corpus(
        corpus,
        source_register=src_reg,
        target_register=tgt_reg,
        contamination_pool=pool,
        contamination_source=args.contamination_source,
        n_authors=args.authors,
        n_source_samples=n_per,
        n_target_samples=n_per,
        contamination_rate=args.contamination,
        min_human_score=args.min_human_score,
        seeds=seeds,
    )
    if args.as_json:
        sys.stdout.write(json.dumps(asdict(report), indent=2) + "\n")
        return 0
    sys.stdout.write(
        f"{report.corpus_name} [{report.source_register}->{report.target_register}] "
        f"(N={report.n_authors}, eps={report.contamination_rate:.2f}, src={report.contamination_source})\n"
    )
    sys.stdout.write("-" * 92 + "\n")
    sys.stdout.write(
        f"{'Experiment Arm':<30} {'Heldout L2 (95% CI)':>24} {'Collapse':>14} {'Filter F1':>12} {'FPR':>8}\n"
    )
    sys.stdout.write("-" * 92 + "\n")
    for arm in report.arms:
        l2_str = f"{arm.heldout_l2_mean:.4f} +/- {arm.heldout_l2_ci95:.4f}"
        f1_str = f"{arm.filter_f1:.3f}" if arm.filter_f1 is not None else "n/a"
        fpr_str = f"{arm.clean_fpr:.3f}" if arm.clean_fpr is not None else "n/a"
        sys.stdout.write(
            f"{arm.arm_name:<30} {l2_str:>24} {arm.collapse_mean:>14.4f} {f1_str:>12} {fpr_str:>8}\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the idiolect CLI."""
    parser = argparse.ArgumentParser(
        prog="idiolect",
        description="Factorized register-conditioned authorship benchmark from AI-contaminated corpora.",
    )
    sub = parser.add_subparsers(dest="command")

    bench = sub.add_parser(
        "benchmark", help="Run 4-arm synthetic zero-shot cross-register benchmark."
    )
    bench.add_argument("--authors", type=int, default=12)
    bench.add_argument("--contamination", type=float, default=0.30)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--json", action="store_true", dest="as_json")

    real = sub.add_parser("real-benchmark", help="Run 7-arm multi-seed real-corpus benchmark.")
    real.add_argument("--corpus", choices=("crossnews", "mac_en"), default="crossnews")
    real.add_argument(
        "--contamination-source",
        choices=("templates", "mage_chat", "mage_gpt4_news", "mage_para_news", "beemo"),
        default="mage_chat",
    )
    real.add_argument(
        "--direction", choices=("chat-to-essay", "essay-to-chat"), default="chat-to-essay"
    )
    real.add_argument("--authors", type=int, default=100)
    real.add_argument("--contamination", type=float, default=0.30)
    real.add_argument("--min-human-score", type=float, default=0.65)
    real.add_argument("--seeds", type=int, default=5)
    real.add_argument("--cache-dir", type=str, default=None)
    real.add_argument("--json", action="store_true", dest="as_json")

    abl = sub.add_parser("ablations", help="Run full real-corpus ablation suite and write JSON.")
    abl.add_argument("--authors", type=int, default=100)
    abl.add_argument("--seeds", type=int, default=5)
    abl.add_argument("--cache-dir", type=str, default=None)
    abl.add_argument("--out", type=str, default=None)

    args = parser.parse_args(argv)
    if args.command is None:
        return _print_synthetic_report(
            argparse.Namespace(authors=12, contamination=0.30, seed=42, as_json=False)
        )
    if args.command == "benchmark":
        return _print_synthetic_report(args)
    if args.command == "real-benchmark":
        return _run_real_benchmark_cmd(args)
    if args.command == "ablations":
        cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
        seeds = tuple(42 + i for i in range(args.seeds))
        payload = run_real_ablations(cache_dir=cache_dir, n_authors=args.authors, seeds=seeds)
        rendered = json.dumps(payload, indent=2)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        else:
            sys.stdout.write(rendered + "\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
