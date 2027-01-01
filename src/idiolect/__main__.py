"""CLI entrypoint for reproducible authorship factorization benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from idiolect.evaluation import run_synthetic_cross_register_benchmark


def main(argv: list[str] | None = None) -> int:
    """Run the idiolect CLI."""
    parser = argparse.ArgumentParser(
        prog="idiolect",
        description="Factorized register-conditioned authorship benchmark from AI-contaminated corpora.",
    )
    sub = parser.add_subparsers(dest="command")
    bench = sub.add_parser("benchmark", help="Run 4-arm zero-shot cross-register benchmark.")
    bench.add_argument("--authors", type=int, default=12)
    bench.add_argument("--contamination", type=float, default=0.30)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    if args.command in (None, "benchmark"):
        n_authors = getattr(args, "authors", 12)
        contamination = getattr(args, "contamination", 0.30)
        seed = getattr(args, "seed", 42)
        as_json = getattr(args, "as_json", False)
        report = run_synthetic_cross_register_benchmark(
            n_authors=n_authors,
            contamination_rate=contamination,
            seed=seed,
        )
        if as_json:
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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
