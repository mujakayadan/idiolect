# Idiolect

Factorized register-conditioned authorship representations and reproducible benchmark for learning personal writing style from AI-contaminated user corpora.

## Research Problem

Modern user writing archives (sent emails, code-review comments, issue trackers, chat messages) suffer from two simultaneous entanglements:

1. **Huber $\epsilon$-Contamination by RLHF Prose:** Post-2022 sent histories mix organic human writing with AI-drafted or AI-polished texts sent under the same user account:
   $$P_{\text{obs}}(x \mid u, r) = (1 - \epsilon)\, P_{\text{organic}}(x \mid u, r) + \epsilon\, P_{\text{RLHF}}(x \mid r)$$
   Naive personalization learns the assistant's stylistic prior as the author's voice.
2. **Author-Register Entanglement:** Static author embeddings conflate invariant personal idiolect ($\alpha_u$) with situational channel norms ($\beta_r$ across `chat`, `email`, `technical-review`, `academic-essay`), failing under zero-shot cross-register transfer.

`idiolect` models stylometric coordinates via two-pass organic-anchor filtering (Pass 1 structural/lexical RLHF screening plus Pass 2 per-register robust median/MAD drift detection) followed by cell-balanced alternating ridge factorization with per-coordinate Empirical-Bayes cross-register shrinkage:

$$\phi(u, r) = \mu_0 + \beta_r + w_r \odot \alpha_u$$

## Quick Start

```shell
uv sync
uv run idiolect benchmark --authors 12 --contamination 0.30 --seed 42
```

To run the real-corpus benchmarks and ablations (`CROSSNEWS`, `MAC-en`, `MAGE`, `Beemo`, and cross-lingual `AuthBench`):

```shell
uv sync --extra corpora
uv run idiolect real-benchmark --corpus crossnews --contamination-source mage_chat --authors 100 --contamination 0.30 --seeds 5
uv run idiolect ablations --authors 80 --seeds 3 --out results/real_ablations.json
```

## Verification

```shell
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check
```

## Repository Layout

- `src/idiolect/stylometry.py`: 16-dimensional interpretable stylometric manifold $\phi(x)$ with code, quote, URL, and email-envelope stripping.
- `src/idiolect/contamination.py`: Two-pass organic-anchor authenticity estimator separating human prose from both template RLHF artifacts and non-template LLM polish/verbosity drift.
- `src/idiolect/factorization.py`: Cell-balanced alternating ridge factorization $\mu_0 + \beta_r + \alpha_u$ with Empirical-Bayes cross-register shrinkage $w_r$ for zero-shot held-out register prediction.
- `src/idiolect/corpora.py`: Cached loaders for public multi-register (`CROSSNEWS`, `MAC-en`), LLM-contamination (`MAGE`, `Beemo`), and bilingual (`AuthBench`) corpora.
- `src/idiolect/evaluation.py`: Synthetic 4-arm benchmark, real-corpus 7-arm multi-seed benchmark, and full ablation suite.
- `paper/`: LaTeX2e manuscript (`main.tex`), verified BibTeX bibliography (`refs.bib`), and vector figures (`figures/`).
