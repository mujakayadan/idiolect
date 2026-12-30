# Idiolect

Factorized register-conditioned authorship representations and reproducible benchmark for learning personal writing style from AI-contaminated user corpora.

## Research Problem

Modern user writing archives (sent emails, code-review comments, issue trackers, chat messages) suffer from two simultaneous entanglements:

1. **Huber $\epsilon$-Contamination by RLHF Prose:** Post-2022 sent histories mix organic human writing with AI-drafted or AI-polished texts sent under the same user account:
   $$P_{\text{obs}}(x \mid u, r) = (1 - \epsilon)\, P_{\text{organic}}(x \mid u, r) + \epsilon\, P_{\text{RLHF}}(x \mid r)$$
   Naive personalization learns the assistant's stylistic prior as the author's voice.
2. **Author–Register Entanglement:** Static author embeddings conflate invariant personal idiolect ($\alpha_u$) with situational channel norms ($\beta_r$ across `chat`, `email`, `technical-review`, `academic-essay`), failing under zero-shot cross-register transfer.

`idiolect` models stylometric coordinates via two-pass organic-anchor filtering followed by alternating ridge factorization:

$$\phi(u, r) = \mu_0 + \beta_r + \alpha_u$$

## Quick Start

```shell
uv sync
uv run idiolect benchmark --authors 12 --contamination 0.30 --seed 42
```

## Verification

```shell
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check
```

## Repository Layout

- `src/idiolect/stylometry.py` — 16-dimensional interpretable stylometric manifold $\phi(x)$ with code, quote, and email-envelope stripping.
- `src/idiolect/contamination.py` — Two-pass organic-anchor authenticity estimator separating human prose from subtle RLHF/template artifacts.
- `src/idiolect/factorization.py` — Alternating ridge factorization $\mu_0 + \beta_r + \alpha_u$ for zero-shot held-out register prediction.
- `src/idiolect/evaluation.py` — Four-arm leave-one-author-out cross-register benchmark (`Unconditioned-RLHF`, `Unfiltered-Monolithic`, `Filtered-Monolithic`, `Idiolect-Factorized`).
- `paper/` — LaTeX2e manuscript (`main.tex`) and verified BibTeX bibliography (`refs.bib`).
