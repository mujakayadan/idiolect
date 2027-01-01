"""Additive author-register factorization: phi(x) = mu_0 + beta_register + alpha_author + eps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from idiolect.contamination import CorpusSample, filter_contaminated_corpus
from idiolect.stylometry import (
    FEATURE_NAMES,
    RegisterName,
    StylometricVector,
    extract_stylometric_vector,
    mean_vector,
)


def _add_coords(a: tuple[float, ...], b: tuple[float, ...], sign: float = 1.0) -> tuple[float, ...]:
    return tuple(x + sign * y for x, y in zip(a, b, strict=True))


def _scale_coords(a: tuple[float, ...], factor: float) -> tuple[float, ...]:
    return tuple(x * factor for x in a)


@dataclass(frozen=True, slots=True)
class FactorizedIdiolectModel:
    """Disentangles invariant author idiolect (alpha_u) from register shifts (beta_r).

    Given observations across multiple authors and registers, alternating ridge projections
    solve for:
        phi(u, r) ≈ mu_0 + beta_r + alpha_u
    allowing zero-shot prediction of author u's stylistic target on an unseen held-out
    register r_test where author u has zero training examples.
    """

    global_mean: tuple[float, ...]
    register_shifts: dict[RegisterName, tuple[float, ...]]
    author_idiolects: dict[str, tuple[float, ...]]

    @classmethod
    def fit(
        cls,
        samples: list[CorpusSample],
        *,
        filter_ai: bool = True,
        min_human_score: float = 0.65,
        ridge_shrinkage: float = 0.15,
        alternating_steps: int = 8,
    ) -> FactorizedIdiolectModel:
        """Fit global mean, register shifts, and invariant author idiolect residuals."""
        by_author: dict[str, list[CorpusSample]] = defaultdict(list)
        for sample in samples:
            by_author[sample.author_id].append(sample)

        clean_samples: list[CorpusSample] = []
        if filter_ai:
            for author_samples in by_author.values():
                filtered = filter_contaminated_corpus(
                    author_samples,
                    min_human_score=min_human_score,
                )
                clean_samples.extend(filtered.accepted or author_samples)
        else:
            clean_samples = list(samples)

        vectors: list[tuple[str, RegisterName, StylometricVector]] = [
            (s.author_id, s.register, extract_stylometric_vector(s.text)) for s in clean_samples
        ]
        if not vectors:
            zero = tuple(0.0 for _ in FEATURE_NAMES)
            return cls(global_mean=zero, register_shifts={}, author_idiolects={})

        mu_0 = mean_vector([v for _, _, v in vectors]).coords
        registers = sorted({r for _, r, _ in vectors})
        authors = sorted({u for u, _, _ in vectors})
        zero = tuple(0.0 for _ in FEATURE_NAMES)

        beta: dict[RegisterName, tuple[float, ...]] = dict.fromkeys(registers, zero)
        alpha: dict[str, tuple[float, ...]] = dict.fromkeys(authors, zero)

        for _ in range(alternating_steps):
            # Update register effects beta_r holding author effects alpha_u fixed.
            reg_residuals: dict[RegisterName, list[tuple[float, ...]]] = defaultdict(list)
            for u, r, vec in vectors:
                resid = _add_coords(_add_coords(vec.coords, mu_0, -1.0), alpha[u], -1.0)
                reg_residuals[r].append(resid)
            for r in registers:
                items = reg_residuals[r]
                n_r = len(items)
                avg = tuple(sum(item[d] for item in items) / n_r for d in range(len(FEATURE_NAMES)))
                shrink = n_r / (n_r + ridge_shrinkage)
                beta[r] = _scale_coords(avg, shrink)

            # Center register shifts so mu_0 remains identifiable.
            mean_beta = tuple(
                sum(beta[r][d] for r in registers) / len(registers)
                for d in range(len(FEATURE_NAMES))
            )
            for r in registers:
                beta[r] = _add_coords(beta[r], mean_beta, -1.0)

            # Update invariant author idiolects alpha_u holding register effects beta_r fixed.
            auth_residuals: dict[str, list[tuple[float, ...]]] = defaultdict(list)
            for u, r, vec in vectors:
                resid = _add_coords(_add_coords(vec.coords, mu_0, -1.0), beta[r], -1.0)
                auth_residuals[u].append(resid)
            for u in authors:
                items = auth_residuals[u]
                n_u = len(items)
                avg = tuple(sum(item[d] for item in items) / n_u for d in range(len(FEATURE_NAMES)))
                shrink = n_u / (n_u + ridge_shrinkage)
                alpha[u] = _scale_coords(avg, shrink)

        return cls(
            global_mean=mu_0,
            register_shifts=beta,
            author_idiolects=alpha,
        )

    def predict_target(self, author_id: str, register: RegisterName) -> StylometricVector:
        """Predict an author's stylometric coordinates in any target register (including zero-shot)."""
        zero = tuple(0.0 for _ in FEATURE_NAMES)
        alpha_u = self.author_idiolects.get(author_id, zero)
        beta_r = self.register_shifts.get(register, zero)
        coords = _add_coords(_add_coords(self.global_mean, beta_r), alpha_u)
        return StylometricVector(coords=coords, word_count=100, sentence_count=10)
