"""Additive author-register factorization: phi(x) = mu_0 + beta_register + alpha_author + eps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from idiolect.contamination import CorpusSample, filter_contaminated_corpus
from idiolect.stylometry import (
    FEATURE_NAMES,
    RegisterName,
    StylometricVector,
    extract_stylometric_vector,
)


def _add_coords(a: tuple[float, ...], b: tuple[float, ...], sign: float = 1.0) -> tuple[float, ...]:
    return tuple(x + sign * y for x, y in zip(a, b, strict=True))


def _mul_coords(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True, slots=True)
class FactorizedIdiolectModel:
    """Disentangles invariant author idiolect (alpha_u) from register shifts (beta_r).

    Given observations across multiple authors and registers, cell-balanced alternating
    ridge projections solve for:
        phi(u, r) ≈ mu_0 + beta_r + alpha_u
    paired with per-coordinate Empirical-Bayes cross-register shrinkage weights w_{r, d}
    estimated from multi-register training authors for zero-shot held-out register prediction.
    """

    global_mean: tuple[float, ...]
    register_shifts: dict[RegisterName, tuple[float, ...]]
    author_idiolects: dict[str, tuple[float, ...]]
    coordinate_weights: dict[RegisterName, tuple[float, ...]] = field(default_factory=dict)
    observed_registers: dict[str, frozenset[RegisterName]] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        samples: list[CorpusSample],
        *,
        filter_ai: bool = True,
        min_human_score: float = 0.65,
        ridge_shrinkage: float = 0.15,
        alternating_steps: int = 8,
        use_eb_shrinkage: bool = True,
    ) -> FactorizedIdiolectModel:
        """Fit global mean, register shifts, and invariant author idiolect residuals."""
        by_author: dict[str, list[CorpusSample]] = defaultdict(list)
        for sample in samples:
            by_author[sample.author_id].append(sample)

        observations: list[tuple[str, RegisterName, StylometricVector, float]] = []
        if filter_ai:
            for author_samples in by_author.values():
                filtered = filter_contaminated_corpus(
                    author_samples,
                    min_human_score=min_human_score,
                )
                chosen = filtered.accepted or tuple(author_samples)
                for s in chosen:
                    rep = filtered.reports[s.sample_id]
                    observations.append((s.author_id, s.register, rep.vector, rep.human_score))
        else:
            for s in samples:
                observations.append(
                    (s.author_id, s.register, extract_stylometric_vector(s.text), 1.0)
                )

        return cls.fit_vectors(
            observations,
            ridge_shrinkage=ridge_shrinkage,
            alternating_steps=alternating_steps,
            use_eb_shrinkage=use_eb_shrinkage,
        )

    @classmethod
    def fit_vectors(
        cls,
        observations: list[tuple[str, RegisterName, StylometricVector, float]],
        *,
        ridge_shrinkage: float = 0.15,
        alternating_steps: int = 8,
        use_eb_shrinkage: bool = True,
    ) -> FactorizedIdiolectModel:
        """Fit factorization directly from pre-extracted (author, register, vector, weight) tuples."""
        if not observations:
            zero = tuple(0.0 for _ in FEATURE_NAMES)
            return cls(global_mean=zero, register_shifts={}, author_idiolects={})

        # Aggregate weighted centroids per (author, register) cell so long documents do not
        # overwhelm short-message registers in mu_0 and beta_r estimation.
        cell_items: dict[tuple[str, RegisterName], list[tuple[StylometricVector, float]]] = (
            defaultdict(list)
        )
        for author_id, register, vec, weight in observations:
            cell_items[(author_id, register)].append((vec, max(0.05, weight)))

        cells: list[tuple[str, RegisterName, tuple[float, ...]]] = []
        cell_map: dict[tuple[str, RegisterName], tuple[float, ...]] = {}
        author_regs: dict[str, set[RegisterName]] = defaultdict(set)
        for (author_id, register), items in cell_items.items():
            total_w = sum(max(1, v.word_count) * w for v, w in items)
            acc = [0.0] * len(FEATURE_NAMES)
            for v, w in items:
                coeff = (max(1, v.word_count) * w) / total_w
                for d, val in enumerate(v.coords):
                    acc[d] += val * coeff
            coords = tuple(acc)
            cells.append((author_id, register, coords))
            cell_map[(author_id, register)] = coords
            author_regs[author_id].add(register)

        registers = sorted({r for _, r, _ in cells})
        authors = sorted({u for u, _, _ in cells})
        n_dims = len(FEATURE_NAMES)
        n_regs = len(registers)
        n_auths = len(authors)
        reg_idx = {r: idx for idx, r in enumerate(registers)}
        auth_idx = {u: idx for idx, u in enumerate(authors)}

        indexed_cells = [(auth_idx[u], reg_idx[r], coords) for u, r, coords in cells]
        n_cells = len(indexed_cells)
        mu_0 = [sum(c[d] for _, _, c in indexed_cells) / n_cells for d in range(n_dims)]
        beta_arr = [[0.0] * n_dims for _ in range(n_regs)]
        alpha_arr = [[0.0] * n_dims for _ in range(n_auths)]

        for _ in range(alternating_steps):
            reg_sums = [[0.0] * n_dims for _ in range(n_regs)]
            reg_cnts = [0] * n_regs
            for u_i, r_i, coords in indexed_cells:
                au = alpha_arr[u_i]
                rs = reg_sums[r_i]
                reg_cnts[r_i] += 1
                for d in range(n_dims):
                    rs[d] += coords[d] - mu_0[d] - au[d]
            for r_i in range(n_regs):
                n_r = reg_cnts[r_i]
                shrink = 1.0 / (n_r + ridge_shrinkage)
                br = beta_arr[r_i]
                rs = reg_sums[r_i]
                for d in range(n_dims):
                    br[d] = rs[d] * shrink
            for d in range(n_dims):
                mean_b = sum(beta_arr[r_i][d] for r_i in range(n_regs)) / n_regs
                for r_i in range(n_regs):
                    beta_arr[r_i][d] -= mean_b

            auth_sums = [[0.0] * n_dims for _ in range(n_auths)]
            auth_cnts = [0] * n_auths
            for u_i, r_i, coords in indexed_cells:
                br = beta_arr[r_i]
                asum = auth_sums[u_i]
                auth_cnts[u_i] += 1
                for d in range(n_dims):
                    asum[d] += coords[d] - mu_0[d] - br[d]
            for u_i in range(n_auths):
                n_u = auth_cnts[u_i]
                shrink = 1.0 / (n_u + ridge_shrinkage)
                au = alpha_arr[u_i]
                asum = auth_sums[u_i]
                for d in range(n_dims):
                    au[d] = asum[d] * shrink
            for d in range(n_dims):
                mean_a = sum(alpha_arr[u_i][d] for u_i in range(n_auths)) / n_auths
                for u_i in range(n_auths):
                    alpha_arr[u_i][d] -= mean_a

            new_mu = [0.0] * n_dims
            for u_i, r_i, coords in indexed_cells:
                br = beta_arr[r_i]
                au = alpha_arr[u_i]
                for d in range(n_dims):
                    new_mu[d] += coords[d] - br[d] - au[d]
            mu_0 = [val / n_cells for val in new_mu]

        mu_0_t = tuple(mu_0)
        beta = {r: tuple(beta_arr[reg_idx[r]]) for r in registers}
        alpha = {u: tuple(alpha_arr[auth_idx[u]]) for u in authors}

        coord_weights: dict[RegisterName, tuple[float, ...]] = {}
        if use_eb_shrinkage:
            for r_tgt in registers:
                multi_authors = [
                    u for u in authors if r_tgt in author_regs[u] and len(author_regs[u]) >= 2
                ]
                if len(multi_authors) < 4:
                    continue
                b_tgt = beta[r_tgt]
                var_x = [0.0] * n_dims
                cov_xy = [0.0] * n_dims
                for u in multi_authors:
                    other_regs = [r for r in author_regs[u] if r != r_tgt]
                    n_other = len(other_regs)
                    tgt_c = cell_map[(u, r_tgt)]
                    for d in range(n_dims):
                        sr_d = (
                            sum(cell_map[(u, r)][d] - mu_0_t[d] - beta[r][d] for r in other_regs)
                            / n_other
                        )
                        tr_d = tgt_c[d] - mu_0_t[d] - b_tgt[d]
                        var_x[d] += sr_d * sr_d
                        cov_xy[d] += sr_d * tr_d
                coord_weights[r_tgt] = tuple(
                    max(0.0, min(1.0, cov_xy[d] / var_x[d])) if var_x[d] > 1e-9 else 0.0
                    for d in range(n_dims)
                )

        return cls(
            global_mean=mu_0_t,
            register_shifts=beta,
            author_idiolects=alpha,
            coordinate_weights=coord_weights,
            observed_registers={u: frozenset(regs) for u, regs in author_regs.items()},
        )

    def predict_target(
        self,
        author_id: str,
        register: RegisterName,
        *,
        apply_eb: bool = True,
    ) -> StylometricVector:
        """Predict an author's stylometric coordinates in any target register (including zero-shot)."""
        zero = tuple(0.0 for _ in FEATURE_NAMES)
        alpha_u = self.author_idiolects.get(author_id, zero)
        beta_r = self.register_shifts.get(register, zero)
        obs = self.observed_registers.get(author_id, frozenset())
        if apply_eb and register not in obs and register in self.coordinate_weights:
            alpha_u = _mul_coords(alpha_u, self.coordinate_weights[register])
        coords = _add_coords(_add_coords(self.global_mean, beta_r), alpha_u)
        return StylometricVector(coords=coords, word_count=100, sentence_count=10)
