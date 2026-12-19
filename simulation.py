"""Core hybrid continuous-discrete language evolution simulation engine.

Implements Equations (1)-(8) and Flowchart Figure 2 from preliminary_report.pdf:
  - Coupled n-language population ODEs (birth/death, optional immigration I_i,
    similarity-scaled directional migration M_ij, and Abrams-Strogatz switching C_ij
    with coupling mode in {"coupled", "uncoupled", "no_switching"}).
  - Exact calendar-year event sub-stepping via EventScheduler + RK45.
  - Dynamic language branching (P_i >= P_split) and extinction freezing (P_i < 1).
  - Exact orthogonal tangent-space Gaussian drift on S^{d-1} calibrated via
    brentq + Generalized Gauss-Laguerre quadrature so E[v_new . v_old] = rho.
  - Simultaneous 3-stage Swadesh word update (drift, gradual pull, borrowing).
"""

from __future__ import annotations

import functools
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy import integrate, optimize, special, stats
from scipy.integrate import solve_ivp

from events import EventScheduler, ScheduledEvent

_TOL = 1e-9


@functools.lru_cache(maxsize=512)
def solve_sigma_t(rho: float, dim: int) -> float:
    """Solve E[(1 + sigma_t^2 * X)^(-1/2)] = rho for X ~ chi^2_{dim-1}.

    Uses 64-point Generalized Gauss-Laguerre quadrature with log-gamma
    normalisation, falling back to adaptive quad if weights lose precision
    at extreme dimensions.
    """
    rho = float(rho)
    dim = int(dim)
    if dim < 2:
        raise ValueError(f"dim must be >= 2 for tangent-sphere drift, got {dim}.")
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho must lie in (0, 1], got {rho}.")
    if rho >= 1.0 - 1e-15:
        return 0.0

    df = dim - 1
    alpha = 0.5 * df - 1.0
    use_laguerre = False
    x_pts: np.ndarray | None = None
    w_norm: np.ndarray | None = None

    if dim <= 180:
        try:
            nodes, weights = special.roots_genlaguerre(64, alpha)
            log_w = np.log(np.maximum(weights, 1e-300)) - special.gammaln(0.5 * df)
            w_cand = np.exp(log_w)
            if (
                np.all(np.isfinite(w_cand))
                and np.all(np.isfinite(nodes))
                and abs(float(np.sum(w_cand)) - 1.0) < 1e-6
            ):
                x_pts = 2.0 * nodes
                w_norm = w_cand
                use_laguerre = True
        except Exception:
            use_laguerre = False

    if use_laguerre and x_pts is not None and w_norm is not None:
        def _obj(sigma: float) -> float:
            return float(np.sum(w_norm / np.sqrt(1.0 + (sigma * sigma) * x_pts))) - rho
    else:
        spread = 12.0 * math.sqrt(2.0 * df)
        lo_x = max(0.0, df - spread)
        hi_x = df + spread
        def _obj(sigma: float) -> float:
            val, _ = integrate.quad(
                lambda x: ((1.0 + (sigma * sigma) * x) ** -0.5) * stats.chi2.pdf(x, df=df),
                lo_x,
                hi_x,
                points=[float(df)],
                limit=120,
            )
            return float(val) - rho

    hi = 1.0
    while _obj(hi) > 0.0 and hi < 1e6:
        hi *= 2.0
    return float(optimize.brentq(_obj, 0.0, hi, xtol=1e-12, rtol=1e-12))


def compute_ci95(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute sample mean, SD, SE, and Student-t 95% confidence interval."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "sd": float("nan"),
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "ci95_half_width": float("nan"),
        }
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
        "ci95_half_width": float(half),
    }


def _random_unit_words(rng: np.random.Generator, n: int, num_words: int, dim: int) -> np.ndarray:
    vecs = rng.normal(0.0, 1.0, size=(n, num_words, dim))
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-15, norms, 1.0)
    return vecs / norms


def build_correlated_words(
    rng: np.random.Generator,
    n: int,
    num_words: int,
    dim: int,
    shared_root: bool = False,
    initial_similarity: float | None = None,
    initial_similarity_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> np.ndarray:
    """Initialise ``(n, num_words, dim)`` unit word vectors.

    Supports:
      - ``shared_root=True``: identical word list across all languages (S_ij = 1).
      - ``initial_similarity`` (for n=2): exact Gram-Schmidt orthogonalisation so
        every word pair has dot product equal to S_0.
      - ``initial_similarity_matrix``: symmetric PSD target matrix realized via
        eigen/Cholesky factorisation + per-word random orthogonal rotation.
      - Otherwise: independent isotropic unit vectors (unrelated languages).
    """
    if shared_root:
        root = _random_unit_words(rng, 1, num_words, dim)
        return np.repeat(root, n, axis=0)

    if initial_similarity is not None:
        if n != 2:
            raise ValueError(f"Scalar initial_similarity requires n=2, got n={n}.")
        s0 = float(np.clip(initial_similarity, -1.0, 1.0))
        u = _random_unit_words(rng, 1, num_words, dim)[0]  # (W, d)
        if s0 >= 1.0 - 1e-15:
            return np.stack([u, u.copy()], axis=0)
        if s0 <= -1.0 + 1e-15:
            return np.stack([u, -u.copy()], axis=0)

        w = rng.normal(0.0, 1.0, size=(num_words, dim))
        proj = np.sum(w * u, axis=-1, keepdims=True) * u
        perp = w - proj
        perp_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        # Rare fallback if random draw was collinear with u
        bad = (perp_norm[:, 0] < 1e-12)
        if np.any(bad):
            alt = np.zeros_like(perp[bad])
            alt[:, 0] = 1.0
            alt -= np.sum(alt * u[bad], axis=-1, keepdims=True) * u[bad]
            zero_alt = np.linalg.norm(alt, axis=-1) < 1e-12
            if np.any(zero_alt):
                alt[zero_alt] = 0.0
                alt[zero_alt, 1] = 1.0
                alt[zero_alt] -= np.sum(alt[zero_alt] * u[bad][zero_alt], axis=-1, keepdims=True) * u[bad][zero_alt]
            perp[bad] = alt
            perp_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        e_perp = perp / perp_norm
        v = s0 * u + math.sqrt(max(0.0, 1.0 - s0 * s0)) * e_perp
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        return np.stack([u, v], axis=0)

    if initial_similarity_matrix is not None:
        S0 = np.asarray(initial_similarity_matrix, dtype=float)
        if S0.shape != (n, n):
            raise ValueError(f"initial_similarity_matrix must have shape {(n, n)}, got {S0.shape}.")
        S0 = 0.5 * (S0 + S0.T)
        np.fill_diagonal(S0, 1.0)
        eigvals, eigvecs = np.linalg.eigh(S0)
        eigvals = np.maximum(eigvals, 0.0)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        k_use = min(n, dim)
        B = np.zeros((n, dim), dtype=float)
        B[:, :k_use] = eigvecs[:, :k_use] * np.sqrt(eigvals[:k_use])
        # Normalise rows so vectors stay unit-length even if dim < n required truncation
        b_norms = np.linalg.norm(B, axis=-1, keepdims=True)
        b_norms = np.where(b_norms > 1e-15, b_norms, 1.0)
        B /= b_norms

        L = np.zeros((n, num_words, dim), dtype=float)
        for k in range(num_words):
            Q, R = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
            signs = np.sign(np.diag(R))
            signs[signs == 0.0] = 1.0
            Q = Q * signs
            L[:, k, :] = B @ Q.T
        L /= np.linalg.norm(L, axis=-1, keepdims=True)
        return L

    return _random_unit_words(rng, n, num_words, dim)


@dataclass
class SimConfig:
    """Configuration container for :class:`LanguageSimulation`."""

    names: Sequence[str]
    pops: Sequence[float]
    birth_rates: Sequence[float]
    death_rates: Sequence[float]
    statuses: Sequence[float]
    C_matrix: Sequence[Sequence[float]]
    M_matrix: Sequence[Sequence[float]] | None = None
    immigration: Sequence[float] | None = None
    shared_root: bool = False
    initial_similarity: float | None = None
    initial_similarity_matrix: Sequence[Sequence[float]] | None = None
    num_words: int = 100
    dim: int = 3
    rho: float = 0.991276
    a: float = 1.15
    lam: float = 0.030
    beta_pull: float = 0.015
    P_split: float | tuple[float, float] = 1e18
    phi_split: float | tuple[float, float] = 0.30
    branch_m_range: tuple[float, float] = (2e-5, 5e-5)
    branch_c: float = 0.0
    sister_c: float = 0.0
    max_langs: int = 8
    extinction_threshold: float = 1.0
    coupling_mode: str = "coupled"
    t_start: float = 0.0
    events: list[ScheduledEvent] = field(default_factory=list)
    seed: int = 42
    verbose: bool = False


class LanguageSimulation:
    """Unified hybrid ODE + 3D Swadesh Markov-chain language evolution simulator."""

    def __init__(
        self,
        config: SimConfig | None = None,
        *,
        names: Sequence[str] | None = None,
        pops: Sequence[float] | None = None,
        birth_rates: Sequence[float] | None = None,
        death_rates: Sequence[float] | None = None,
        statuses: Sequence[float] | None = None,
        C_matrix: Sequence[Sequence[float]] | None = None,
        M_matrix: Sequence[Sequence[float]] | None = None,
        immigration: Sequence[float] | None = None,
        shared_root: bool = False,
        initial_similarity: float | None = None,
        initial_similarity_matrix: Sequence[Sequence[float]] | None = None,
        num_words: int = 100,
        dim: int = 3,
        rho: float = 0.991276,
        a: float = 1.15,
        lam: float = 0.030,
        beta_pull: float | None = None,
        blend_rate: float | None = None,
        P_split: float | tuple[float, float] = 1e18,
        phi_split: float | tuple[float, float] = 0.30,
        branch_m_range: tuple[float, float] = (2e-5, 5e-5),
        branch_c: float = 0.0,
        sister_c: float = 0.0,
        max_langs: int = 8,
        extinction_threshold: float = 1.0,
        coupling_mode: str = "coupled",
        t_start: float = 0.0,
        events: Iterable[ScheduledEvent] | None = None,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        if config is None:
            if names is None or pops is None or birth_rates is None or death_rates is None or statuses is None or C_matrix is None:
                raise ValueError("Provide either config=SimConfig(...) or all required initial arrays.")
            resolved_beta = (
                float(beta_pull)
                if beta_pull is not None
                else (float(blend_rate) if blend_rate is not None else 0.015)
            )
            config = SimConfig(
                names=names,
                pops=pops,
                birth_rates=birth_rates,
                death_rates=death_rates,
                statuses=statuses,
                C_matrix=C_matrix,
                M_matrix=M_matrix,
                immigration=immigration,
                shared_root=shared_root,
                initial_similarity=initial_similarity,
                initial_similarity_matrix=initial_similarity_matrix,
                num_words=num_words,
                dim=dim,
                rho=rho,
                a=a,
                lam=lam,
                beta_pull=resolved_beta,
                P_split=P_split,
                phi_split=phi_split,
                branch_m_range=branch_m_range,
                branch_c=branch_c,
                sister_c=sister_c,
                max_langs=max_langs,
                extinction_threshold=extinction_threshold,
                coupling_mode=coupling_mode,
                t_start=t_start,
                events=list(events) if events else [],
                seed=seed,
                verbose=verbose,
            )

        if config.coupling_mode not in ("coupled", "uncoupled", "no_switching"):
            raise ValueError(
                f"Invalid coupling_mode={config.coupling_mode!r}; "
                "expected 'coupled', 'uncoupled', or 'no_switching'."
            )

        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.num_words = int(config.num_words)
        self.dim = int(config.dim)
        self.rho = float(config.rho)
        self.a = float(config.a)
        self.lam = float(config.lam)
        self.beta_pull = float(config.beta_pull)
        self.P_split = config.P_split
        self.phi_split = config.phi_split
        self.branch_m_range = config.branch_m_range
        self.branch_c = float(config.branch_c)
        self.sister_c = float(config.sister_c)
        self.max_langs = int(config.max_langs)
        self.extinction_threshold = float(config.extinction_threshold)
        self.coupling_mode = config.coupling_mode
        self.t_start = float(config.t_start)
        self.current_time = float(config.t_start)
        self.verbose = bool(config.verbose)

        n = len(config.names)
        self.names: list[str] = list(config.names)
        self.p = np.array(config.pops, dtype=float)
        self.b = np.array(config.birth_rates, dtype=float)
        self.d = np.array(config.death_rates, dtype=float)
        self.s = np.array(config.statuses, dtype=float)
        self.immigration = (
            np.array(config.immigration, dtype=float)
            if config.immigration is not None
            else np.zeros(n, dtype=float)
        )
        self.extinct = np.zeros(n, dtype=bool)
        self.p_split_thresholds = np.array(
            [self._sample_param(config.P_split) for _ in range(n)], dtype=float
        )

        self.C = np.array(config.C_matrix, dtype=float)
        self.M = (
            np.array(config.M_matrix, dtype=float)
            if config.M_matrix is not None
            else np.zeros((n, n), dtype=float)
        )

        # Initialise d-dimensional unit word vectors and store ancestral baseline
        self.L = build_correlated_words(
            self.rng,
            n=n,
            num_words=self.num_words,
            dim=self.dim,
            shared_root=config.shared_root,
            initial_similarity=config.initial_similarity,
            initial_similarity_matrix=config.initial_similarity_matrix,
        )
        self.initial_L = self.L.copy()

        # Precompute sigma_t once for standard 25-year step
        self.sigma_t_25 = solve_sigma_t(self.rho, self.dim) if self.rho < 1.0 else 0.0

        # Event scheduler
        self.scheduler = EventScheduler(config.events)
        self.event_log: list[dict[str, Any]] = []

        # History logs
        self.times: list[float] = [self.t_start]
        self.pop_history: list[np.ndarray] = [self.p.copy()]
        self.sim_history: list[np.ndarray] = [self.similarity_matrix()]
        self.ancestor_sim_history: list[np.ndarray] = [self.ancestor_similarity()]
        self.word0_history: list[np.ndarray] = [self.L[:, 0, :].copy()]
        self.extinct_history: list[np.ndarray] = [self.extinct.copy()]
        self.branch_events: list[tuple[float, str, str, float, float]] = []
        self.extinction_events: list[tuple[float, str, float]] = []
        self.eval_snapshots: dict[float, dict[str, Any]] = {}

    def _sample_param(self, val: float | tuple[float, float] | list[float]) -> float:
        if isinstance(val, (tuple, list)):
            return float(self.rng.uniform(val[0], val[1]))
        return float(val)

    def similarity_matrix(self, clip: bool = True) -> np.ndarray:
        """Pairwise lexical similarity S_ij via averaged cosine similarity BEFORE clipping."""
        cos_per_word = np.einsum("ikd,jkd->ijk", self.L, self.L)
        mean_cos = np.mean(cos_per_word, axis=-1)
        if clip:
            S = np.clip(mean_cos, 0.0, 1.0)
        else:
            S = mean_cos
        np.fill_diagonal(S, 1.0)
        return S

    def ancestor_similarity(self, clip: bool = True) -> np.ndarray:
        """Cosine similarity of each language to its own ancestral baseline ``initial_L``."""
        dot_per_word = np.sum(self.L * self.initial_L, axis=-1)
        mean_dot = np.mean(dot_per_word, axis=-1)
        return np.clip(mean_dot, 0.0, 1.0) if clip else mean_dot

    def _ode_rhs(self, _t: float, p: np.ndarray, S: np.ndarray) -> np.ndarray:
        """Equation (4) coupled ODE RHS with frozen extinct languages."""
        n = len(p)
        p_safe = np.maximum(p, 0.0)
        active = ~self.extinct
        dp = np.zeros(n, dtype=float)
        dp[active] = (self.b[active] - self.d[active]) * p_safe[active] + self.immigration[active]

        for i in range(n):
            if self.extinct[i]:
                continue
            for j in range(n):
                if i == j or self.extinct[j]:
                    continue

                # Directional migration i -> j scaled by lexical similarity S_ij
                m_ij = self.M[i, j]
                if m_ij > 0.0:
                    mig = m_ij * S[i, j] * p_safe[i]
                    dp[i] -= mig
                    dp[j] += mig

                # Symmetric Abrams-Strogatz language switching (computed once per pair i < j)
                if i < j and self.coupling_mode != "no_switching":
                    c_ij = self.C[i, j]
                    if c_ij > 0.0:
                        tot = p_safe[i] + p_safe[j]
                        if tot > 1e-12:
                            f_i = p_safe[i] / tot
                            f_j = p_safe[j] / tot
                            gamma_ij = (1.0 + S[i, j]) if self.coupling_mode == "coupled" else 1.0
                            switch = (
                                c_ij
                                * gamma_ij
                                * (
                                    self.s[i] * p_safe[j] * (f_i ** self.a)
                                    - self.s[j] * p_safe[i] * (f_j ** self.a)
                                )
                            )
                            dp[i] += switch
                            dp[j] -= switch
        return dp

    def _check_extinction(self, t: float) -> None:
        """Mark languages below ``extinction_threshold`` extinct and freeze word vectors.

        Leaves the small residual speaker count (< 1) in ``self.p`` untouched so
        conservation checks when b == d and I == 0 remain exact to machine precision,
        while ``_ode_rhs`` sets dp[i] = 0 and ``_update_words`` freezes L[i].
        """
        for i in range(len(self.names)):
            if not self.extinct[i] and self.p[i] < self.extinction_threshold:
                self.extinct[i] = True
                self.extinction_events.append((float(t), self.names[i], float(self.p[i])))
                if self.verbose:
                    print(f"  [Year {t:6.1f}] EXTINCT: {self.names[i]} (P={self.p[i]:.3f})")

    def _check_branching(self, t: float) -> None:
        """Any non-extinct language with P_i >= P_split splits off a daughter branch."""
        current_n = len(self.names)
        for i in range(current_n):
            if len(self.names) >= self.max_langs:
                break
            if self.extinct[i]:
                continue
            if self.p[i] >= self.p_split_thresholds[i]:
                phi = self._sample_param(self.phi_split)
                founders = phi * self.p[i]
                self.p[i] -= founders

                child_idx = len(self.names)
                child_name = f"{self.names[i]}.{child_idx}"
                self.names.append(child_name)
                self.p = np.append(self.p, founders)
                self.p_split_thresholds[i] = self._sample_param(self.P_split)
                self.p_split_thresholds = np.append(
                    self.p_split_thresholds, self._sample_param(self.P_split)
                )

                self.b = np.append(self.b, self.b[i])
                self.d = np.append(self.d, self.d[i])
                self.s = np.append(self.s, self.s[i] * 0.95)
                self.immigration = np.append(self.immigration, 0.0)
                self.extinct = np.append(self.extinct, False)
                self.L = np.concatenate([self.L, self.L[i : i + 1].copy()], axis=0)
                self.initial_L = np.concatenate(
                    [self.initial_L, self.initial_L[i : i + 1].copy()], axis=0
                )

                old_size = self.M.shape[0]
                new_M = np.zeros((old_size + 1, old_size + 1), dtype=float)
                new_M[:old_size, :old_size] = self.M
                m_val = float(self.rng.uniform(*self.branch_m_range))
                new_M[i, child_idx] = m_val
                self.M = new_M

                new_C = np.zeros((old_size + 1, old_size + 1), dtype=float)
                new_C[:old_size, :old_size] = self.C
                new_C[i, child_idx] = self.branch_c
                new_C[child_idx, i] = self.branch_c
                if self.sister_c > 0.0:
                    for k in range(old_size):
                        if k != i and (
                            self.C[i, k] > 0.0
                            or self.M[i, k] > 0.0
                            or self.M[k, i] > 0.0
                        ):
                            new_C[k, child_idx] = self.sister_c
                            new_C[child_idx, k] = self.sister_c
                self.C = new_C

                self.branch_events.append((float(t), self.names[i], child_name, m_val, float(founders)))
                if self.verbose:
                    print(
                        f"  [Year {t:6.1f}] BRANCH: {self.names[i]} -> {child_name} "
                        f"(founders={founders:.0f} [{phi:.0%}], m={m_val:.5f})"
                    )

    def _update_words(self, S: np.ndarray, dt_step: float = 25.0) -> None:
        """Simultaneous 3-stage Swadesh word update (Eqs. 6-8)."""
        n = len(self.names)
        old_L = self.L.copy()
        new_L = old_L.copy()

        # Stage 1: Orthogonal tangent-space Gaussian drift (Eq. 6)
        if abs(dt_step - 25.0) <= _TOL:
            sigma_t = self.sigma_t_25
        else:
            rho_step = self.rho ** (dt_step / 25.0)
            sigma_t = solve_sigma_t(rho_step, self.dim) if rho_step < 1.0 else 0.0

        active_idxs = [i for i in range(n) if not self.extinct[i]]
        if not active_idxs:
            return

        if sigma_t > 0.0:
            z = self.rng.normal(0.0, sigma_t, size=(len(active_idxs), self.num_words, self.dim))
            for loc_i, i in enumerate(active_idxs):
                v_old = old_L[i]
                zi = z[loc_i]
                z_perp = zi - np.sum(zi * v_old, axis=-1, keepdims=True) * v_old
                drifted = v_old + z_perp
                new_L[i] = drifted / np.linalg.norm(drifted, axis=-1, keepdims=True)

        # Stages 2 & 3: Gradual pull (Eq. 7) + probabilistic borrowing (Eq. 8)
        accent_scale = 0.05 / math.sqrt(self.dim)
        for i in active_idxs:
            p_borrow = np.zeros(n, dtype=float)
            has_contact = False

            for j in active_idxs:
                if i == j:
                    continue
                link = dt_step * (self.C[i, j] + 5.0 * self.M[j, i])
                if link <= 0.0:
                    continue
                tot = self.p[i] + self.p[j]
                if tot <= 1e-12:
                    continue
                has_contact = True
                dom = self.p[j] / tot
                pull = link * dom * self.s[j]

                eta = min(0.35, self.beta_pull * pull)
                if eta > 0.0:
                    shifted = (1.0 - eta) * new_L[i] + eta * old_L[j]
                    new_L[i] = shifted / np.linalg.norm(shifted, axis=-1, keepdims=True)

                p_borrow[j] = self.lam * pull * (1.0 + 0.5 * S[i, j])

            if not has_contact:
                continue

            total_b = float(np.sum(p_borrow))
            if total_b <= 0.0:
                continue
            if total_b > 1.0:
                p_borrow /= total_b
            probs = np.append(p_borrow, max(0.0, 1.0 - float(np.sum(p_borrow))))
            probs /= float(np.sum(probs))

            actions = self.rng.choice(n + 1, size=self.num_words, p=probs)
            for j in active_idxs:
                if i == j:
                    continue
                mask = (actions == j)
                if np.any(mask):
                    eps_local = self.rng.normal(
                        0.0, accent_scale, size=(int(np.sum(mask)), self.dim)
                    )
                    borrowed = old_L[j, mask] + eps_local
                    new_L[i, mask] = borrowed / np.linalg.norm(
                        borrowed, axis=-1, keepdims=True
                    )

        self.L = new_L

    def _record_snapshot(self, t: float) -> None:
        self.eval_snapshots[float(t)] = {
            "year": float(t),
            "names": list(self.names),
            "pops": self.p.copy(),
            "similarity": self.similarity_matrix(),
            "ancestor_similarity": self.ancestor_similarity(),
            "extinct": self.extinct.copy(),
        }

    def run(
        self,
        total_years: float | None = None,
        t_end: float | None = None,
        dt: float = 25.0,
        eval_years: Sequence[float] | None = None,
    ) -> "LanguageSimulation":
        """Run the hybrid simulation from ``current_time`` to ``t_end``.

        Pauses RK45 at every scheduled event start/end year and every requested
        ``eval_years`` timestamp inside each ``dt`` window.
        """
        if t_end is None:
            if total_years is None:
                raise ValueError("Provide either total_years or t_end.")
            t_end = self.current_time + float(total_years)
        else:
            t_end = float(t_end)

        eval_list = sorted({float(y) for y in eval_years}) if eval_years else []

        # Apply events at starting timestamp
        self.scheduler.apply_at(self.current_time, self)
        for ey in eval_list:
            if abs(ey - self.current_time) <= _TOL:
                self._record_snapshot(ey)

        t0 = self.current_time
        while t0 < t_end - _TOL:
            t1 = min(t0 + float(dt), t_end)
            S = self.similarity_matrix()

            # Collect exact internal breakpoints (events + eval_years) in (t0, t1]
            bps = self.scheduler.get_breakpoints(t0, t1)
            for ey in eval_list:
                if t0 + _TOL < ey <= t1 + _TOL:
                    bps.append(ey)
            bps.append(t1)
            bps.sort()
            dedup_bps = [bps[0]]
            for b in bps[1:]:
                if abs(b - dedup_bps[-1]) > _TOL:
                    dedup_bps.append(b)

            ta = t0
            for tb in dedup_bps:
                if tb > ta + _TOL:
                    sol = solve_ivp(
                        self._ode_rhs,
                        (ta, tb),
                        self.p,
                        args=(S,),
                        method="RK45",
                        rtol=1e-7,
                        atol=1e-9,
                    )
                    self.p = np.maximum(sol.y[:, -1], 0.0)
                    ta = tb
                # Record eval snapshot at exact timestamp before branching/word step alters state
                for ey in eval_list:
                    if abs(ey - tb) <= _TOL:
                        self._record_snapshot(ey)
                # Apply/revert any events at exact timestamp tb
                self.scheduler.apply_at(tb, self)

            # Check extinction and dynamic branching at end of window
            self._check_extinction(t1)
            self._check_branching(t1)

            # Simultaneous 3-stage word update across window length dt_step
            S_after = self.similarity_matrix()
            self._update_words(S_after, dt_step=t1 - t0)

            # Log window-end state
            self.times.append(t1)
            self.pop_history.append(self.p.copy())
            self.sim_history.append(self.similarity_matrix())
            self.ancestor_sim_history.append(self.ancestor_similarity())
            self.word0_history.append(self.L[:, 0, :].copy())
            self.extinct_history.append(self.extinct.copy())
            t0 = t1
            self.current_time = t1

        return self


def run_monte_carlo(
    runner: Callable[[int], Any],
    seeds: Sequence[int] = tuple(range(50)),
    workers: int = 1,
) -> list[Any]:
    """Run ``runner(seed)`` across ``seeds``, optionally using multiple processes."""
    seed_list = [int(s) for s in seeds]
    if workers > 1 and len(seed_list) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(runner, seed_list))
    return [runner(s) for s in seed_list]
