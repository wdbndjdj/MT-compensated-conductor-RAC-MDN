"""Differentiable Joint Basal-Depth CRPS, Split-Conformal Calibration, and Bootstrap Inference.

Implements:
  1. `joint_basal_crps_loss`: Unbiased antithetic mixture-weighted energy CRPS
     (Ferro 2014 within-component fair weighting) for 5-D scalar `b = t + h` and
     6-D / 7-D / 8-D multi-station basal-depth profiles `b(x_s)` (requires `torch`).
  2. `empirical_crps_1d` & `empirical_crps_batch`: Exact `O(M log M)` order-statistic CRPS (pure NumPy).
  3. `fit_split_conformal_95` & `apply_split_conformal_95`: Finite-sample valid
     split-conformal 95% interval calibration (`k = ceil(0.95 * (N_cal + 1))`, pure NumPy).
  4. `fit_calibrated_llr_threshold`: Fits calibrated log-odds threshold `hat_c`
     strictly on `(A, T, V)` validation pairs (`0%` `Fixed F` exposure, pure NumPy/SciPy).
  5. `paired_cluster_bootstrap_ci`: Deterministic 10,000-resample cluster bootstrap (pure NumPy).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_expit

from .rac_mdn_models import LOGIT_SCALE_DEFAULT, TORCH_AVAILABLE, decode_bounded_logit

if TORCH_AVAILABLE:
    import torch

    _PAIR_WEIGHT_CACHE: dict[tuple[torch.device, int, int], torch.Tensor] = {}

    def _antithetic_unbiased_pair_weights(device: torch.device, k_comp: int, n_samples: int) -> torch.Tensor:
        key = (device, k_comp, n_samples)
        cached = _PAIR_WEIGHT_CACHE.get(key)
        if cached is not None:
            return cached
        w = torch.full(
            (k_comp, n_samples, k_comp, n_samples),
            1.0 / float(n_samples * n_samples),
            dtype=torch.float64,
            device=device,
        )
        half = n_samples // 2
        idx = torch.arange(n_samples, device=device)
        valid_within = (idx % half)[:, None] != (idx % half)[None, :]
        denom = float(n_samples * (n_samples - 2))
        w_within = torch.where(
            valid_within,
            torch.tensor(1.0 / denom, dtype=torch.float64, device=device),
            torch.tensor(0.0, dtype=torch.float64, device=device),
        )
        for k in range(k_comp):
            w[k, :, k, :] = w_within
        out = w.unsqueeze(0).contiguous()
        _PAIR_WEIGHT_CACHE[key] = out
        return out


    def _default_basal_depth_from_theta(
        theta: torch.Tensor,
        station_x_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map physical `theta` `(..., D)` (`D in {5, 6, 7, 8}`) to basal depth `(..., S)` in metres."""
        d = theta.shape[-1]
        if d == 5:
            return (theta[..., 1] + theta[..., 3]).unsqueeze(-1)
        if station_x_m is None:
            raise ValueError(f"station_x_m is required for {d}-D basal-depth profile evaluation")
        xs = station_x_m.to(device=theta.device, dtype=torch.float64)
        while xs.ndim < theta.ndim:
            xs = xs.unsqueeze(0)
        if d == 6:
            x0 = theta[..., 0:1]
            top = theta[..., 1:2]
            h0 = theta[..., 3:4]
            slope = torch.tan(torch.deg2rad(theta[..., 5:6]))
            raw_b = top + h0 - slope * (xs - x0)
            return torch.clamp(raw_b, min=top, max=torch.full_like(raw_b, 3300.0))
        if d in (7, 8):
            xh = theta[..., 0:1]
            top = theta[..., 1:2]
            hh = theta[..., 3:4]
            ae_col = 5 if d == 7 else 6
            aw_col = 6 if d == 7 else 7
            se = torch.tan(torch.deg2rad(theta[..., ae_col : ae_col + 1]))
            sw = torch.tan(torch.deg2rad(theta[..., aw_col : aw_col + 1]))
            dx = xs - xh
            raw_b = torch.where(dx >= 0.0, top + hh - se * dx, top + hh - sw * dx)
            return torch.clamp(raw_b, min=top + 40.0, max=torch.full_like(raw_b, 3200.0))
        raise ValueError(f"Unsupported param_dim={d}")


    def joint_basal_crps_loss(
        mdn_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        true_basal_m: torch.Tensor,
        bounds: np.ndarray,
        *,
        station_x_m: torch.Tensor | None = None,
        basal_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        n_samples: int = 32,
        eps_m: float = 1.0e-2,
        scale_m: float = 1000.0,
        logit_scale: float = LOGIT_SCALE_DEFAULT,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Differentiable antithetic unbiased mixture CRPS (`mean_s CRPS(b(x_s)) / scale_m`)."""
        w_log, mu, chol_l = mdn_out
        bsz, k_comp, dim = mu.shape
        if n_samples < 4 or (n_samples % 2 != 0):
            raise ValueError("n_samples must be an even integer >= 4 for antithetic unbiased CRPS")
        dev = mu.device
        half = n_samples // 2

        w64 = w_log.to(torch.float64)
        pi = torch.softmax(w64 - w64.detach().amax(dim=1, keepdim=True), dim=1)
        mu64 = mu.to(torch.float64)
        l64 = torch.tril(chol_l.to(torch.float64))

        eps_half = torch.randn((bsz, k_comp, half, dim), dtype=torch.float64, device=dev, generator=generator)
        eps = torch.cat([eps_half, -eps_half], dim=2)  # (B, K, M, D)
        y_samp = mu64.unsqueeze(2) + torch.matmul(eps, l64.transpose(-1, -2))
        th_samp = decode_bounded_logit(y_samp, bounds, logit_scale=logit_scale)  # (B, K, M, D)

        b_samp = basal_fn(th_samp) if basal_fn is not None else _default_basal_depth_from_theta(th_samp, station_x_m)
        if b_samp.ndim == 3:
            b_samp = b_samp.unsqueeze(-1)  # (B, K, M, S)

        b_true = true_basal_m.to(device=dev, dtype=torch.float64)
        if b_true.ndim == 1:
            b_true = b_true.unsqueeze(-1)  # (B, S)

        def _phi(delta: torch.Tensor) -> torch.Tensor:
            return torch.sqrt(delta.square() + eps_m * eps_m) - eps_m

        skill = (pi[:, :, None] * _phi(b_samp - b_true[:, None, None, :]).mean(dim=2)).sum(dim=1).mean(dim=-1)
        pair_w = _antithetic_unbiased_pair_weights(dev, k_comp, n_samples)
        km = k_comp * n_samples
        n_s = b_samp.shape[-1]
        sub = b_samp.reshape(bsz, km, n_s)
        dpair = sub[:, :, None, :] - sub[:, None, :, :]
        phi_mean = _phi(dpair).mean(dim=-1)
        e_kk = (phi_mean.view(bsz, k_comp, n_samples, k_comp, n_samples) * pair_w).sum(dim=(2, 4))
        spread = 0.5 * (pi.unsqueeze(2) * e_kk * pi.unsqueeze(1)).sum(dim=(1, 2))
        return ((skill - spread) / float(scale_m)).mean()

else:  # pragma: no cover - bare Python without PyTorch

    def joint_basal_crps_loss(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise ImportError("PyTorch is required for differentiable joint_basal_crps_loss.")


def empirical_crps_1d(y_true: float, draws_1d: np.ndarray) -> float:
    """Exact `O(M log M)` order-statistic empirical CRPS for a 1-D posterior sample."""
    x = np.sort(np.asarray(draws_1d, dtype=np.float64).ravel())
    m_len = len(x)
    if m_len == 0:
        raise ValueError("draws_1d must be non-empty")
    weights = (2.0 * np.arange(m_len, dtype=np.float64) + 1.0 - m_len) / float(m_len * m_len)
    offset = x - float(y_true)
    return float(np.mean(np.abs(offset)) - np.dot(offset, weights))


def empirical_crps_batch(y_true_n: np.ndarray, draws_nm: np.ndarray) -> np.ndarray:
    """Exact vectorized order-statistic CRPS per case for `(N,)` truths and `(N, M)` draws."""
    d_sorted = np.sort(np.asarray(draws_nm, dtype=np.float64), axis=1)
    y = np.asarray(y_true_n, dtype=np.float64).ravel()
    n_cases, m_draws = d_sorted.shape
    if len(y) != n_cases:
        raise ValueError(f"Shape mismatch: y={y.shape}, draws={d_sorted.shape}")
    term1 = np.mean(np.abs(d_sorted - y[:, None]), axis=1)
    idx = np.arange(1, m_draws, dtype=np.float64)
    w = (idx / m_draws) * (1.0 - idx / m_draws)
    term2 = np.diff(d_sorted, axis=1) @ w
    return term1 - term2


def fit_split_conformal_95(
    cal_draws: np.ndarray,
    cal_truth: np.ndarray,
    alpha_miscoverage: float = 0.05,
) -> np.ndarray | float:
    """Fit finite-sample valid split-conformal half-width expansion `q_conf` at level `1 - alpha`."""
    draws = np.asarray(cal_draws, dtype=np.float64)
    truth = np.asarray(cal_truth, dtype=np.float64)
    n_cal = draws.shape[0]
    rank_k = math.ceil((1.0 - float(alpha_miscoverage)) * (n_cal + 1))
    rank_k = min(max(rank_k, 1), n_cal)

    q_lo = np.quantile(draws, 0.5 * alpha_miscoverage, axis=1)
    q_hi = np.quantile(draws, 1.0 - 0.5 * alpha_miscoverage, axis=1)
    nonconf = np.maximum(0.0, np.maximum(q_lo - truth, truth - q_hi))
    q_conf = np.sort(nonconf, axis=0)[rank_k - 1]
    return float(q_conf) if np.ndim(q_conf) == 0 else q_conf


def apply_split_conformal_95(
    test_draws: np.ndarray,
    q_conf: np.ndarray | float,
    clip_bounds: tuple[float, float] | None = None,
    alpha_miscoverage: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply calibrated conformal margin `q_conf` to equal-tailed `(1 - alpha)` posterior intervals."""
    draws = np.asarray(test_draws, dtype=np.float64)
    q_lo = np.quantile(draws, 0.5 * alpha_miscoverage, axis=-1 if draws.ndim == 1 else 1)
    q_hi = np.quantile(draws, 1.0 - 0.5 * alpha_miscoverage, axis=-1 if draws.ndim == 1 else 1)
    lo = q_lo - q_conf
    hi = q_hi + q_conf
    if clip_bounds is not None:
        lo = np.maximum(lo, float(clip_bounds[0]))
        hi = np.minimum(hi, float(clip_bounds[1]))
    return lo, hi


def fit_calibrated_llr_threshold(
    scores_d: np.ndarray,
    labels_pm1: np.ndarray,
) -> float:
    """Fit calibrated log-odds intercept `hat_c` minimizing binary log-loss on `(A, T, V)` validation pairs."""
    d_arr = np.asarray(scores_d, dtype=np.float64).ravel()
    y_pm = np.asarray(labels_pm1, dtype=np.float64).ravel()
    if set(np.unique(y_pm)) - {-1.0, 1.0}:
        raise ValueError("labels_pm1 must take values in {-1.0, +1.0}")

    def _bce(c: float) -> float:
        return float(-np.mean(log_expit(y_pm * (d_arr + c))))

    res = minimize_scalar(_bce, bounds=(-3.0, 3.0), method="bounded")
    return float(res.x)


def paired_cluster_bootstrap_ci(
    group_values: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 812128,
) -> dict[str, float]:
    """Compute exact group mean, bootstrap standard error, and 95% percentile CI over candidate groups."""
    arr = np.asarray(group_values, dtype=np.float64).ravel()
    n_g = len(arr)
    rng = np.random.default_rng(int(seed))
    ix = rng.integers(0, n_g, size=(int(n_resamples), n_g))
    boots = arr[ix].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "se_boot": float(np.std(boots, ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }
