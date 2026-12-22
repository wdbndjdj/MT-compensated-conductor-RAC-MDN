"""RAC-MDN and Single-Stream MDN architectures supporting 5-D, 6-D, 7-D, and 8-D Cholesky heads.

Implements the dual-branch spectral-curvature and conductance-bypass mixture density
network (`RACMDN`) and matched single-stream convolutional baseline (`SingleStreamMDN`)
under unified V4 mathematical notation:
  - rho: electrical resistivity (Ohm*m)
  - varphi: AR(1) log-frequency error correlation in {0, 0.5, 0.8}
  - eta: relative complex impedance noise scale in [0.02, 0.05]
  - alpha (or alpha_E, alpha_W): basement ramp dip angle (deg)
  - hat_c: leakage-free calibrated candidate log-odds threshold

Supported geometric prior dimensions (`param_dim` in {5, 6, 7, 8}):
  - 5-D Flat Prism:           theta = [x0, t, w, h, log10_rho]                             (15 tril / comp)
  - 6-D Planar Dipping Ramp:  theta = [x0, t, w, h0, log10_rho, alpha]                     (21 tril / comp)
  - 7-D Hinged Listric Ramp:  theta = [x_hinge, t, w, h_hinge, log10_rho, a_E, a_W]        (28 tril / comp)
  - 8-D Two-Domain Listric:   theta = [x_hinge, t, w, h_hinge, lrho_E, lrho_W, a_E, a_W]   (36 tril / comp)

Exact manuscript parameter counts under default tier configurations:
  - 5-D (`K=3`, `9x9`, `6` ch, `52`/`44`-param 1x1 SSL pretraining head): SingleStreamMDN = 148,719; RACMDN = 198,339
  - 6-D (`K=8`, `9x10`, `12` ch): SingleStreamMDN = 286,168; RACMDN = 287,049
  - 7-D (`K=8`, `9x10`, `12` ch): SingleStreamMDN = 293,400; RACMDN = 293,625
  - 8-D (`K=8`, `9x10`, `12` ch): SingleStreamMDN = 309,872; RACMDN = 318,243

Note: Bounded-logit bijections (`encode_bounded_logit`, `decode_bounded_logit`), finite-difference
`slogdet` verification (`central_fd_log_abs_det_jac`), and Z2 reflection (`mirror_reflect_theta`)
operate cleanly in pure NumPy even when `torch` is not installed in the active Python environment.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - bare Python without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

LOGIT_SCALE_DEFAULT: float = 1.8
CHOLESKY_DIAG_FLOOR: float = 0.045

# Canonical prior parameter bounds (float64)
BOUNDS_5D_SYNTH = np.array(
    [
        [-2000.0, 2000.0],  # x0 (m)
        [300.0, 1000.0],    # t (m)
        [800.0, 3000.0],    # w (m)
        [400.0, 1600.0],    # h (m)
        [0.50, 1.70],       # log10(rho / 1 Ohm*m)
    ],
    dtype=np.float64,
)

BOUNDS_5D_FORGE = np.array(
    [
        [-1200.0, 400.0],
        [100.0, 450.0],
        [9600.0, 12400.0],
        [300.0, 1950.0],
        [0.30, 1.50],
    ],
    dtype=np.float64,
)

BOUNDS_6D_PLANAR = np.array(
    [
        [-1200.0, 1200.0],  # x0 (m)
        [80.0, 450.0],      # t (m)
        [9600.0, 12800.0],  # w (m)
        [300.0, 2600.0],    # h0 (m)
        [0.30, 1.50],       # log10(rho)
        [-25.0, 25.0],      # alpha (deg), E[alpha] = 0
    ],
    dtype=np.float64,
)

BOUNDS_6D_LOCAL6S = np.array(
    [
        [800.0, 3600.0],    # x0_local (m) in eastern footwall window
        [50.0, 420.0],      # t (m)
        [4200.0, 8000.0],   # w (m)
        [300.0, 1850.0],    # h_ref (m)
        [0.30, 1.75],       # log10(rho)
        [-28.0, 28.0],      # alpha (deg), E[alpha] = 0
    ],
    dtype=np.float64,
)

BOUNDS_7D_HINGE = np.array(
    [
        [-2000.0, 2000.0],   # x_hinge (m), symmetric around 0 m
        [50.0, 420.0],       # t (m)
        [10400.0, 13600.0],  # w (m), lateral span [x_hinge - w/2, x_hinge + w/2]
        [700.0, 2500.0],     # h_hinge (m)
        [0.30, 1.75],        # log10(rho)
        [-28.0, 28.0],       # alpha_E (deg), E[alpha_E] = 0
        [-28.0, 28.0],       # alpha_W (deg), E[alpha_W] = 0
    ],
    dtype=np.float64,
)

BOUNDS_8D_TWORHO = np.array(
    [
        [-2000.0, 2000.0],   # x_hinge (m), symmetric around 0 m
        [50.0, 420.0],       # t (m)
        [10400.0, 13600.0],  # w (m), lateral span [x_hinge - w/2, x_hinge + w/2]
        [700.0, 2500.0],     # h_hinge (m)
        [0.40, 1.85],        # log10(rho_E) on eastern footwall fan [2.51, 70.79] Ohm*m
        [0.15, 1.60],        # log10(rho_W) in western Milford graben [1.41, 39.81] Ohm*m
        [-28.0, 28.0],       # alpha_E (deg), E[alpha_E] = 0
        [-28.0, 28.0],       # alpha_W (deg), E[alpha_W] = 0
    ],
    dtype=np.float64,
)


def _require_torch(feature_name: str = "RACMDN neural layer operations") -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required for {feature_name}; install torch (see requirements.txt) to run neural checks."
        )


def encode_bounded_logit(
    theta: Any,
    bounds: np.ndarray,
    logit_scale: float = LOGIT_SCALE_DEFAULT,
) -> tuple[Any, Any]:
    """Bijectively map physical `theta` `(..., D)` into bounded-logit `y` and `log|det J|` (`float64`)."""
    b_np = np.asarray(bounds, dtype=np.float64)
    s = float(logit_scale)
    if TORCH_AVAILABLE:
        th = theta.to(torch.float64) if isinstance(theta, torch.Tensor) else torch.as_tensor(theta, dtype=torch.float64)
        if b_np.ndim != 2 or b_np.shape[1] != 2 or th.shape[-1] != b_np.shape[0]:
            raise ValueError(f"Incompatible theta shape {tuple(th.shape)} for bounds {b_np.shape}")
        dev = th.device
        lo = torch.as_tensor(b_np[:, 0], dtype=torch.float64, device=dev)
        span = torch.as_tensor(b_np[:, 1] - b_np[:, 0], dtype=torch.float64, device=dev)
        u = (th - lo) / span
        if not bool(((u > 0.0) & (u < 1.0)).all()):
            raise ValueError("Physical parameter vector falls outside open prior bounds.")
        y = torch.logit(u) / s
        log_abs_det_jac = -torch.log(s * span * u * (1.0 - u)).sum(dim=-1)
        return y, log_abs_det_jac

    th_np = np.asarray(theta, dtype=np.float64)
    if b_np.ndim != 2 or b_np.shape[1] != 2 or th_np.shape[-1] != b_np.shape[0]:
        raise ValueError(f"Incompatible theta shape {th_np.shape} for bounds {b_np.shape}")
    lo_np = b_np[:, 0]
    span_np = b_np[:, 1] - b_np[:, 0]
    u_np = (th_np - lo_np) / span_np
    if not bool(np.all((u_np > 0.0) & (u_np < 1.0))):
        raise ValueError("Physical parameter vector falls outside open prior bounds.")
    y_np = np.log(u_np / (1.0 - u_np)) / s
    log_abs_det_np = -np.sum(np.log(s * span_np * u_np * (1.0 - u_np)), axis=-1)
    return y_np, log_abs_det_np


def decode_bounded_logit(
    y: Any,
    bounds: np.ndarray,
    logit_scale: float = LOGIT_SCALE_DEFAULT,
) -> Any:
    """Inverse bounded-logit bijection from `y` `(..., D)` to physical `theta` (`float64`)."""
    b_np = np.asarray(bounds, dtype=np.float64)
    s = float(logit_scale)
    if TORCH_AVAILABLE:
        y64 = y.to(torch.float64) if isinstance(y, torch.Tensor) else torch.as_tensor(y, dtype=torch.float64)
        dev = y64.device
        lo = torch.as_tensor(b_np[:, 0], dtype=torch.float64, device=dev)
        span = torch.as_tensor(b_np[:, 1] - b_np[:, 0], dtype=torch.float64, device=dev)
        u = torch.sigmoid((s * y64).clamp(-500.0, 500.0))
        return lo + span * u

    y_np = np.asarray(y, dtype=np.float64)
    lo_np = b_np[:, 0]
    span_np = b_np[:, 1] - b_np[:, 0]
    u_np = 1.0 / (1.0 + np.exp(-np.clip(s * y_np, -500.0, 500.0)))
    return lo_np + span_np * u_np


def central_fd_log_abs_det_jac(
    theta_1d: np.ndarray,
    bounds: np.ndarray,
    logit_scale: float = LOGIT_SCALE_DEFAULT,
    rel_step: float = 1.0e-6,
) -> float:
    """Compute central finite-difference `slogdet(dy / dtheta)` for Jacobian verification."""
    th0 = np.asarray(theta_1d, dtype=np.float64).ravel()
    b_np = np.asarray(bounds, dtype=np.float64)
    dim = th0.shape[0]
    span = b_np[:, 1] - b_np[:, 0]
    jac = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        dist_bdry = min(float(th0[j] - b_np[j, 0]), float(b_np[j, 1] - th0[j]))
        h = min(float(rel_step * span[j]), 0.15 * dist_bdry)
        ej = np.zeros(dim, dtype=np.float64)
        ej[j] = h
        yp, _ = encode_bounded_logit(th0 + ej, b_np, logit_scale=logit_scale)
        ym, _ = encode_bounded_logit(th0 - ej, b_np, logit_scale=logit_scale)
        yp_np = yp.detach().cpu().numpy() if (TORCH_AVAILABLE and isinstance(yp, torch.Tensor)) else np.asarray(yp, dtype=np.float64)
        ym_np = ym.detach().cpu().numpy() if (TORCH_AVAILABLE and isinstance(ym, torch.Tensor)) else np.asarray(ym, dtype=np.float64)
        jac[:, j] = (yp_np - ym_np) / (2.0 * h)
    sign, logabsdet = np.linalg.slogdet(jac)
    if sign <= 0.0:
        raise RuntimeError(f"Non-positive Jacobian determinant sign: {sign}")
    return float(logabsdet)


def mirror_reflect_observation(
    x: Any,
    station_m: Any = None,
) -> tuple[Any, Any]:
    """Reflect profile `x -> -x` along the station axis (`dim=-1`)."""
    if TORCH_AVAILABLE and isinstance(x, torch.Tensor):
        x_ref = x.flip(-1)
        st_ref = None if station_m is None else -station_m.flip(-1)
        return x_ref, st_ref
    x_np = np.flip(np.asarray(x), axis=-1).copy()
    st_np = None if station_m is None else -np.flip(np.asarray(station_m), axis=-1).copy()
    return x_np, st_np


def mirror_reflect_theta(theta: Any) -> Any:
    """Exact Z2 lateral reflection action in physical or bounded-logit coordinates for 5-D, 6-D, 7-D, and 8-D.

    - 5-D: (x0, t, w, h, log10_rho) -> (-x0, t, w, h, log10_rho)
    - 6-D: (x0, t, w, h0, log10_rho, alpha) -> (-x0, t, w, h0, log10_rho, -alpha)
    - 7-D: (x_hinge, t, w, h_hinge, log10_rho, alpha_E, alpha_W)
           -> (-x_hinge, t, w, h_hinge, log10_rho, -alpha_W, -alpha_E)
    - 8-D: (x_hinge, t, w, h_hinge, log10_rho_E, log10_rho_W, alpha_E, alpha_W)
           -> (-x_hinge, t, w, h_hinge, log10_rho_W, log10_rho_E, -alpha_W, -alpha_E)
    """
    is_torch = bool(TORCH_AVAILABLE and isinstance(theta, torch.Tensor))
    arr = theta.clone() if is_torch else np.array(theta, dtype=np.float64, copy=True)
    dim = arr.shape[-1]
    if dim == 5:
        arr[..., 0] = -arr[..., 0]
        return arr
    if dim == 6:
        arr[..., 0] = -arr[..., 0]
        arr[..., 5] = -arr[..., 5]
        return arr
    if dim == 7:
        arr[..., 0] = -arr[..., 0]
        ae = arr[..., 5].clone() if is_torch else arr[..., 5].copy()
        aw = arr[..., 6].clone() if is_torch else arr[..., 6].copy()
        arr[..., 5] = -aw
        arr[..., 6] = -ae
        return arr
    if dim == 8:
        arr[..., 0] = -arr[..., 0]
        re_val = arr[..., 4].clone() if is_torch else arr[..., 4].copy()
        rw_val = arr[..., 5].clone() if is_torch else arr[..., 5].copy()
        ae = arr[..., 6].clone() if is_torch else arr[..., 6].copy()
        aw = arr[..., 7].clone() if is_torch else arr[..., 7].copy()
        arr[..., 4] = rw_val
        arr[..., 5] = re_val
        arr[..., 6] = -aw
        arr[..., 7] = -ae
        return arr
    raise ValueError(f"mirror_reflect_theta supports param_dim in (5, 6, 7, 8), got {dim}")


if TORCH_AVAILABLE:

    def mdn_log_density(
        mdn_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Exact D-dimensional full-covariance Cholesky Gaussian mixture log-density in `y`-space (`float64`)."""
        w_log, mu, chol_l = mdn_out
        dim = mu.shape[-1]
        w64 = torch.log_softmax(w_log.to(torch.float64), dim=1)
        mu64 = mu.to(torch.float64)
        l64 = torch.tril(chol_l.to(torch.float64))
        y64 = y.to(torch.float64)
        diff = (y64[:, None, :] - mu64).unsqueeze(-1)
        sol = torch.linalg.solve_triangular(l64, diff, upper=False)
        quad = 0.5 * sol.square().sum(dim=(-1, -2))
        log_det = l64.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        norm_const = 0.5 * float(dim) * math.log(2.0 * math.pi)
        return torch.logsumexp(w64 - quad - log_det - norm_const, dim=1)


    def _apply_7d_inverse_dip_rotation_to_cholesky(
        mu_tilde: torch.Tensor,
        l_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map rotated `(y_tilde_5, y_tilde_6) = ((y5 - y6)/sqrt(2), (y5 + y6)/sqrt(2))` back to `(y5, y6)`."""
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        m5 = (mu_tilde[..., 5] + mu_tilde[..., 6]) * inv_sqrt2
        m6 = (-mu_tilde[..., 5] + mu_tilde[..., 6]) * inv_sqrt2
        mu = torch.cat([mu_tilde[..., :5], m5.unsqueeze(-1), m6.unsqueeze(-1)], dim=-1)

        r5 = (l_tilde[..., 5, :] + l_tilde[..., 6, :]) * inv_sqrt2
        r6 = (-l_tilde[..., 5, :] + l_tilde[..., 6, :]) * inv_sqrt2

        b00 = r5[..., 5]
        b01 = r5[..., 6]
        b10 = r6[..., 5]
        b11 = r6[..., 6]

        rad = torch.sqrt(b00.square() + b01.square() + 1.0e-30)
        c = b00 / rad
        s = -b01 / rad

        l55 = rad
        l65 = b10 * c - b11 * s
        l66_raw = b10 * s + b11 * c
        sign_66 = torch.where(l66_raw >= 0.0, torch.ones_like(l66_raw), -torch.ones_like(l66_raw))
        l66 = l66_raw * sign_66

        l_out = l_tilde.clone()
        l_out[..., 5, :5] = r5[..., :5]
        l_out[..., 6, :5] = r6[..., :5]
        l_out[..., 5, 5] = l55
        l_out[..., 5, 6] = 0.0
        l_out[..., 6, 5] = l65
        l_out[..., 6, 6] = l66
        return mu, l_out


    def _parity_tril_indices(signs: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Partition strict lower-triangular `(r > c)` entries into odd (`s_r * s_c == -1`) and even (`+1`) sets."""
        dim = len(signs)
        odd_r, odd_c, even_r, even_c = [], [], [], []
        for r in range(1, dim):
            for c in range(r):
                if signs[r] * signs[c] < 0:
                    odd_r.append(r)
                    odd_c.append(c)
                else:
                    even_r.append(r)
                    even_c.append(c)
        return (
            torch.tensor(odd_r, dtype=torch.long),
            torch.tensor(odd_c, dtype=torch.long),
            torch.tensor(even_r, dtype=torch.long),
            torch.tensor(even_c, dtype=torch.long),
        )


    class NormFreeResBlock2d(nn.Module):
        """Scaled norm-free 2-D residual block preserving physical impedance amplitude cues."""

        def __init__(
            self,
            channels: int,
            kernel_size: tuple[int, int] = (3, 3),
            padding: tuple[int, int] = (1, 1),
            init_scale: float = 0.25,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding)
            self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.conv1(x))
            h = self.conv2(h)
            return F.silu(x + self.res_scale * h)


    class SingleStreamMDN(nn.Module):
        """Single-stream convolutional MDN baseline supporting 5-D, 6-D, 7-D, and 8-D full-Cholesky heads."""

        def __init__(
            self,
            param_dim: int = 5,
            k_components: int | None = None,
            in_channels: int | None = None,
            n_freq: int = 9,
            n_stations: int | None = None,
            hidden_dim: int | None = None,
            head_dim: int | None = None,
            dropout: float = 0.08,
        ) -> None:
            super().__init__()
            if param_dim not in (5, 6, 7, 8):
                raise ValueError(f"param_dim must be 5, 6, 7, or 8; got {param_dim}")
            self.param_dim = int(param_dim)
            self.k_components = int(k_components if k_components is not None else (3 if param_dim == 5 else 8))
            self.in_channels = int((6 if param_dim == 5 else 12) if in_channels is None else in_channels)
            self.n_freq = int(n_freq)
            self.n_stations = int((9 if param_dim == 5 else 10) if n_stations is None else n_stations)
            h_dim = int((128 if param_dim == 5 else 160) if hidden_dim is None else hidden_dim)
            hd_dim = int((96 if param_dim == 5 else (128 if param_dim == 8 else 112)) if head_dim is None else head_dim)
            self.n_tril = self.param_dim * (self.param_dim - 1) // 2
            self.per_comp = 1 + 2 * self.param_dim + self.n_tril  # 21 (5D), 28 (6D), 36 (7D), 45 (8D)

            tril_ij = torch.tril_indices(self.param_dim, self.param_dim, offset=-1)
            self.register_buffer("_tril_r", tril_ij[0].clone(), persistent=False)
            self.register_buffer("_tril_c", tril_ij[1].clone(), persistent=False)
            self.register_buffer("lf_grid", torch.linspace(-1.0, 1.0, self.n_freq), persistent=False)
            self.register_buffer("default_st_grid", torch.linspace(-1.0, 1.0, self.n_stations), persistent=False)

            stem_in = self.in_channels + 3  # obs + 2 coord grids + 1 mask
            c_mid = 16 if param_dim == 5 else 24
            c_out = 12 if param_dim == 5 else 16
            self.enc = nn.Sequential(
                nn.Conv2d(stem_in, c_mid, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(c_mid, c_out, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            if self.param_dim == 5:
                # 52-param auxiliary 1x1 masked-impedance reconstruction head retained from S3/S13 SSL pretraining
                self.rec = nn.Conv2d(c_out, 4, kernel_size=1)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(c_out * self.n_freq * self.n_stations, h_dim),
                nn.LayerNorm(h_dim),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(h_dim, hd_dim),
                nn.SiLU(),
                nn.Linear(hd_dim, self.k_components * self.per_comp),
            )

        def _coord_grid(self, bsz: int, station_m: torch.Tensor | None, device: torch.device) -> torch.Tensor:
            if station_m is None:
                sx = self.default_st_grid.to(device=device)[None, :].expand(bsz, -1)
            else:
                st = station_m.to(device=device, dtype=torch.float32)
                if st.ndim == 1:
                    st = st.unsqueeze(0).expand(bsz, -1)
                sx = st / 6000.0
            gf = self.lf_grid.to(device=device)[None, None, :, None].expand(bsz, 1, self.n_freq, self.n_stations)
            gx = sx[:, None, None, :].expand(bsz, 1, self.n_freq, self.n_stations)
            return torch.cat([gf, gx], dim=1)

        def forward(
            self,
            x: torch.Tensor,
            station_m: torch.Tensor | None = None,
            mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz = x.shape[0]
            m = torch.zeros_like(x[:, :1]) if mask is None else mask
            grid = self._coord_grid(bsz, station_m, x.device)
            inp = torch.cat([x[:, :4] * (1.0 - m), x[:, 4:], grid, m], dim=1)
            raw = self.head(self.enc(inp)).view(bsz, self.k_components, self.per_comp)
            d = self.param_dim
            w_log = raw[:, :, 0].log_softmax(dim=1)
            mu = raw[:, :, 1 : 1 + d]
            chol_l = torch.diag_embed(F.softplus(raw[:, :, 1 + d : 1 + 2 * d]) + CHOLESKY_DIAG_FLOOR)
            chol_l[:, :, self._tril_r, self._tril_c] = raw[:, :, 1 + 2 * d :]
            return w_log, mu, chol_l


    class RACMDN(nn.Module):
        """Dual-branch Spectral-Curvature and Conductance-Bypass MDN (5-D, 6-D, 7-D, and 8-D Cholesky heads).

        Combines:
          1. Spatial Conv-Res Branch on raw impedance & uncertainty channels;
          2. 19-channel Spectral-Curvature Branch (1st difference, tridiagonal 2nd difference,
             5-point 4th-order biharmonic stencil, and cross-station lateral anomaly) gated by
             an observation-only cross-station coherence estimator;
          3. Trunk LayerNorm(112) + unnormalized linear/conv Conductance Bypass;
          4. Full-covariance D x D Cholesky mixture head (`15`, `21`, `28`, or `36` lower-triangular
             entries per component for `D = 5, 6, 7, 8`) with exact Z2 reflection equivariance for 5-D..7-D
             and unrestricted asymmetric two-domain Cholesky head for 8-D (`Plan B3`).
        """

        def __init__(
            self,
            param_dim: int = 5,
            k_components: int | None = None,
            in_channels: int | None = None,
            n_freq: int = 9,
            n_stations: int | None = None,
            equivariant_flip: bool | None = None,
            stem_channels: int | None = None,
            spatial_out_channels: int | None = None,
            trunk_dim: int = 112,
            head_dim: int | None = None,
            dropout: float = 0.08,
        ) -> None:
            super().__init__()
            if param_dim not in (5, 6, 7, 8):
                raise ValueError(f"param_dim must be 5, 6, 7, or 8; got {param_dim}")
            self.param_dim = int(param_dim)
            self.k_components = int(k_components if k_components is not None else (3 if param_dim == 5 else 8))
            self.in_channels = int((6 if param_dim == 5 else 12) if in_channels is None else in_channels)
            self.n_freq = int(n_freq)
            self.n_stations = int((9 if param_dim == 5 else 10) if n_stations is None else n_stations)
            # In 8-D Plan B3, eastern [0.40, 1.85] and western [0.15, 1.60] resistivity priors are distinct
            self.equivariant_flip = bool((param_dim != 8) if equivariant_flip is None else (equivariant_flip and param_dim != 8))
            self.trunk_dim = int(trunk_dim)
            default_hd = 96 if param_dim == 5 else (128 if param_dim == 8 else 112)
            self.head_dim = int(default_hd if head_dim is None else head_dim)

            self.register_buffer("lf_grid", torch.linspace(-1.0, 1.0, self.n_freq), persistent=False)
            self.register_buffer("default_st_grid", torch.linspace(-1.0, 1.0, self.n_stations), persistent=False)

            if self.param_dim == 5:
                signs = [-1, 1, 1, 1, 1]
            elif self.param_dim == 6:
                signs = [-1, 1, 1, 1, 1, -1]
            elif self.param_dim == 7:
                signs = [-1, 1, 1, 1, 1, 1, -1]
            else:
                signs = [-1, 1, 1, 1, 1, 1, -1, -1]

            odd_mu_idx = [i for i, s in enumerate(signs) if s < 0]
            even_mu_idx = [i for i, s in enumerate(signs) if s > 0]
            self.register_buffer("_odd_mu_idx", torch.tensor(odd_mu_idx, dtype=torch.long), persistent=False)
            self.register_buffer("_even_mu_idx", torch.tensor(even_mu_idx, dtype=torch.long), persistent=False)

            odd_r, odd_c, even_r, even_c = _parity_tril_indices(signs)
            self.register_buffer("_odd_r", odd_r, persistent=False)
            self.register_buffer("_odd_c", odd_c, persistent=False)
            self.register_buffer("_even_r", even_r, persistent=False)
            self.register_buffer("_even_c", even_c, persistent=False)

            tril_ij = torch.tril_indices(self.param_dim, self.param_dim, offset=-1)
            self.register_buffer("_tril_r", tril_ij[0].clone(), persistent=False)
            self.register_buffer("_tril_c", tril_ij[1].clone(), persistent=False)

            raw_ch = self.in_channels + 3
            default_stem = 20 if param_dim == 5 else (28 if param_dim == 8 else 24)
            default_spat = 10 if param_dim == 5 else (14 if param_dim == 8 else 12)
            c_mid = int(default_stem if stem_channels is None else stem_channels)
            c_out = int(default_spat if spatial_out_channels is None else spatial_out_channels)

            # Branch 1: Spatial Conv-Res Branch
            self.b1_stem = nn.Conv2d(raw_ch, c_mid, kernel_size=3, padding=1)
            self.b1_res1 = NormFreeResBlock2d(c_mid, kernel_size=(3, 3), padding=(1, 1))
            self.b1_res2 = NormFreeResBlock2d(c_mid, kernel_size=(3, 3), padding=(1, 1))
            self.b1_out = nn.Conv2d(c_mid, c_out, kernel_size=1)

            # Branch 2: 19-ch Spectral-Curvature Branch (4 d1 + 4 d2 + 4 d4 + 4 lat + 2 grid + 1 mask = 19)
            self.b2_stem = nn.Conv2d(19, c_mid, kernel_size=(3, 1), padding=(1, 0))
            self.b2_freq_res = NormFreeResBlock2d(c_mid, kernel_size=(3, 1), padding=(1, 0))
            self.b2_joint_res = NormFreeResBlock2d(c_mid, kernel_size=(3, 3), padding=(1, 1))
            self.b2_out = nn.Conv2d(c_mid, c_out, kernel_size=1)

            self.coherence_gate = nn.Sequential(
                nn.Linear(4, 16),
                nn.SiLU(),
                nn.Linear(16, 2 * c_out),
            )
            nn.init.zeros_(self.coherence_gate[-1].weight)
            nn.init.zeros_(self.coherence_gate[-1].bias)
            self.fuse_conv = nn.Conv2d(2 * c_out, c_out, kernel_size=1)
            if self.param_dim == 5:
                # 44-param auxiliary 1x1 masked-impedance reconstruction head (810-D 10x9x9 fused map, 198,339 total params)
                self.rec = nn.Conv2d(c_out, 4, kernel_size=1)

            # Trunk LayerNorm(112) + Conductance Bypass
            self.trunk_proj = nn.Linear(c_out * self.n_freq * self.n_stations, self.trunk_dim)
            self.trunk_norm = nn.LayerNorm(self.trunk_dim)

            skip_ch = 4 if self.in_channels == 6 else 6
            self.conductance_bypass_conv = nn.Conv2d(raw_ch, skip_ch, kernel_size=3, padding=1)
            self.conductance_bypass_proj = nn.Linear(skip_ch * self.n_freq * self.n_stations, self.trunk_dim)
            self.conductance_bypass_scale = nn.Parameter(torch.tensor(1.0))
            nn.init.xavier_uniform_(self.conductance_bypass_proj.weight, gain=0.25)
            nn.init.zeros_(self.conductance_bypass_proj.bias)

            self.drop = nn.Dropout(float(dropout))

            self.n_odd_mu = len(odd_mu_idx)
            self.n_even_mu = len(even_mu_idx)
            self.n_odd_tril = int(odd_r.numel())
            self.n_even_tril = int(even_r.numel())
            self.n_even_total = 1 + self.n_even_mu + self.param_dim + self.n_even_tril
            self.n_odd_total = self.n_odd_mu + self.n_odd_tril
            self.per_comp = self.n_even_total + self.n_odd_total

            if self.equivariant_flip:
                self.odd_energy_proj = nn.Linear(self.trunk_dim, self.trunk_dim)
                nn.init.xavier_uniform_(self.odd_energy_proj.weight, gain=0.10)
                nn.init.zeros_(self.odd_energy_proj.bias)

                self.head_even_fc1 = nn.Linear(self.trunk_dim, self.head_dim)
                self.head_even_fc2 = nn.Linear(self.head_dim, self.k_components * self.n_even_total)

                odd_hidden = 64 if self.param_dim == 5 else 72
                self.head_odd_fc1 = nn.Linear(self.trunk_dim, odd_hidden, bias=False)
                self.head_odd_gate = nn.Linear(self.head_dim, odd_hidden, bias=True)
                self.head_odd_fc2 = nn.Linear(odd_hidden, self.k_components * self.n_odd_total, bias=False)
                nn.init.xavier_uniform_(self.head_odd_fc2.weight, gain=0.25)
            else:
                self.head_fc1 = nn.Linear(self.trunk_dim, self.head_dim)
                self.head_fc2 = nn.Linear(self.head_dim, self.k_components * self.per_comp)

        def _coord_grid(self, st_batch: torch.Tensor) -> torch.Tensor:
            bsz = st_batch.shape[0]
            gf = self.lf_grid.to(device=st_batch.device)[None, None, :, None].expand(bsz, 1, self.n_freq, self.n_stations)
            gx = st_batch[:, None, None, :].expand(bsz, 1, self.n_freq, self.n_stations)
            return torch.cat([gf, gx], dim=1)

        def _standardized_response(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            if self.in_channels == 6:
                sig_rel = (x[:, 4:6] * (1.0 / 80.0) + 0.035).clamp(min=1.0e-3)
                z_anom = torch.cat([x[:, 0:2] * 0.2, x[:, 2:4] * 0.125], dim=1) * (1.0 - m)
            else:
                sig_rel = (x[:, 4:6] * 0.05 + 0.05).clamp(min=0.012)
                z_anom = torch.cat([x[:, 0:2] / 1.5, x[:, 2:4] / 2.5], dim=1) * (1.0 - m)
            sig_4 = torch.cat([sig_rel, sig_rel], dim=1)
            return (z_anom / sig_4).clamp(-45.0, 45.0)

        @staticmethod
        def _spectral_curvature_stencils(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            u_s = u * 0.16
            u_pad = torch.cat([u_s[:, :, :1, :], u_s, u_s[:, :, -1:, :]], dim=2)
            d1_u = (u_pad[:, :, 2:, :] - u_pad[:, :, :-2, :]) * (1.0 / math.sqrt(2.0))
            raw_d2 = 2.0 * u_s - (u_pad[:, :, :-2, :] + u_pad[:, :, 2:, :])
            d2_u = raw_d2 * (1.0 / math.sqrt(6.0))
            d2_pad = torch.cat([raw_d2[:, :, :1, :], raw_d2, raw_d2[:, :, -1:, :]], dim=2)
            d4_u = (2.0 * raw_d2 - (d2_pad[:, :, :-2, :] + d2_pad[:, :, 2:, :])) * (1.0 / math.sqrt(70.0))
            lat_u = u_s - u_s.mean(dim=3, keepdim=True)
            return d1_u, d2_u, d4_u, lat_u

        @staticmethod
        def _coherence_cues(u: torch.Tensor) -> torch.Tensor:
            """Flip-symmetric 2nd-order cross-station coherence cues `(B, 4)`."""
            w_st = (2.0 * u[:, :, :, 1:-1] - (u[:, :, :, :-2] + u[:, :, :, 2:])) * (1.0 / math.sqrt(6.0))
            n_int = w_st.shape[-1]

            def _sym_sum(v: torch.Tensor) -> torch.Tensor:
                acc = torch.zeros_like(v[:, 0])
                half = n_int // 2
                for j in range(half):
                    acc = acc + (v[:, j] + v[:, n_int - 1 - j])
                if n_int % 2 == 1:
                    acc = acc + v[:, half]
                return acc

            num_r1 = _sym_sum((w_st[:, :, :-1, :] * w_st[:, :, 1:, :]).sum(dim=(1, 2)))
            den_r1 = _sym_sum(0.5 * (w_st[:, :, :-1, :].square().sum(dim=(1, 2)) + w_st[:, :, 1:, :].square().sum(dim=(1, 2)))) + 1.0e-5
            r1_hat = (num_r1 / den_r1).clamp(-0.99, 0.99)

            num_r2 = _sym_sum((w_st[:, :, :-2, :] * w_st[:, :, 2:, :]).sum(dim=(1, 2)))
            den_r2 = _sym_sum(0.5 * (w_st[:, :, :-2, :].square().sum(dim=(1, 2)) + w_st[:, :, 2:, :].square().sum(dim=(1, 2)))) + 1.0e-5
            r2_hat = (num_r2 / den_r2).clamp(-0.99, 0.99)

            curv_f = (2.0 * w_st[:, :, 1:-1, :] - (w_st[:, :, :-2, :] + w_st[:, :, 2:, :])) * (1.0 / math.sqrt(6.0))
            curv_e = _sym_sum(curv_f.square().mean(dim=(1, 2))) / float(max(n_int, 1))
            base_e = _sym_sum(w_st[:, :, 1:-1, :].square().mean(dim=(1, 2))) / float(max(n_int, 1)) + 1.0e-5
            rough_ex = (curv_e / base_e).clamp(0.0, 4.0) - 1.0
            log_e = torch.log1p(base_e) - math.log(2.0)
            return torch.stack([r1_hat, r2_hat, rough_ex, log_e], dim=-1)

        def _encode_trunk(self, x: torch.Tensor, grid: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            raw_in = torch.cat([x[:, :4] * (1.0 - m), x[:, 4:], grid, m], dim=1)
            h1 = F.silu(self.b1_stem(raw_in))
            h1 = self.b1_res1(h1)
            h1 = self.b1_res2(h1)
            h1 = F.silu(self.b1_out(h1))

            u = self._standardized_response(x, m)
            d1_u, d2_u, d4_u, lat_u = self._spectral_curvature_stencils(u)
            diff_in = torch.cat([d1_u, d2_u, d4_u, lat_u, grid, m], dim=1)

            h2 = F.silu(self.b2_stem(diff_in))
            h2 = self.b2_freq_res(h2)
            h2 = self.b2_joint_res(h2)
            h2 = F.silu(self.b2_out(h2))

            g1_raw, g2_raw = self.coherence_gate(self._coherence_cues(u)).chunk(2, dim=-1)
            g1 = (1.0 + 0.5 * torch.tanh(g1_raw)).unsqueeze(-1).unsqueeze(-1)
            g2 = (1.0 + 0.5 * torch.tanh(g2_raw)).unsqueeze(-1).unsqueeze(-1)

            h_fused = F.silu(self.fuse_conv(torch.cat([g1 * h1, g2 * h2], dim=1))) + 0.5 * (g1 * h1 + g2 * h2)
            z_norm = F.silu(self.trunk_norm(self.trunk_proj(h_fused.contiguous().flatten(1))))
            bypass = self.conductance_bypass_proj(self.conductance_bypass_conv(raw_in).contiguous().flatten(1))
            return z_norm + self.conductance_bypass_scale * bypass

        def forward(
            self,
            x: torch.Tensor,
            station_m: torch.Tensor | None = None,
            mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz = x.shape[0]
            if station_m is None:
                st_pos = self.default_st_grid.to(device=x.device)[None, :].expand(bsz, -1)
            else:
                st_in = station_m.to(device=x.device, dtype=torch.float32)
                st_pos = (st_in.unsqueeze(0).expand(bsz, -1) if st_in.ndim == 1 else st_in) / 6000.0
            m_pos = torch.zeros_like(x[:, :1]) if mask is None else mask

            if not self.equivariant_flip:
                z = self._encode_trunk(x, self._coord_grid(st_pos), m_pos)
                raw = self.head_fc2(F.silu(self.head_fc1(self.drop(z)))).view(bsz, self.k_components, self.per_comp)
                d = self.param_dim
                w_log = raw[:, :, 0].log_softmax(dim=1)
                mu = raw[:, :, 1 : 1 + d]
                chol_l = torch.diag_embed(F.softplus(raw[:, :, 1 + d : 1 + 2 * d]) + CHOLESKY_DIAG_FLOOR)
                chol_l[:, :, self._tril_r, self._tril_c] = raw[:, :, 1 + 2 * d :]
                return w_log, mu, chol_l

            # Exact Z2 station-reflection equivariant pass
            x_both = torch.cat([x, x.flip(-1)], dim=0)
            st_both = torch.cat([st_pos, -st_pos.flip(-1)], dim=0)
            m_both = torch.cat([m_pos, m_pos.flip(-1)], dim=0)
            f_both = self._encode_trunk(x_both, self._coord_grid(st_both), m_both)

            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            f_even = (f_both[:bsz] + f_both[bsz:]) * inv_sqrt2
            f_odd = (f_both[:bsz] - f_both[bsz:]) * inv_sqrt2

            odd_mag = torch.sqrt(f_odd.square() + 1.0e-4) - 1.0e-2
            h_even = F.silu(self.head_even_fc1(self.drop(f_even + self.odd_energy_proj(odd_mag))))
            out_even = self.head_even_fc2(h_even).view(bsz, self.k_components, self.n_even_total)

            h_odd = self.head_odd_fc1(f_odd) * (2.0 * torch.sigmoid(self.head_odd_gate(h_even)))
            out_odd = self.head_odd_fc2(h_odd).view(bsz, self.k_components, self.n_odd_total)

            d = self.param_dim
            w_log = out_even[:, :, 0].log_softmax(dim=1)

            mu_tilde = x.new_zeros((bsz, self.k_components, d))
            mu_tilde[:, :, self._even_mu_idx] = out_even[:, :, 1 : 1 + self.n_even_mu]
            mu_tilde[:, :, self._odd_mu_idx] = out_odd[:, :, : self.n_odd_mu]

            diag_start = 1 + self.n_even_mu
            diag_end = diag_start + d
            l_tilde = torch.diag_embed(F.softplus(out_even[:, :, diag_start:diag_end]) + CHOLESKY_DIAG_FLOOR)
            l_tilde[:, :, self._even_r, self._even_c] = out_even[:, :, diag_end:]
            l_tilde[:, :, self._odd_r, self._odd_c] = out_odd[:, :, self.n_odd_mu :]

            if d == 7:
                mu, chol_l = _apply_7d_inverse_dip_rotation_to_cholesky(mu_tilde, l_tilde)
                return w_log, mu, chol_l
            return w_log, mu_tilde, l_tilde


    @torch.no_grad()
    def sample_mdn_posterior(
        models: Sequence[nn.Module],
        x: torch.Tensor,
        bounds: np.ndarray,
        draws_per_member: int = 1000,
        station_m: torch.Tensor | None = None,
        logit_scale: float = LOGIT_SCALE_DEFAULT,
        seed: int = 20261221,
    ) -> np.ndarray:
        """Sample `(B, len(models) * draws_per_member, D)` physical posterior draws across an ensemble."""
        bsz = x.shape[0]
        dim = np.asarray(bounds).shape[0]
        gen = torch.Generator(device=x.device).manual_seed(int(seed))
        member_draws = []
        for model in models:
            model.eval()
            w_log, mu, chol_l = model(x, station_m=station_m)
            probs = torch.softmax(w_log.to(torch.float64), dim=1)
            comp_idx = torch.multinomial(probs, num_samples=draws_per_member, replacement=True, generator=gen)
            b_ix = torch.arange(bsz, device=x.device)[:, None].expand(bsz, draws_per_member)
            mu_sel = mu.to(torch.float64)[b_ix, comp_idx]
            l_sel = torch.tril(chol_l.to(torch.float64))[b_ix, comp_idx]
            eps = torch.randn((bsz, draws_per_member, dim, 1), dtype=torch.float64, device=x.device, generator=gen)
            y_draws = mu_sel + torch.matmul(l_sel, eps).squeeze(-1)
            th_draws = decode_bounded_logit(y_draws, bounds, logit_scale=logit_scale)
            member_draws.append(th_draws.cpu().numpy())
        return np.concatenate(member_draws, axis=1)


    @torch.no_grad()
    def score_candidate_pair(
        models: Sequence[nn.Module],
        x: torch.Tensor,
        theta_a: np.ndarray | torch.Tensor,
        theta_b: np.ndarray | torch.Tensor,
        bounds: np.ndarray,
        station_m: torch.Tensor | None = None,
        logit_scale: float = LOGIT_SCALE_DEFAULT,
    ) -> np.ndarray:
        """Compute ensemble log-density ratio `D = ln q(theta_B | Z) - ln q(theta_A | Z)` with exact swap antisymmetry."""
        ya, lja = encode_bounded_logit(theta_a, bounds, logit_scale=logit_scale)
        yb, ljb = encode_bounded_logit(theta_b, bounds, logit_scale=logit_scale)
        ya_d = ya.to(device=x.device)
        yb_d = yb.to(device=x.device)
        lja_d = lja.to(device=x.device)
        ljb_d = ljb.to(device=x.device)

        lp_a_list, lp_b_list = [], []
        for model in models:
            model.eval()
            out = model(x, station_m=station_m)
            lp_a_list.append(mdn_log_density(out, ya_d) + lja_d)
            lp_b_list.append(mdn_log_density(out, yb_d) + ljb_d)

        log_ens_a = torch.logsumexp(torch.stack(lp_a_list, dim=0), dim=0) - math.log(len(models))
        log_ens_b = torch.logsumexp(torch.stack(lp_b_list, dim=0), dim=0) - math.log(len(models))
        return (log_ens_b - log_ens_a).cpu().numpy()

else:  # pragma: no cover - bare Python without PyTorch

    class NormFreeResBlock2d:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch("NormFreeResBlock2d")


    class SingleStreamMDN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch("SingleStreamMDN")


    class RACMDN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch("RACMDN")


    def mdn_log_density(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        _require_torch("mdn_log_density")


    def sample_mdn_posterior(*args: Any, **kwargs: Any) -> np.ndarray:  # type: ignore[misc]
        _require_torch("sample_mdn_posterior")
        raise AssertionError("unreachable")


    def score_candidate_pair(*args: Any, **kwargs: Any) -> np.ndarray:  # type: ignore[misc]
        _require_torch("score_candidate_pair")
        raise AssertionError("unreachable")
