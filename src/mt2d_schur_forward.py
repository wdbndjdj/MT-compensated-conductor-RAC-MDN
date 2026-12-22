"""2-D Magnetotelluric Finite-Volume / Nodal-Schur Forward Operator and Q-Conserved Pair Builder.

Self-contained CPU (`scipy.sparse.linalg.spsolve`) and batched PyTorch / NumPy (`NodalSchurPlan2D`)
solver for 2-D transverse electric (TE, `Z_yx = E_y / H_x`) and anisotropic Backus transverse
magnetic (TM, `-Z_xy = -E_x / H_y`) impedances under `exp(+i * omega * t)` time dependence
(+45 deg homogeneous half-space phase in both modes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - bare Python without PyTorch
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

MU_0: float = 4.0e-7 * math.pi


@dataclass(frozen=True)
class TensorMesh2D:
    """2-D Cartesian tensor mesh `(x_nodes, z_nodes)` with `z = 0` at the Earth-air interface."""

    x_nodes: np.ndarray
    z_nodes: np.ndarray
    hx: np.ndarray
    hz: np.ndarray
    x_centers: np.ndarray
    z_centers: np.ndarray
    iz_surface: int  # index of z_nodes == 0.0


def build_nested_mt2d_mesh(refinement_m: int = 1, padding_cells: int = 16) -> TensorMesh2D:
    """Construct nested 2-D MT tensor mesh for refinement factor `m in {1, 2, 4, 8}` (`14,448` cells at `m=1`)."""
    m = int(refinement_m)
    if m not in (1, 2, 4, 8):
        raise ValueError(f"Mesh refinement factor m must be in {{1, 2, 4, 8}}; got {m}")
    dh = 200.0 / m
    pad_x = 200.0 * (1.45 ** np.arange(1, padding_cells + 1))
    hx = np.r_[pad_x[::-1], np.full(int(round(16000.0 / dh)), dh), pad_x]

    deep_z = 200.0 * (1.45 ** np.arange(1, padding_cells + 1))
    shallow_z = np.r_[
        np.full(10 * m, 10.0 / m),
        np.full(16 * m, 25.0 / m),
        np.full(20 * m, 50.0 / m),
        np.full(15 * m, 100.0 / m),
        np.full(15 * m, 200.0 / m),
    ]
    earth_hz = np.r_[deep_z[::-1], shallow_z[::-1]]
    air_hz = np.r_[
        np.full(10 * m, 10.0 / m),
        np.full(19 * m, 100.0 / m),
        200.0 * (1.45 ** np.arange(1, 9)),
    ]
    hz = np.r_[earth_hz, air_hz]

    x_nodes = np.r_[0.0, np.cumsum(hx)] - 0.5 * float(np.sum(hx))
    z_nodes = np.r_[0.0, np.cumsum(hz)] - float(np.sum(earth_hz))
    iz_surf = int(len(earth_hz))
    z_nodes[iz_surf] = 0.0
    xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    zc = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    return TensorMesh2D(
        x_nodes=x_nodes,
        z_nodes=z_nodes,
        hx=hx,
        hz=hz,
        x_centers=xc,
        z_centers=zc,
        iz_surface=iz_surf,
    )


def analytical_1d_layered_mt_impedance(
    freq_hz: np.ndarray,
    thicknesses_m: Sequence[float] | np.ndarray,
    resistivities_ohmm: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Exact 1-D Wait recursive MT surface impedance `Z(f)` (`+45 deg` half-space phase, `exp(+i*omega*t)`)."""
    f = np.asarray(freq_hz, dtype=np.float64)
    omega = 2.0 * math.pi * f
    rho = np.asarray(resistivities_ohmm, dtype=np.float64).ravel()
    h = np.asarray(thicknesses_m, dtype=np.float64).ravel()
    if len(rho) != len(h) + 1:
        raise ValueError("len(resistivities_ohmm) must equal len(thicknesses_m) + 1")

    z_imp = np.sqrt(1j * omega * MU_0 * rho[-1])
    for j in range(len(h) - 1, -1, -1):
        gamma_j = np.sqrt(1j * omega * MU_0 / rho[j])
        z0_j = np.sqrt(1j * omega * MU_0 * rho[j])
        tanh_term = np.tanh(gamma_j * h[j])
        z_imp = z0_j * (z_imp + z0_j * tanh_term) / (z0_j + z_imp * tanh_term)
    return z_imp


def excess_conductance_q(theta_5d: np.ndarray, rho_host_ohmm: float = 100.0) -> tuple[float, float]:
    """Return vertical excess conductance `G` (S) and cross-sectional excess conductance `Q = w * G` (S*m)."""
    _, _, w, h, log10_rho = np.asarray(theta_5d, dtype=np.float64).ravel()
    sig_0 = 1.0 / float(rho_host_ohmm)
    sig_c = 10.0 ** (-log10_rho)
    g_vert = float(h * (sig_c - sig_0))
    return g_vert, float(w * g_vert)


def construct_q_conserved_5arm_family(
    theta_a: np.ndarray,
    *,
    db_shift_m: float,
    s_top_shift_m: float,
    e_width_frac: float,
    rho_host_ohmm: float = 100.0,
) -> np.ndarray:
    """Construct `[A, F, T, W, V]` (`(5, 5)`) with matched deeper base `b_B = b_A + db_shift_m` and conserved `Q`."""
    x_a, t_a, w_a, h_a, l_a = np.asarray(theta_a, dtype=np.float64).ravel()
    sig_0 = 1.0 / float(rho_host_ohmm)
    _, q_a = excess_conductance_q(theta_a, rho_host_ohmm=rho_host_ohmm)
    if q_a <= 0.0 or db_shift_m <= 0.0:
        raise ValueError("Require conductive target (Q > 0) and positive basal shift db_shift_m > 0")

    arms = np.zeros((5, 5), dtype=np.float64)
    arms[0] = [x_a, t_a, w_a, h_a, l_a]
    specs = [
        (t_a, w_a, h_a + db_shift_m),                                                  # F
        (t_a - s_top_shift_m, w_a, h_a + db_shift_m + s_top_shift_m),                  # T
        (t_a, (1.0 - e_width_frac) * w_a, h_a + db_shift_m),                           # W
        (t_a - s_top_shift_m, (1.0 - e_width_frac) * w_a, h_a + db_shift_m + s_top_shift_m),  # V
    ]
    for k, (t_k, w_k, h_k) in enumerate(specs, start=1):
        sig_k = sig_0 + q_a / (w_k * h_k)
        arms[k] = [x_a, t_k, w_k, h_k, math.log10(1.0 / sig_k)]
    return arms


def _solve_1d_nodal_profile(
    hz: np.ndarray,
    coeff_deriv: np.ndarray,
    coeff_mass: np.ndarray,
    top_val: complex = 1.0 + 0.0j,
    bot_val: complex = 0.0 + 0.0j,
) -> np.ndarray:
    """Solve 1-D nodal finite-volume column `-(coeff_deriv * u')' + coeff_mass * u = 0` on `len(hz) + 1` nodes."""
    n_nodes = len(hz) + 1
    n_int = n_nodes - 2
    k_edge = coeff_deriv / hz  # (nz,)
    mass_int = 0.5 * (hz[:-1] * coeff_mass[:-1] + hz[1:] * coeff_mass[1:])  # (n_int,)

    diag = (k_edge[:-1] + k_edge[1:]) + mass_int
    off = -k_edge[1:-1]
    rhs = np.zeros(n_int, dtype=np.complex128)
    rhs[0] += k_edge[0] * complex(bot_val)
    rhs[-1] += k_edge[-1] * complex(top_val)

    a_1d = sp.diags([off, diag, off], offsets=[-1, 0, 1], format="csc", dtype=np.complex128)
    u_int = spla.spsolve(a_1d, rhs)
    return np.r_[complex(bot_val), u_int, complex(top_val)]


def solve_mt2d_te_tm_sparse(
    mesh: TensorMesh2D,
    freq_hz: np.ndarray,
    stations_x_m: np.ndarray,
    sigma_yy: np.ndarray,
    sigma_xx: np.ndarray,
    sigma_zz: np.ndarray,
) -> np.ndarray:
    """Solve 2-D TE & anisotropic Backus TM surface impedances `(n_freq, n_stations, 2)` via direct sparse LU."""
    freqs = np.asarray(freq_hz, dtype=np.float64).ravel()
    rx_x = np.asarray(stations_x_m, dtype=np.float64).ravel()
    nx, nz = len(mesh.hx), len(mesh.hz)
    iz0 = mesh.iz_surface
    if sigma_yy.shape != (nx, nz) or sigma_xx.shape != (nx, nz) or sigma_zz.shape != (nx, nz):
        raise ValueError(f"Expected conductivity arrays of shape {(nx, nz)}")

    x_nd = mesh.x_nodes
    ix_right = np.clip(np.searchsorted(x_nd, rx_x), 1, nx)
    ix_left = ix_right - 1
    w_right = (rx_x - x_nd[ix_left]) / (x_nd[ix_right] - x_nd[ix_left])
    w_left = 1.0 - w_right

    out_z = np.zeros((len(freqs), len(rx_x), 2), dtype=np.complex128)

    # --- 1. TE Mode ---
    nx_nd, nz_nd = nx + 1, nz + 1
    dx_dual = np.r_[0.5 * mesh.hx[0], 0.5 * (mesh.hx[:-1] + mesh.hx[1:]), 0.5 * mesh.hx[-1]]
    dz_dual = np.r_[0.5 * mesh.hz[0], 0.5 * (mesh.hz[:-1] + mesh.hz[1:]), 0.5 * mesh.hz[-1]]

    cell_area = np.outer(mesh.hx, mesh.hz)
    nodal_sig_mass = np.zeros((nx_nd, nz_nd), dtype=np.float64)
    for ox in (0, 1):
        for oz in (0, 1):
            nodal_sig_mass[ox : ox + nx, oz : oz + nz] += 0.25 * cell_area * sigma_yy

    n_ix, n_iz = nx - 1, nz - 1
    kx_te = 1.0 / mesh.hx
    kz_te = 1.0 / mesh.hz
    tx_1d = sp.diags(
        [-kx_te[1:-1], kx_te[:-1] + kx_te[1:], -kx_te[1:-1]],
        offsets=[-1, 0, 1],
        shape=(n_ix, n_ix),
        format="csc",
    )
    tz_1d = sp.diags(
        [-kz_te[1:-1], kz_te[:-1] + kz_te[1:], -kz_te[1:-1]],
        offsets=[-1, 0, 1],
        shape=(n_iz, n_iz),
        format="csc",
    )
    lap_te = sp.kron(tx_1d, sp.diags(dz_dual[1:-1]), format="csc") + sp.kron(
        sp.diags(dx_dual[1:-1]), tz_1d, format="csc"
    )
    mass_sig_int = nodal_sig_mass[1:-1, 1:-1].ravel()

    # --- 2. TM Mode ---
    nz_e = iz0
    rho_xx_e = 1.0 / sigma_xx[:, :nz_e]
    rho_zz_e = 1.0 / sigma_zz[:, :nz_e]
    hz_e = mesh.hz[:nz_e]
    dz_e_dual = np.r_[0.5 * hz_e[0], 0.5 * (hz_e[:-1] + hz_e[1:]), 0.5 * hz_e[-1]]
    n_iz_e = nz_e - 1

    wx_tm = (0.5 * (hz_e[None, :-1] * rho_zz_e[:, :-1] + hz_e[None, 1:] * rho_zz_e[:, 1:])) / mesh.hx[:, None]
    wz_tm = (0.5 * (mesh.hx[:-1, None] * rho_xx_e[:-1, :] + mesh.hx[1:, None] * rho_xx_e[1:, :])) / hz_e[None, :]

    diag_tm_0 = wx_tm[:-1, :] + wx_tm[1:, :] + wz_tm[:, :-1] + wz_tm[:, 1:]
    nodal_area_tm = np.outer(dx_dual[1:-1], dz_e_dual[1:-1]).ravel()

    idx_grid_tm = np.arange(n_ix * n_iz_e).reshape(n_ix, n_iz_e)
    rows_tm = [idx_grid_tm.ravel()]
    cols_tm = [idx_grid_tm.ravel()]
    vals_tm_base = [diag_tm_0.ravel()]

    rows_tm.extend([idx_grid_tm[:-1, :].ravel(), idx_grid_tm[1:, :].ravel()])
    cols_tm.extend([idx_grid_tm[1:, :].ravel(), idx_grid_tm[:-1, :].ravel()])
    vals_tm_base.extend([-wx_tm[1:-1, :].ravel(), -wx_tm[1:-1, :].ravel()])
    rows_tm.extend([idx_grid_tm[:, :-1].ravel(), idx_grid_tm[:, 1:].ravel()])
    cols_tm.extend([idx_grid_tm[:, 1:].ravel(), idx_grid_tm[:, :-1].ravel()])
    vals_tm_base.extend([-wz_tm[:, 1:-1].ravel(), -wz_tm[:, 1:-1].ravel()])

    stiff_tm = sp.coo_matrix(
        (np.concatenate(vals_tm_base), (np.concatenate(rows_tm), np.concatenate(cols_tm))),
        shape=(n_ix * n_iz_e, n_ix * n_iz_e),
    ).tocsc()

    rho_xx_top_nd = np.r_[
        rho_xx_e[0, -1],
        (mesh.hx[:-1] * rho_xx_e[:-1, -1] + mesh.hx[1:] * rho_xx_e[1:, -1]) / (mesh.hx[:-1] + mesh.hx[1:]),
        rho_xx_e[-1, -1],
    ]
    wx_top_surf = (0.5 * hz_e[-1] * rho_zz_e[:, -1]) / mesh.hx

    for jf, f_val in enumerate(freqs):
        iwmu = 1j * 2.0 * math.pi * f_val * MU_0

        ey_left = _solve_1d_nodal_profile(mesh.hz, np.ones(nz), iwmu * sigma_yy[0, :], top_val=1.0, bot_val=0.0)
        ey_right = _solve_1d_nodal_profile(mesh.hz, np.ones(nz), iwmu * sigma_yy[-1, :], top_val=1.0, bot_val=0.0)
        ey_full = np.zeros((nx_nd, nz_nd), dtype=np.complex128)
        ey_full[0, :] = ey_left
        ey_full[-1, :] = ey_right
        ey_full[:, -1] = 1.0
        ey_full[:, 0] = 0.0

        rhs_te = np.zeros((n_ix, n_iz), dtype=np.complex128)
        rhs_te[0, :] += kx_te[0] * dz_dual[1:-1] * ey_left[1:-1]
        rhs_te[-1, :] += kx_te[-1] * dz_dual[1:-1] * ey_right[1:-1]
        rhs_te[:, -1] += kz_te[-1] * dx_dual[1:-1] * 1.0

        a_te = lap_te + sp.diags(iwmu * mass_sig_int, format="csc")
        ey_full[1:-1, 1:-1] = spla.spsolve(a_te, rhs_te.ravel()).reshape(n_ix, n_iz)

        hm = mesh.hz[iz0 - 1]
        hp = mesh.hz[iz0]
        dey_dz = (
            -(hp / (hm * (hm + hp))) * ey_full[:, iz0 - 1]
            + ((hp - hm) / (hm * hp)) * ey_full[:, iz0]
            + (hm / (hp * (hm + hp))) * ey_full[:, iz0 + 1]
        )
        z_te_nd = iwmu * ey_full[:, iz0] / dey_dz
        out_z[jf, :, 0] = w_left * z_te_nd[ix_left] + w_right * z_te_nd[ix_right]

        hy_left = _solve_1d_nodal_profile(hz_e, rho_xx_e[0, :], np.full(nz_e, iwmu), top_val=1.0, bot_val=0.0)
        hy_right = _solve_1d_nodal_profile(hz_e, rho_xx_e[-1, :], np.full(nz_e, iwmu), top_val=1.0, bot_val=0.0)
        hy_full = np.zeros((nx_nd, nz_e + 1), dtype=np.complex128)
        hy_full[0, :] = hy_left
        hy_full[-1, :] = hy_right
        hy_full[:, -1] = 1.0
        hy_full[:, 0] = 0.0

        rhs_tm = np.zeros((n_ix, n_iz_e), dtype=np.complex128)
        rhs_tm[0, :] += wx_tm[0, :] * hy_left[1:-1]
        rhs_tm[-1, :] += wx_tm[-1, :] * hy_right[1:-1]
        rhs_tm[:, -1] += wz_tm[:, -1] * 1.0

        a_tm = stiff_tm + sp.diags(iwmu * nodal_area_tm, format="csc")
        hy_full[1:-1, 1:-1] = spla.spsolve(a_tm, rhs_tm.ravel()).reshape(n_ix, n_iz_e)

        hz_top = hz_e[-1]
        vert_flux = rho_xx_top_nd * (hy_full[:, -1] - hy_full[:, -2]) / hz_top
        horiz_lap = np.zeros(nx_nd, dtype=np.complex128)
        horiz_lap[1:-1] = (
            wx_top_surf[:-1] * (hy_full[1:-1, -1] - hy_full[:-2, -1])
            + wx_top_surf[1:] * (hy_full[1:-1, -1] - hy_full[2:, -1])
        ) / dx_dual[1:-1]
        z_tm_nd = vert_flux + 0.5 * hz_top * iwmu * hy_full[:, -1] + horiz_lap
        out_z[jf, :, 1] = w_left * z_tm_nd[ix_left] + w_right * z_tm_nd[ix_right]

    return out_z


def _build_nd_tree(nz: int, nx: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build rectangular nested-dissection elimination tree over `(nz, nx)` grid."""
    boxes = [(0, nz, 0, nx)]
    grid = np.arange(nz * nx, dtype=np.int64).reshape(nz, nx)
    levels = []
    while True:
        min_z = min(j - i for i, j, k, l in boxes)
        min_x = min(l - k for i, j, k, l in boxes)
        dim = 0 if min_z >= min_x else 1
        leaf = max(min_z, min_x) < 6
        nodes, others, sub = [], [], []
        for i, j, k, l in boxes:
            hz_mid = (i + j) // 2
            wx_mid = (k + l) // 2
            if leaf:
                cells = grid[i:j, k:l].ravel()
            elif dim == 0:
                cells = grid[hz_mid, k:l]
                sub.extend([(i, hz_mid, k, l), (hz_mid + 1, j, k, l)])
            else:
                cells = grid[i:j, wx_mid]
                sub.extend([(i, j, k, wx_mid), (i, j, wx_mid + 1, l)])
            edges = [
                grid[max(0, i - 1) : i, k:l].ravel(),
                grid[j : j + 1, k:l].ravel(),
                grid[i:j, max(0, k - 1) : k].ravel(),
                grid[i:j, l : l + 1].ravel(),
            ]
            nodes.append(cells)
            others.append(np.concatenate(edges))

        def _pad(rows: list[np.ndarray]) -> np.ndarray:
            m_len = max(len(r) for r in rows)
            out = np.full((len(rows), m_len), nz * nx, dtype=np.int64)
            for idx_r, row in enumerate(rows):
                out[idx_r, : len(row)] = row
            return out

        levels.append((_pad(nodes), _pad(others)))
        if leaf:
            break
        boxes = sub
    return levels[::-1]


class NodalSchurPlan2D:
    """Device-agnostic (`cpu`, `cuda`, or pure `numpy`) batched `complex128` nested-dissection Schur solver."""

    def __init__(self, nz: int, nx: int, device: Any = "cpu") -> None:
        self.nz = int(nz)
        self.nx = int(nx)
        self.n = int(nz * nx)
        self.use_torch = bool(TORCH_AVAILABLE)
        self.device = torch.device(device) if self.use_torch else "cpu"
        self.steps: list[Any] = []
        self.np_steps: list[Any] = []
        n = self.n
        prev = None

        def _i64_t(arr: np.ndarray) -> Any:
            return torch.as_tensor(arr, device=self.device, dtype=torch.int64) if self.use_torch else None

        for a, b in _build_nd_tree(self.nz, self.nx):
            m, k = a.shape
            l = b.shape[1]
            s = k + l
            fr = np.concatenate([a, b], axis=1)
            r, c = np.nonzero(a < n)
            ids = a[r, c]
            ii = (r * s + c) * (s + 1)
            ir, ic = np.nonzero(a == n)
            ident = (ir * s + ic) * (s + 1) + ic

            order = np.argsort(fr, axis=1)
            stride = n + 1
            keys = (np.take_along_axis(fr, order, 1) + np.arange(m)[:, None] * stride).ravel()

            edges_t = []
            edges_np = []
            for delta in (-self.nx, -1, 1, self.nx):
                target = ids + delta
                mask = (target >= 0) & (target < n)
                if abs(delta) == 1:
                    mask &= (target // self.nx) == (ids // self.nx)
                q = np.flatnonzero(mask)
                pos = np.searchsorted(keys, target[q] + r[q] * stride)
                keep = (pos < len(keys)) & (keys[np.clip(pos, 0, len(keys) - 1)] == target[q] + r[q] * stride)
                q, pos = q[keep], pos[keep]
                col = order.ravel()[pos]
                row, batch = c[q], r[q]
                idx = np.minimum(ids[q], target[q])
                ext = col >= k
                dest = (batch * s + row) * (s + 1) + col
                tr = (batch[ext] * s + col[ext]) * (s + 1) + row[ext]
                dest_all = np.r_[dest, tr]
                idx_all = np.r_[idx, idx[ext]]
                edges_np.append((abs(delta), dest_all, idx_all))
                if self.use_torch:
                    edges_t.append((abs(delta), _i64_t(dest_all), _i64_t(idx_all)))

            child_t = []
            child_np = []
            ar_np = np.arange(m, dtype=np.int64)[:, None, None]
            ar_pre_t = _i64_t(ar_np)
            if prev is not None:
                for side in (0, 1):
                    off = prev[side::2]
                    ok = off < n
                    row_ix = np.arange(m)[:, None]
                    p = off + row_ix * stride
                    cols = np.zeros_like(off)
                    cols[ok] = order.ravel()[np.searchsorted(keys, p[ok])]
                    cols[~ok] = s
                    c_full_np = np.concatenate([cols, np.full((m, 1), s + 1, dtype=np.int64)], axis=1)[:, None, :]
                    child_np.append((cols[:, :, None], c_full_np))
                    if self.use_torch:
                        child_t.append((_i64_t(cols[:, :, None]), _i64_t(c_full_np)))

            self.np_steps.append((m, k, l, s, ii + c, ii + s, ids, ident, edges_np, child_np, ar_np, b, r * k + c))
            if self.use_torch:
                self.steps.append(
                    (
                        m,
                        k,
                        l,
                        s,
                        _i64_t(ii + c),
                        _i64_t(ii + s),
                        _i64_t(ids),
                        _i64_t(ident),
                        edges_t,
                        child_t,
                        ar_pre_t,
                        _i64_t(b),
                        _i64_t(r * k + c),
                    )
                )
            prev = b

    def _solve_batch_numpy(
        self,
        diag_in: np.ndarray,
        h_in: np.ndarray,
        v_in: np.ndarray,
        rhs_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        diag = np.asarray(diag_in, dtype=np.complex128)
        h_clean = np.array(h_in, dtype=np.complex128, copy=True)
        v = np.asarray(v_in, dtype=np.complex128)
        rhs = np.asarray(rhs_in, dtype=np.complex128)
        bsz = diag.shape[0]
        nx = self.nx
        if nx > 0 and h_clean.shape[1] >= nx:
            h_clean[:, nx - 1 :: nx] = 0.0
        q = 1.0 / np.sqrt(np.abs(diag))
        ds = diag * (q * q)
        hs = h_clean * (q[:, :-1] * q[:, 1:])
        vs = v * (q[:, :-nx] * q[:, nx:])
        bs = rhs * q

        y = None
        history = []
        for m, k, l, s, di, ri, ids, ident, edges, child, ar_pre, b, ai in self.np_steps:
            flat = np.zeros((bsz, m * s * (s + 1)), dtype=np.complex128)
            flat[:, di] = ds[:, ids]
            flat[:, ri] = bs[:, ids]
            flat[:, ident] = 1.0
            for tag, dest, idx in edges:
                flat[:, dest] = (hs if tag == 1 else vs)[:, idx]
            f = flat.reshape(bsz, m, s, s + 1)

            if child and y is not None:
                acc = np.zeros((bsz, m, s + 1, s + 2), dtype=np.complex128)
                for side, (cols_3d, c_full) in enumerate(child):
                    np.add.at(acc, (slice(None), ar_pre, cols_3d, c_full), y[:, side::2])
                f[:, :, :s, :s] += acc[:, :, :s, :s]
                f[:, :, :s, s] += acc[:, :, :s, s + 1]

            sol = np.linalg.solve(
                f[:, :, :k, :k].reshape(bsz * m, k, k),
                f[:, :, :k, k:].reshape(bsz * m, k, l + 1),
            ).reshape(bsz, m, k, l + 1)

            if l:
                y = (
                    f[:, :, k:, k:].reshape(bsz * m, l, l + 1)
                    - np.matmul(f[:, :, k:, :k].reshape(bsz * m, l, k), sol.reshape(bsz * m, k, l + 1))
                ).reshape(bsz, m, l, l + 1)
            history.append((ids, b, ai, sol))

        out = np.zeros((bsz, self.n + 1), dtype=np.complex128)
        for ids, b, ai, sol in reversed(history):
            val = sol[:, :, :, -1].copy()
            if b.shape[1]:
                ob = out[:, b]
                val = val - np.matmul(
                    sol[:, :, :, :-1].reshape(-1, sol.shape[2], sol.shape[3] - 1),
                    ob.reshape(-1, b.shape[1], 1),
                ).reshape(val.shape)
            out[:, ids] = val.reshape(bsz, -1)[:, ai]

        w = out[:, :-1] * q
        err = diag * w - rhs
        err[:, 1:] += h_clean * w[:, :-1]
        err[:, :-1] += h_clean * w[:, 1:]
        err[:, nx:] += v * w[:, :-nx]
        err[:, :-nx] += v * w[:, nx:]
        rel_res = np.linalg.norm(err, axis=1) / np.linalg.norm(rhs, axis=1)
        return w, rel_res

    def solve_batch(
        self,
        diag: Any,
        h: Any,
        v: Any,
        rhs: Any,
    ) -> tuple[Any, Any]:
        """Solve `B` equilibrated `complex128` 5-point linear systems simultaneously."""
        if not (self.use_torch and isinstance(diag, torch.Tensor)):
            return self._solve_batch_numpy(diag, h, v, rhs)

        bsz = diag.shape[0]
        nx = self.nx
        h_clean = h.clone()
        if nx > 0 and h_clean.shape[1] >= nx:
            h_clean[:, nx - 1 :: nx] = 0.0
        q = torch.rsqrt(diag.abs())
        ds = diag * (q * q)
        hs = h_clean * (q[:, :-1] * q[:, 1:])
        vs = v * (q[:, :-nx] * q[:, nx:])
        bs = rhs * q

        y = None
        history = []
        for m, k, l, s, di, ri, ids, ident, edges, child, ar_pre, b, ai in self.steps:
            flat = torch.zeros((bsz, m * s * (s + 1)), device=self.device, dtype=torch.complex128)
            flat[:, di] = ds[:, ids]
            flat[:, ri] = bs[:, ids]
            flat[:, ident] = 1.0
            for tag, dest, idx in edges:
                flat[:, dest] = (hs if tag == 1 else vs)[:, idx]
            f = flat.view(bsz, m, s, s + 1)

            if child:
                acc = torch.zeros((bsz, m, s + 1, s + 2), device=self.device, dtype=torch.complex128)
                for side, (cols_3d, c_full) in enumerate(child):
                    acc[:, ar_pre, cols_3d, c_full] += y[:, side::2]
                f[:, :, :s, :s] += acc[:, :, :s, :s]
                f[:, :, :s, s] += acc[:, :, :s, s + 1]
                del acc, y

            sol = torch.linalg.solve(
                f[:, :, :k, :k].reshape(bsz * m, k, k),
                f[:, :, :k, k:].reshape(bsz * m, k, l + 1),
            ).view(bsz, m, k, l + 1)

            if l:
                y = torch.baddbmm(
                    f[:, :, k:, k:].reshape(bsz * m, l, l + 1),
                    f[:, :, k:, :k].reshape(bsz * m, l, k),
                    sol.reshape(bsz * m, k, l + 1),
                    alpha=-1.0,
                ).view(bsz, m, l, l + 1)
            history.append((ids, b, ai, sol))

        out = torch.zeros((bsz, self.n + 1), dtype=torch.complex128, device=self.device)
        for ids, b, ai, sol in reversed(history):
            val = sol[:, :, :, -1]
            if b.size(1):
                ob = out[:, b]
                val = val - torch.bmm(
                    sol[:, :, :, :-1].reshape(-1, sol.size(2), sol.size(3) - 1),
                    ob.reshape(-1, b.size(1), 1),
                ).view_as(val)
            out[:, ids] = val.reshape(bsz, -1)[:, ai]

        w = out[:, :-1] * q
        err = diag * w - rhs
        err[:, 1:] += h_clean * w[:, :-1]
        err[:, :-1] += h_clean * w[:, 1:]
        err[:, nx:] += v * w[:, :-nx]
        err[:, :-nx] += v * w[:, nx:]
        rel_res = torch.linalg.vector_norm(err, dim=1) / torch.linalg.vector_norm(rhs, dim=1)
        return w, rel_res
