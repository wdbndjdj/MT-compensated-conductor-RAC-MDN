"""2-D Sub-Cell Directional Backus Homogenization across Flat, Planar Dipping, Hinged Listric, and Two-Domain 8-D Ramps.

Implements exact sub-cell volume fractions (`nu_cell` in [0, 1]) and directional
Backus / Keller-Wiener effective conductivity tensors `(sigma_yy, sigma_xx, sigma_zz)`
across nested tensor meshes with refinement factor `m in {1, 2, 4, 8}`:
  - `sigma_yy`: strike-parallel Voigt arithmetic mean (exact for 2-D TE mode);
  - `sigma_xx`, `sigma_zz`: cross-interface Keller-Wiener geometric-mean bounds
    combining horizontal and vertical series/parallel sub-cell laminates (2-D TM mode);
  - Exact conservation of discrete cross-sectional excess conductance `Q` (`< 1e-14`)
    across flat (`5-D`), planar dipping (`6-D`), single-resistivity hinged listric (`7-D`),
    and two-domain resistivity hinged listric (`8-D`, Plan B3) basement geometries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

AIR_SIGMA_S_M: float = 1.0e-8


@dataclass(frozen=True)
class BackusCellTensor2D:
    """Cell-wise 2-D effective conductivities on an `(nx, nz)` tensor grid."""

    sigma_yy: np.ndarray     # TE strike-parallel conductivity (Voigt arithmetic)
    sigma_xx: np.ndarray     # TM horizontal effective conductivity (directional Backus)
    sigma_zz: np.ndarray     # TM vertical effective conductivity (directional Backus)
    sigma_arith: np.ndarray  # Isotropic arithmetic mixture
    sigma_harm: np.ndarray   # Isotropic Reuss harmonic mixture
    sigma_stair: np.ndarray  # Naive cell-center staircase assignment
    nu_cell: np.ndarray      # Sub-cell conductor area fraction in [0, 1]


def basal_depth_planar6d(
    theta_6d: np.ndarray,
    x_coords_m: np.ndarray,
    *,
    x_ref_m: float | None = None,
    min_thickness_m: float = 0.0,
    max_base_m: float = 3300.0,
) -> np.ndarray:
    """Evaluate planar dipping-ramp basal depth `z_base(x)` (`(..., S)`) for `theta_6d = [x0, t, w, h0, log10_rho, alpha]`."""
    th = np.asarray(theta_6d, dtype=np.float64)
    xs = np.asarray(x_coords_m, dtype=np.float64)
    while xs.ndim < th.ndim:
        xs = xs[None, ...]
    x0 = th[..., 0:1] if x_ref_m is None else np.full_like(th[..., 0:1], float(x_ref_m))
    top = th[..., 1:2]
    h0 = th[..., 3:4]
    alpha_rad = np.deg2rad(th[..., 5:6])
    raw_b = top + h0 - np.tan(alpha_rad) * (xs - x0)
    return np.clip(raw_b, top + float(min_thickness_m), float(max_base_m))


def basal_depth_hinge7d(
    theta_7d: np.ndarray,
    x_coords_m: np.ndarray,
    *,
    min_thickness_m: float = 40.0,
    max_base_m: float = 3200.0,
) -> np.ndarray:
    """Evaluate 7-D two-segment hinged listric basal depth `z_base(x)` (`(..., S)`).

    Parameterization:
      `theta_7d = [x_hinge, top, width, h_hinge, log10_rho, alpha_east, alpha_west]`
    Continuously reduces to the 6-D planar ramp whenever `alpha_east == alpha_west`.
    """
    th = np.asarray(theta_7d, dtype=np.float64)
    xs = np.asarray(x_coords_m, dtype=np.float64)
    while xs.ndim < th.ndim:
        xs = xs[None, ...]
    x_hinge = th[..., 0:1]
    top = th[..., 1:2]
    h_hinge = th[..., 3:4]
    slope_e = np.tan(np.deg2rad(th[..., 5:6]))
    slope_w = np.tan(np.deg2rad(th[..., 6:7]))
    dx = xs - x_hinge
    raw_b = np.where(dx >= 0.0, top + h_hinge - slope_e * dx, top + h_hinge - slope_w * dx)
    return np.clip(raw_b, top + float(min_thickness_m), float(max_base_m))


def basal_depth_tworho8d(
    theta_8d: np.ndarray,
    x_coords_m: np.ndarray,
    *,
    min_thickness_m: float = 40.0,
    max_base_m: float = 3200.0,
) -> np.ndarray:
    """Evaluate 8-D two-domain resistivity + hinged listric basal depth `z_base(x)` (`(..., S)`).

    Parameterization:
      `theta_8d = [x_hinge, top, width, h_hinge, log10_rho_east, log10_rho_west, alpha_east, alpha_west]`
    """
    th = np.asarray(theta_8d, dtype=np.float64)
    xs = np.asarray(x_coords_m, dtype=np.float64)
    while xs.ndim < th.ndim:
        xs = xs[None, ...]
    x_hinge = th[..., 0:1]
    top = th[..., 1:2]
    h_hinge = th[..., 3:4]
    slope_e = np.tan(np.deg2rad(th[..., 6:7]))
    slope_w = np.tan(np.deg2rad(th[..., 7:8]))
    dx = xs - x_hinge
    raw_b = np.where(dx >= 0.0, top + h_hinge - slope_e * dx, top + h_hinge - slope_w * dx)
    return np.clip(raw_b, top + float(min_thickness_m), float(max_base_m))


def _clean_unit_fraction(frac: np.ndarray) -> np.ndarray:
    out = np.clip(frac, 0.0, 1.0)
    out[np.abs(out) < 1.0e-12] = 0.0
    out[np.abs(out - 1.0) < 1.0e-12] = 1.0
    return out


def subcell_volume_fraction_flat5d(
    x_nodes: np.ndarray,
    z_nodes: np.ndarray,
    theta_5d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(nu_x, nu_z, nu_cell)` of shapes `(nx, 1)`, `(1, nz)`, `(nx, nz)` for a 5-D rectangular conductor."""
    x0, top, width, height, _ = np.asarray(theta_5d, dtype=np.float64).ravel()
    hx = np.diff(x_nodes)
    hz = np.diff(z_nodes)
    nu_x = _clean_unit_fraction(
        (np.minimum(x_nodes[1:], x0 + 0.5 * width) - np.maximum(x_nodes[:-1], x0 - 0.5 * width)) / hx
    )[:, None]
    nu_z = _clean_unit_fraction(
        (np.minimum(z_nodes[1:], -top) - np.maximum(z_nodes[:-1], -(top + height))) / hz
    )[None, :]
    return nu_x, nu_z, nu_x * nu_z


def _integrate_linear_ramp_cell_column(
    xa: float,
    xb: float,
    top: float,
    b_at_xa: float,
    slope_db_dx: float,
    b_min: float,
    b_max: float,
    z_nodes: np.ndarray,
    hz: np.ndarray,
) -> np.ndarray:
    """Exact analytical sub-cell vertical overlap fraction along `[xa, xb]` for linear `raw_b(x) = b_at_xa + s*(x-xa)`."""
    width_col = xb - xa
    if width_col <= 0.0:
        return np.zeros(len(hz), dtype=np.float64)

    z_top = -top
    pts = [xa, xb]
    if abs(slope_db_dx) > 1.0e-15:
        targets = np.r_[b_min, b_max, -z_nodes]
        x_cross = xa + (targets - b_at_xa) / slope_db_dx
        in_seg = x_cross[(x_cross > xa + 1.0e-13 * width_col) & (x_cross < xb - 1.0e-13 * width_col)]
        if len(in_seg):
            pts.extend(in_seg.tolist())
    xs = np.unique(np.sort(np.asarray(pts, dtype=np.float64)))
    dx_seg = np.diff(xs)  # (K,)
    x_L = xs[:-1]
    x_R = xs[1:]

    b_L = np.clip(b_at_xa + slope_db_dx * (x_L - xa), b_min, b_max)  # (K,)
    b_R = np.clip(b_at_xa + slope_db_dx * (x_R - xa), b_min, b_max)  # (K,)

    ov_L = np.clip(np.minimum(z_nodes[None, 1:], z_top) - np.maximum(z_nodes[None, :-1], -b_L[:, None]), 0.0, None)
    ov_R = np.clip(np.minimum(z_nodes[None, 1:], z_top) - np.maximum(z_nodes[None, :-1], -b_R[:, None]), 0.0, None)
    area_z = np.sum(0.5 * (ov_L + ov_R) * dx_seg[:, None], axis=0)
    return area_z / (width_col * hz)


def subcell_volume_fraction_planar6d(
    x_nodes: np.ndarray,
    z_nodes: np.ndarray,
    theta_6d: np.ndarray,
    *,
    x_ref_m: float | None = None,
    min_thickness_m: float = 0.0,
    max_base_m: float = 3300.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytical sub-cell fractions `(nu_x, nu_z, nu_cell)` on `(nx, nz)` for a 6-D dipping ramp."""
    th = np.asarray(theta_6d, dtype=np.float64).ravel()
    x0, top, width, h0, _, alpha_deg = map(float, th)
    x_ref = x0 if x_ref_m is None else float(x_ref_m)
    slope = -math.tan(math.radians(alpha_deg))  # db/dx = -tan(alpha)
    b_min = top + float(min_thickness_m)
    b_max = float(max_base_m)

    hx = np.diff(x_nodes)
    hz = np.diff(z_nodes)
    xa_all = np.maximum(x_nodes[:-1], x0 - 0.5 * width)
    xb_all = np.minimum(x_nodes[1:], x0 + 0.5 * width)
    nu_x_1d = _clean_unit_fraction((xb_all - xa_all) / hx)

    nx, nz = len(hx), len(hz)
    nu_z_2d = np.zeros((nx, nz), dtype=np.float64)
    for i in np.flatnonzero(xb_all > xa_all):
        xa, xb = float(xa_all[i]), float(xb_all[i])
        b_xa = top + h0 + slope * (xa - x_ref)
        nu_z_2d[i, :] = _clean_unit_fraction(
            _integrate_linear_ramp_cell_column(xa, xb, top, b_xa, slope, b_min, b_max, z_nodes, hz)
        )

    nu_x = nu_x_1d[:, None]
    nu_cell = _clean_unit_fraction(nu_x * nu_z_2d)
    return nu_x, nu_z_2d, nu_cell


def subcell_volume_fraction_hinge7d(
    x_nodes: np.ndarray,
    z_nodes: np.ndarray,
    theta_7d: np.ndarray,
    *,
    x_center_m: float | None = None,
    min_thickness_m: float = 40.0,
    max_base_m: float = 3200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytical sub-cell fractions `(nu_x, nu_z, nu_cell)` on `(nx, nz)` for a 7-D hinged ramp."""
    th = np.asarray(theta_7d, dtype=np.float64).ravel()
    x_hinge, top, width, h_hinge, _, alpha_e, alpha_w = map(float, th)
    xc_lat = x_hinge if x_center_m is None else float(x_center_m)
    slope_e = -math.tan(math.radians(alpha_e))
    slope_w = -math.tan(math.radians(alpha_w))
    b_min = top + float(min_thickness_m)
    b_max = float(max_base_m)

    hx = np.diff(x_nodes)
    hz = np.diff(z_nodes)
    xa_all = np.maximum(x_nodes[:-1], xc_lat - 0.5 * width)
    xb_all = np.minimum(x_nodes[1:], xc_lat + 0.5 * width)
    nu_x_1d = _clean_unit_fraction((xb_all - xa_all) / hx)

    nx, nz = len(hx), len(hz)
    nu_z_2d = np.zeros((nx, nz), dtype=np.float64)
    for i in np.flatnonzero(xb_all > xa_all):
        xa, xb = float(xa_all[i]), float(xb_all[i])
        tot_w = xb - xa
        acc = np.zeros(nz, dtype=np.float64)
        if xa < x_hinge:
            xb_w = min(xb, x_hinge)
            b_xa_w = top + h_hinge + slope_w * (xa - x_hinge)
            acc += (xb_w - xa) * _integrate_linear_ramp_cell_column(
                xa, xb_w, top, b_xa_w, slope_w, b_min, b_max, z_nodes, hz
            )
        if xb > x_hinge:
            xa_e = max(xa, x_hinge)
            b_xa_e = top + h_hinge + slope_e * (xa_e - x_hinge)
            acc += (xb - xa_e) * _integrate_linear_ramp_cell_column(
                xa_e, xb, top, b_xa_e, slope_e, b_min, b_max, z_nodes, hz
            )
        nu_z_2d[i, :] = _clean_unit_fraction(acc / tot_w)

    nu_x = nu_x_1d[:, None]
    nu_cell = _clean_unit_fraction(nu_x * nu_z_2d)
    return nu_x, nu_z_2d, nu_cell


def subcell_volume_fraction_tworho8d(
    x_nodes: np.ndarray,
    z_nodes: np.ndarray,
    theta_8d: np.ndarray,
    *,
    x_center_m: float | None = None,
    min_thickness_m: float = 40.0,
    max_base_m: float = 3200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact domain-partitioned sub-cell area fractions `(nu_cell_east, nu_cell_west, nu_x, nu_z)` for 8-D."""
    th = np.asarray(theta_8d, dtype=np.float64).ravel()
    x_hinge, top, width, h_hinge, _, _, alpha_e, alpha_w = map(float, th)
    xc_lat = x_hinge if x_center_m is None else float(x_center_m)
    slope_e = -math.tan(math.radians(alpha_e))
    slope_w = -math.tan(math.radians(alpha_w))
    b_min = top + float(min_thickness_m)
    b_max = float(max_base_m)

    hx = np.diff(x_nodes)
    hz = np.diff(z_nodes)
    xa_all = np.maximum(x_nodes[:-1], xc_lat - 0.5 * width)
    xb_all = np.minimum(x_nodes[1:], xc_lat + 0.5 * width)
    nu_x_1d = _clean_unit_fraction((xb_all - xa_all) / hx)

    nx, nz = len(hx), len(hz)
    nu_cell_east = np.zeros((nx, nz), dtype=np.float64)
    nu_cell_west = np.zeros((nx, nz), dtype=np.float64)
    nu_z_2d = np.zeros((nx, nz), dtype=np.float64)
    for i in np.flatnonzero(xb_all > xa_all):
        xa, xb = float(xa_all[i]), float(xb_all[i])
        tot_w = xb - xa
        cell_dx = float(hx[i])
        acc = np.zeros(nz, dtype=np.float64)
        if xa < x_hinge:
            xb_w = min(xb, x_hinge)
            b_xa_w = top + h_hinge + slope_w * (xa - x_hinge)
            col_w = _integrate_linear_ramp_cell_column(xa, xb_w, top, b_xa_w, slope_w, b_min, b_max, z_nodes, hz)
            nu_cell_west[i, :] = _clean_unit_fraction(((xb_w - xa) / cell_dx) * col_w)
            acc += (xb_w - xa) * col_w
        if xb > x_hinge:
            xa_e = max(xa, x_hinge)
            b_xa_e = top + h_hinge + slope_e * (xa_e - x_hinge)
            col_e = _integrate_linear_ramp_cell_column(xa_e, xb, top, b_xa_e, slope_e, b_min, b_max, z_nodes, hz)
            nu_cell_east[i, :] = _clean_unit_fraction(((xb - xa_e) / cell_dx) * col_e)
            acc += (xb - xa_e) * col_e
        nu_z_2d[i, :] = _clean_unit_fraction(acc / tot_w)

    return nu_cell_east, nu_cell_west, nu_x_1d[:, None], nu_z_2d


def backus_2d_homogenize(
    bg_sigma_2d: np.ndarray,
    sigma_cond: float,
    nu_x: np.ndarray,
    nu_z: np.ndarray,
    nu_cell: np.ndarray,
    z_centers: np.ndarray,
    *,
    stair_mask_2d: np.ndarray | None = None,
) -> BackusCellTensor2D:
    """Compute 2-D Directional Backus `(sigma_yy, sigma_xx, sigma_zz)` and isotropic baselines on `(nx, nz)`."""
    bg = np.asarray(bg_sigma_2d, dtype=np.float64)
    sc = float(sigma_cond)
    nx, nz = bg.shape
    fx = np.broadcast_to(np.asarray(nu_x, dtype=np.float64), (nx, nz))
    fz = np.broadcast_to(np.asarray(nu_z, dtype=np.float64), (nx, nz))
    fc = np.broadcast_to(np.asarray(nu_cell, dtype=np.float64), (nx, nz))
    is_earth = np.asarray(z_centers, dtype=np.float64)[None, :] < 0.0

    # 1. Voigt arithmetic average (exact tangential TE strike conductivity sigma_yy)
    sig_arith = np.where(is_earth, bg + fc * (sc - bg), AIR_SIGMA_S_M)

    # 2. Reuss isotropic harmonic average
    denom_harm = np.where(is_earth, (1.0 - fc) / bg + fc / sc, 1.0 / AIR_SIGMA_S_M)
    sig_harm = np.where(is_earth, 1.0 / denom_harm, AIR_SIGMA_S_M)

    # 3. Directional 2-D Backus / Keller-Wiener geometric-mean bounds for TM (sigma_xx, sigma_zz)
    harm_x = np.where(is_earth, 1.0 / ((1.0 - fx) / bg + fx / sc), AIR_SIGMA_S_M)
    arith_z = np.where(is_earth, (1.0 - fz) * bg + fz * sc, AIR_SIGMA_S_M)
    sxx_lo = (1.0 - fz) * bg + fz * harm_x
    sxx_hi = 1.0 / ((1.0 - fx) / bg + fx / arith_z)
    sig_xx = np.where(is_earth, np.sqrt(sxx_lo * sxx_hi), AIR_SIGMA_S_M)

    harm_z = np.where(is_earth, 1.0 / ((1.0 - fz) / bg + fz / sc), AIR_SIGMA_S_M)
    arith_x = np.where(is_earth, (1.0 - fx) * bg + fx * sc, AIR_SIGMA_S_M)
    szz_lo = (1.0 - fx) * bg + fx * harm_z
    szz_hi = 1.0 / ((1.0 - fz) / bg + fz / arith_x)
    sig_zz = np.where(is_earth, np.sqrt(szz_lo * szz_hi), AIR_SIGMA_S_M)

    # 4. Naive cell-center staircase assignment
    if stair_mask_2d is None:
        stair_mask_2d = fc >= 0.5
    sig_stair = np.where(is_earth & stair_mask_2d, sc, bg)

    return BackusCellTensor2D(
        sigma_yy=sig_arith,
        sigma_xx=sig_xx,
        sigma_zz=sig_zz,
        sigma_arith=sig_arith,
        sigma_harm=sig_harm,
        sigma_stair=sig_stair,
        nu_cell=fc.copy(),
    )


def backus_2d_homogenize_tworho8d(
    bg_sigma_2d: np.ndarray,
    sigma_east: float,
    sigma_west: float,
    nu_cell_east: np.ndarray,
    nu_cell_west: np.ndarray,
    nu_x: np.ndarray,
    nu_z: np.ndarray,
    z_centers: np.ndarray,
) -> BackusCellTensor2D:
    """Two-domain 8-D directional Backus homogenization reducing identically to 7-D when `sigma_east == sigma_west`."""
    bg = np.asarray(bg_sigma_2d, dtype=np.float64)
    se = float(sigma_east)
    sw = float(sigma_west)
    nx, nz = bg.shape
    fe = np.broadcast_to(np.asarray(nu_cell_east, dtype=np.float64), (nx, nz))
    fw = np.broadcast_to(np.asarray(nu_cell_west, dtype=np.float64), (nx, nz))
    fc = _clean_unit_fraction(fe + fw)
    fx = np.broadcast_to(np.asarray(nu_x, dtype=np.float64), (nx, nz))
    fz = np.broadcast_to(np.asarray(nu_z, dtype=np.float64), (nx, nz))
    is_earth = np.asarray(z_centers, dtype=np.float64)[None, :] < 0.0

    sig_arith = np.where(is_earth, bg + fe * (se - bg) + fw * (sw - bg), AIR_SIGMA_S_M)
    denom_harm = np.where(is_earth, (1.0 - fc) / bg + fe / se + fw / sw, 1.0 / AIR_SIGMA_S_M)
    sig_harm = np.where(is_earth, 1.0 / denom_harm, AIR_SIGMA_S_M)

    # Cell-local series/parallel effective conductor conductivity across the hinge transition cell
    w_e = np.where(fc > 0.0, fe / np.maximum(fc, 1.0e-30), 0.5)
    w_w = 1.0 - w_e
    sc_harm_x = 1.0 / (w_e / se + w_w / sw)
    sc_arith_z = w_e * se + w_w * sw

    harm_x = np.where(is_earth, 1.0 / ((1.0 - fx) / bg + fx / sc_harm_x), AIR_SIGMA_S_M)
    arith_z = np.where(is_earth, (1.0 - fz) * bg + fz * sc_arith_z, AIR_SIGMA_S_M)
    sxx_lo = (1.0 - fz) * bg + fz * harm_x
    sxx_hi = 1.0 / ((1.0 - fx) / bg + fx / arith_z)
    sig_xx = np.where(is_earth, np.sqrt(sxx_lo * sxx_hi), AIR_SIGMA_S_M)

    harm_z = np.where(is_earth, 1.0 / ((1.0 - fz) / bg + fz / sc_arith_z), AIR_SIGMA_S_M)
    arith_x = np.where(is_earth, (1.0 - fx) * bg + fx * sc_arith_z, AIR_SIGMA_S_M)
    szz_lo = (1.0 - fx) * bg + fx * harm_z
    szz_hi = 1.0 / ((1.0 - fz) / bg + fz / arith_x)
    sig_zz = np.where(is_earth, np.sqrt(szz_lo * szz_hi), AIR_SIGMA_S_M)

    sig_stair = np.where(is_earth & (fc >= 0.5), np.where(fe >= fw, se, sw), bg)
    return BackusCellTensor2D(
        sigma_yy=sig_arith,
        sigma_xx=sig_xx,
        sigma_zz=sig_zz,
        sigma_arith=sig_arith,
        sigma_harm=sig_harm,
        sigma_stair=sig_stair,
        nu_cell=fc.copy(),
    )


def discrete_excess_conductance_q(
    sigma_2d: np.ndarray,
    bg_sigma_2d: np.ndarray,
    hx: np.ndarray,
    hz: np.ndarray,
) -> float:
    """Integrate discrete cross-sectional excess conductance `Q = sum_{i,k} hx_i hz_k (sigma_ik - bg_ik)` (S*m)."""
    cell_area = np.outer(np.asarray(hx, dtype=np.float64), np.asarray(hz, dtype=np.float64))
    return float(np.sum(cell_area * (np.asarray(sigma_2d, dtype=np.float64) - np.asarray(bg_sigma_2d, dtype=np.float64))))


def verify_backus_identities() -> dict[str, Any]:
    """Run deterministic analytical checks of 2-D Backus bounds, 1-D limits, and multi-grid `Q` conservation."""
    # Check 1: Exact Reuss <= Backus (sigma_xx, sigma_zz) <= Voigt and 1-D horizontal/vertical limits
    bg = np.full((5, 5), 0.002, dtype=np.float64)
    sc = 0.10
    z_c = -np.linspace(50.0, 450.0, 5)

    nu_x_h = np.ones((5, 1), dtype=np.float64)
    nu_z_h = np.full((1, 5), 0.37, dtype=np.float64)
    bt_h = backus_2d_homogenize(bg, sc, nu_x_h, nu_z_h, nu_x_h * nu_z_h, z_c)
    horiz_xx_err = float(np.max(np.abs(bt_h.sigma_xx - bt_h.sigma_arith)))
    horiz_zz_err = float(np.max(np.abs(bt_h.sigma_zz - bt_h.sigma_harm)))

    nu_x_v = np.full((5, 1), 0.42, dtype=np.float64)
    nu_z_v = np.ones((1, 5), dtype=np.float64)
    bt_v = backus_2d_homogenize(bg, sc, nu_x_v, nu_z_v, nu_x_v * nu_z_v, z_c)
    vert_xx_err = float(np.max(np.abs(bt_v.sigma_xx - bt_v.sigma_harm)))
    vert_zz_err = float(np.max(np.abs(bt_v.sigma_zz - bt_v.sigma_arith)))

    rng = np.random.default_rng(20261221)
    fx_r = rng.uniform(0.0, 1.0, size=(25, 25))
    fz_r = rng.uniform(0.0, 1.0, size=(25, 25))
    bg_r = np.full((25, 25), 0.002, dtype=np.float64)
    zc_r = -np.linspace(10.0, 2500.0, 25)
    bt_r = backus_2d_homogenize(bg_r, sc, fx_r, fz_r, fx_r * fz_r, zc_r)
    voigt_reuss_ok = bool(
        np.all(bt_r.sigma_harm <= bt_r.sigma_xx + 1.0e-15)
        and np.all(bt_r.sigma_xx <= bt_r.sigma_arith + 1.0e-15)
        and np.all(bt_r.sigma_harm <= bt_r.sigma_zz + 1.0e-15)
        and np.all(bt_r.sigma_zz <= bt_r.sigma_arith + 1.0e-15)
    )

    # Check 2: Multi-grid Q conservation across m in {1, 2, 4, 8} on a 7-D hinged listric ramp (alpha_E=19.5 deg, alpha_W=2.0 deg)
    theta_7d = np.array([0.0, 180.0, 9600.0, 1150.0, 1.0, 19.5, 2.0], dtype=np.float64)
    sig_host = 0.002
    sig_c = 10.0 ** (-theta_7d[4])
    _, _, nu_ref = subcell_volume_fraction_hinge7d(
        np.array([-4800.0, 4800.0], dtype=np.float64),
        np.array([-3400.0, 0.0], dtype=np.float64),
        theta_7d,
    )
    area_exact = float(nu_ref[0, 0] * 9600.0 * 3400.0)
    q_continuum = area_exact * (sig_c - sig_host)

    # Check 3: 8-D two-domain resistivity Q conservation & exact reduction to 7-D when rho_east == rho_west
    theta_8d = np.array([-548.7, 170.0, 11200.0, 1158.0, 0.442, 0.200, 10.7, 22.5], dtype=np.float64)
    sig_e8 = 10.0 ** (-theta_8d[4])
    sig_w8 = 10.0 ** (-theta_8d[5])
    fe_ref, fw_ref, _, _ = subcell_volume_fraction_tworho8d(
        np.array([-7000.0, 7000.0], dtype=np.float64),
        np.array([-3400.0, 0.0], dtype=np.float64),
        theta_8d,
    )
    tot_box = 14000.0 * 3400.0
    q8_continuum = float(fe_ref[0, 0] * tot_box * (sig_e8 - sig_host) + fw_ref[0, 0] * tot_box * (sig_w8 - sig_host))

    q_subcell_rel_err = {}
    q_stair_rel_err = {}
    q8_subcell_rel_err = {}
    max_8d_to_7d_reduction_err = 0.0
    for m in (1, 2, 4, 8):
        dx = 200.0 / m
        dz = 50.0 / m
        x_nodes = np.arange(-7000.0, 7000.0 + 0.5 * dx, dx)
        z_nodes = np.arange(-3400.0, 0.0 + 0.5 * dz, dz)
        hx = np.diff(x_nodes)
        hz = np.diff(z_nodes)
        xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
        zc = 0.5 * (z_nodes[:-1] + z_nodes[1:])
        bg_m = np.full((len(hx), len(hz)), sig_host, dtype=np.float64)

        nu_x, nu_z, nu_c = subcell_volume_fraction_hinge7d(x_nodes, z_nodes, theta_7d)
        b_xc = basal_depth_hinge7d(theta_7d, xc)
        stair_mask = (np.abs(xc)[:, None] <= 0.5 * theta_7d[2]) & (zc[None, :] <= -theta_7d[1]) & (zc[None, :] >= -b_xc[:, None])
        bt_m = backus_2d_homogenize(bg_m, sig_c, nu_x, nu_z, nu_c, zc, stair_mask_2d=stair_mask)

        q_sub = discrete_excess_conductance_q(bt_m.sigma_yy, bg_m, hx, hz)
        q_st = discrete_excess_conductance_q(bt_m.sigma_stair, bg_m, hx, hz)
        q_subcell_rel_err[f"m={m}"] = abs(q_sub - q_continuum) / abs(q_continuum)
        q_stair_rel_err[f"m={m}"] = abs(q_st - q_continuum) / abs(q_continuum)

        fe_m, fw_m, nux8, nuz8 = subcell_volume_fraction_tworho8d(x_nodes, z_nodes, theta_8d)
        bt8_m = backus_2d_homogenize_tworho8d(bg_m, sig_e8, sig_w8, fe_m, fw_m, nux8, nuz8, zc)
        q8_sub = discrete_excess_conductance_q(bt8_m.sigma_yy, bg_m, hx, hz)
        q8_subcell_rel_err[f"m={m}"] = abs(q8_sub - q8_continuum) / abs(q8_continuum)

        # Verify exact nested 8-D -> 7-D reduction when log10_rho_east == log10_rho_west
        theta_8d_eq = np.array([0.0, 180.0, 9600.0, 1150.0, 1.0, 1.0, 19.5, 2.0], dtype=np.float64)
        fe_eq, fw_eq, nux_eq, nuz_eq = subcell_volume_fraction_tworho8d(x_nodes, z_nodes, theta_8d_eq)
        bt8_eq = backus_2d_homogenize_tworho8d(bg_m, sig_c, sig_c, fe_eq, fw_eq, nux_eq, nuz_eq, zc)
        red_err = max(
            float(np.max(np.abs(bt8_eq.sigma_yy - bt_m.sigma_yy))),
            float(np.max(np.abs(bt8_eq.sigma_xx - bt_m.sigma_xx))),
            float(np.max(np.abs(bt8_eq.sigma_zz - bt_m.sigma_zz))),
        )
        max_8d_to_7d_reduction_err = max(max_8d_to_7d_reduction_err, red_err)

    return {
        "horiz_sheet_xx_err": horiz_xx_err,
        "horiz_sheet_zz_err": horiz_zz_err,
        "vert_dike_xx_err": vert_xx_err,
        "vert_dike_zz_err": vert_zz_err,
        "voigt_reuss_bounds_satisfied": voigt_reuss_ok,
        "hinge7d_q_continuum_S_m": q_continuum,
        "hinge7d_subcell_q_rel_err": q_subcell_rel_err,
        "hinge7d_staircase_q_rel_err": q_stair_rel_err,
        "tworho8d_q_continuum_S_m": q8_continuum,
        "tworho8d_subcell_q_rel_err": q8_subcell_rel_err,
        "tworho8d_vs_7d_reduction_err": max_8d_to_7d_reduction_err,
    }
