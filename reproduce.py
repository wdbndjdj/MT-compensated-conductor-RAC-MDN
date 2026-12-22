#!/usr/bin/env python3
"""Single-command offline reproduction and cryptographic integrity verifier.

Usage:
    python -B reproduce.py verify

Executes six deterministic CPU verification suites in < 15 seconds with zero network access:
  [Suite 1] Repository SHA-256 Manifest (`MANIFEST.sha256`) & Lock Integrity
  [Suite 2] Pre-Unseal Blind Chronology, Zero-`Fixed F` Exposure & Symmetric Dip Priors (`E[alpha] = 0`)
  [Suite 3] 5-D / 6-D / 7-D / 8-D Bounded-Logit Bijections, Analytical vs FD `slogdet`, and `RAC-MDN` Z2 Equivariance
  [Suite 4] 2-D Sub-Cell Directional Backus Identities & Multi-Mesh (`m = 1, 2, 4, 8`) Exact `Q` Conservation
  [Suite 5] Live 2-D MT TE/TM Sparse Forward & Nested-Dissection Schur Parity vs 1-D Analytical Impedance
  [Suite 6] Exact Numerical Audit of Manuscript `Tables I-IV` (incl. `Plan B1 / B2 / B3`) & Borehole Ledgers

Environment resilience:
  - When `torch` is installed, all 6 full PyTorch + NumPy/SciPy suites execute (`EXIT 0`).
  - When `torch` is not installed in the active Python interpreter, Suites 1, 2, 4, 5, 6 and the pure-NumPy
    5-D / 6-D / 7-D / 8-D bounded-logit `slogdet` + conformal calibration checks in Suite 3 execute cleanly,
    printing a clear note that `RACMDN` neural layer checks were skipped (`install torch to run neural layer check`).
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
for _gpu_env in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_gpu_env] = ""
for _thr_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_env, "2")

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (  # noqa: E402
    BOUNDS_5D_SYNTH,
    BOUNDS_6D_LOCAL6S,
    BOUNDS_6D_PLANAR,
    BOUNDS_7D_HINGE,
    BOUNDS_8D_TWORHO,
    NodalSchurPlan2D,
    RACMDN,
    SingleStreamMDN,
    TORCH_AVAILABLE,
    analytical_1d_layered_mt_impedance,
    apply_split_conformal_95,
    build_nested_mt2d_mesh,
    central_fd_log_abs_det_jac,
    decode_bounded_logit,
    empirical_crps_1d,
    encode_bounded_logit,
    fit_calibrated_llr_threshold,
    fit_split_conformal_95,
    joint_basal_crps_loss,
    mdn_log_density,
    mirror_reflect_observation,
    mirror_reflect_theta,
    score_candidate_pair,
    solve_mt2d_te_tm_sparse,
)
from src.backus_2d_subcell import verify_backus_identities  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results_locked"
MANIFEST_PATH = REPO_ROOT / "MANIFEST.sha256"

REQUIRED_LOCKED_FILES_CORE = (
    "paired_regression_summary.csv",
    "continuous_regression_summary.csv",
    "three_grid_full128_summary.csv",
    "BLIND_TEST_OFFICIAL_RESULTS.json",
    "BLIND_UNSEALED_LOCK.json",
    "BLIND_POSTERIOR_LOCK.json",
    "field_mdn_results.json",
    "field_q_conserved_backus.json",
    "simpeg_smooth_summary.json",
    "BLIND_6D_POSTERIOR_LOCK.json",
    "dip6d_borehole_results.json",
    "dip6d_physics_and_backus_verification.json",
    "BLIND_EAST_TENNANT_PAIR_LOCK.json",
    "east_tennant_corroboration.json",
)

REQUIRED_LOCKED_FILES_PLANB = (
    "BLIND_B1_LOCAL6S_LOCK.json",
    "b1_local6s_results.json",
    "BLIND_B2_HINGE7D_LOCK.json",
    "b2_hinge7d_results.json",
    "BLIND_B3_TWORHO8D_LOCK.json",
    "b3_tworho8d_results.json",
    "planb_bootstrap_and_conformal_stats.json",
)

EXPECTED_B3_LOCK_SHA256 = "3d7ad926c2d7cf3b250e2a62478d59332cd191a0a7f8d31133e66be50cd6041e"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_iso_utc(ts: str) -> float:
    clean = ts.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(clean).timestamp()


def _assert_close(label: str, actual: float, expected: float, tol: float = 1.0e-2) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"{label} mismatch: actual={actual:.6f}, expected={expected:.6f}, tol={tol}")


def _to_numpy_f64(arr: Any) -> np.ndarray:
    if TORCH_AVAILABLE and torch is not None and isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def verify_suite_1_manifest(require_planb: bool = True) -> dict[str, Any]:
    """Suite 1: Verify MANIFEST.sha256 and presence of all required locked result ledgers."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}")
    lines = [ln.strip() for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verified = 0
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed MANIFEST.sha256 line: {ln!r}")
        expected_sha, rel_posix = parts
        target = REPO_ROOT / Path(rel_posix)
        if not target.exists():
            raise FileNotFoundError(f"Manifest file missing on disk: {rel_posix}")
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise AssertionError(f"SHA-256 mismatch on {rel_posix}: {actual_sha} != {expected_sha}")
        verified += 1

    req = list(REQUIRED_LOCKED_FILES_CORE) + (list(REQUIRED_LOCKED_FILES_PLANB) if require_planb else [])
    for fname in req:
        p = RESULTS_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Required locked ledger missing in results_locked/: {fname}")

    return {"manifest_files_verified": verified, "required_ledgers_present": len(req)}


def verify_suite_2_blind_locks(require_planb: bool = True) -> dict[str, Any]:
    """Suite 2: Verify pre-unseal chronology, single-shot enforcement, and zero-mean symmetric dip priors."""
    res_v3 = json.loads((RESULTS_DIR / "BLIND_TEST_OFFICIAL_RESULTS.json").read_text(encoding="utf-8"))
    lock_v3 = json.loads((RESULTS_DIR / "BLIND_UNSEALED_LOCK.json").read_text(encoding="utf-8"))
    if not (res_v3.get("single_shot_enforced") is True and res_v3.get("evaluations_executed") == 1):
        raise AssertionError("Track-2 correlated-noise single-shot lock invariant violated!")
    if res_v3["freeze_registration_file_sha256"] != lock_v3["freeze_manifest_file_sha256"]:
        raise AssertionError("Freeze registration SHA-256 mismatch between official results and unseal lock!")

    # 6-D Planar lock vs post-unseal borehole evaluation
    lock_6d_path = RESULTS_DIR / "BLIND_6D_POSTERIOR_LOCK.json"
    lock_6d = json.loads(lock_6d_path.read_text(encoding="utf-8"))
    res_6d = json.loads((RESULTS_DIR / "dip6d_borehole_results.json").read_text(encoding="utf-8"))
    anti_6d = lock_6d["strict_blind_anti_leakage"]
    if anti_6d.get("subsurface_ground_truth_accessed") is not False:
        raise AssertionError("6-D pre-unseal lock reports ground truth access!")
    if anti_6d.get("fixed_F_used_in_training_or_calibration") is not False:
        raise AssertionError("6-D pre-unseal lock reports Fixed F leakage!")
    if sha256_file(lock_6d_path) != res_6d["anti_leakage_audit_trail"]["blind_6d_posterior_lock_sha256"]:
        raise AssertionError("BLIND_6D_POSTERIOR_LOCK.json SHA-256 mismatch in dip6d_borehole_results.json!")
    if not res_6d["anti_leakage_audit_trail"].get("strict_chronological_blind_order_verified"):
        raise AssertionError("6-D chronological blind order flag is False!")
    dip_b6 = lock_6d["bounds_6d"][-1]
    _assert_close("6-D dip prior mean", 0.5 * (dip_b6[0] + dip_b6[1]), 0.0, tol=1.0e-12)

    # East Tennant pre-unseal lock SHA-256 & chronological ordering
    et_lock_path = RESULTS_DIR / "BLIND_EAST_TENNANT_PAIR_LOCK.json"
    et_res = json.loads((RESULTS_DIR / "east_tennant_corroboration.json").read_text(encoding="utf-8"))
    et_audit = et_res["anti_leakage_and_chronology_audit"]
    if sha256_file(et_lock_path) != et_audit["blind_pair_lock_sha256"]:
        raise AssertionError("East Tennant BLIND_EAST_TENNANT_PAIR_LOCK.json SHA-256 mismatch!")
    if not (_parse_iso_utc(et_audit["utc_pair_locked_blind"]) < _parse_iso_utc(et_audit["utc_borehole_corroborated"])):
        raise AssertionError("East Tennant lock timestamp must strictly precede borehole corroboration!")

    out: dict[str, Any] = {
        "track2_evaluations_executed": 1,
        "dip6d_lock_sha256": sha256_file(lock_6d_path)[:16],
        "east_tennant_lock_sha256": sha256_file(et_lock_path)[:16],
    }

    if require_planb:
        for tag, lock_name, res_name in (
            ("b1", "BLIND_B1_LOCAL6S_LOCK.json", "b1_local6s_results.json"),
            ("b2", "BLIND_B2_HINGE7D_LOCK.json", "b2_hinge7d_results.json"),
            ("b3", "BLIND_B3_TWORHO8D_LOCK.json", "b3_tworho8d_results.json"),
        ):
            lp = RESULTS_DIR / lock_name
            rp = RESULTS_DIR / res_name
            l_sha = sha256_file(lp)
            l_obj = json.loads(lp.read_text(encoding="utf-8"))
            r_obj = json.loads(rp.read_text(encoding="utf-8"))
            r_txt = rp.read_text(encoding="utf-8")
            if l_sha not in r_txt:
                raise AssertionError(f"{res_name} does not cross-reference exact SHA-256 of {lock_name} ({l_sha})!")

            if tag == "b3":
                if l_sha != EXPECTED_B3_LOCK_SHA256:
                    raise AssertionError(f"Plan B3 lock SHA-256 mismatch: {l_sha} != {EXPECTED_B3_LOCK_SHA256}")
                anti_b3 = l_obj["strict_blind_anti_leakage"]
                if anti_b3.get("subsurface_ground_truth_accessed") is not False:
                    raise AssertionError("Plan B3 lock reports subsurface ground truth access!")
                if anti_b3.get("blind_borehole_truth_read_before_lock") is not False:
                    raise AssertionError("Plan B3 lock reports borehole truth read before lock!")
                audit_b3 = r_obj["anti_leakage_audit_trail"]
                if audit_b3["blind_b3_tworho8d_lock_sha256"] != l_sha:
                    raise AssertionError("Plan B3 lock SHA-256 mismatch inside anti_leakage_audit_trail!")
                if not audit_b3.get("strict_chronological_blind_order_verified"):
                    raise AssertionError("Plan B3 strict_chronological_blind_order_verified is False!")
                t_freeze = _parse_iso_utc(audit_b3["utc_training_frozen"])
                t_lock = _parse_iso_utc(audit_b3["utc_posterior_locked_blind"])
                t_unseal = _parse_iso_utc(audit_b3["utc_borehole_unsealed"])
                if not (t_freeze < t_lock < t_unseal):
                    raise AssertionError("Plan B3 UTC timestamps violate freeze < lock < unseal ordering!")

            for b_key in ("prior_bounds_b1", "bounds_b1", "bounds_7d", "bounds_8d", "prior_bounds", "bounds"):
                if b_key in l_obj and isinstance(l_obj[b_key], list):
                    b_arr = np.asarray(l_obj[b_key], dtype=np.float64)
                    if tag == "b1":
                        _assert_close("Plan B1 dip prior mean", 0.5 * (b_arr[5, 0] + b_arr[5, 1]), 0.0, tol=1.0e-12)
                    elif tag == "b2":
                        _assert_close("Plan B2 x_hinge prior mean", 0.5 * (b_arr[0, 0] + b_arr[0, 1]), 0.0, tol=1.0e-12)
                        _assert_close("Plan B2 alpha_E prior mean", 0.5 * (b_arr[5, 0] + b_arr[5, 1]), 0.0, tol=1.0e-12)
                        _assert_close("Plan B2 alpha_W prior mean", 0.5 * (b_arr[6, 0] + b_arr[6, 1]), 0.0, tol=1.0e-12)
                    else:
                        _assert_close("Plan B3 x_hinge prior mean", 0.5 * (b_arr[0, 0] + b_arr[0, 1]), 0.0, tol=1.0e-12)
                        _assert_close("Plan B3 alpha_E prior mean", 0.5 * (b_arr[6, 0] + b_arr[6, 1]), 0.0, tol=1.0e-12)
                        _assert_close("Plan B3 alpha_W prior mean", 0.5 * (b_arr[7, 0] + b_arr[7, 1]), 0.0, tol=1.0e-12)
                    break
            out[f"plan_{tag}_lock_sha256"] = l_sha[:16]

    return out


def verify_suite_3_bijections_and_rac_mdn() -> dict[str, Any]:
    """Suite 3: Verify 5-D/6-D/7-D/8-D Jacobian slogdet (< 1e-9), conformal coverage, and RAC-MDN equivariance."""
    rng = np.random.default_rng(20261221)
    max_rt_err = 0.0
    max_fd_slogdet_err = 0.0

    for bnd in (BOUNDS_5D_SYNTH, BOUNDS_6D_PLANAR, BOUNDS_6D_LOCAL6S, BOUNDS_7D_HINGE, BOUNDS_8D_TWORHO):
        u = rng.uniform(0.06, 0.94, size=(12, len(bnd)))
        th = bnd[:, 0] + (bnd[:, 1] - bnd[:, 0]) * u
        y, lj = encode_bounded_logit(th, bnd)
        th_rt = _to_numpy_f64(decode_bounded_logit(y, bnd))
        lj_np = _to_numpy_f64(lj)
        max_rt_err = max(max_rt_err, float(np.max(np.abs(th_rt - th))))
        for i in range(len(th)):
            fd_lj = central_fd_log_abs_det_jac(th[i], bnd)
            max_fd_slogdet_err = max(max_fd_slogdet_err, abs(float(lj_np[i]) - fd_lj))

    if max_rt_err >= 1.0e-11:
        raise AssertionError(f"Bounded-logit round-trip error {max_rt_err:.2e} >= 1e-11")
    if max_fd_slogdet_err >= 1.0e-9:
        raise AssertionError(f"Analytical vs central-FD slogdet error {max_fd_slogdet_err:.2e} >= 1e-9")

    # Verify Z2 reflection involution on 5-D, 6-D, 7-D, and 8-D parameter vectors
    for d in (5, 6, 7, 8):
        vec = rng.normal(size=(4, d))
        if float(np.max(np.abs(_to_numpy_f64(mirror_reflect_theta(mirror_reflect_theta(vec))) - vec))) != 0.0:
            raise AssertionError(f"{d}-D mirror_reflect_theta failed Z2 involution!")

    # Pure-NumPy split-conformal, CRPS, and calibrated threshold checks (always executed)
    cal_d = rng.normal(loc=850.0, scale=45.0, size=(128, 400))
    cal_y = rng.normal(loc=850.0, scale=65.0, size=(128,))
    q_c = fit_split_conformal_95(cal_d, cal_y)
    lo_c, hi_c = apply_split_conformal_95(cal_d, q_c)
    cov_95 = float(np.mean((cal_y >= lo_c) & (cal_y <= hi_c)))
    if cov_95 < 0.95:
        raise AssertionError(f"Split-conformal empirical calibration coverage {cov_95:.4f} < 0.95")
    _ = empirical_crps_1d(813.96, cal_d[0])
    _ = fit_calibrated_llr_threshold(np.array([-1.1, -0.3, 0.4, 1.2]), np.array([-1.0, -1.0, 1.0, 1.0]))

    if not TORCH_AVAILABLE or torch is None:
        return {
            "torch_available": False,
            "max_roundtrip_err": max_rt_err,
            "max_fd_slogdet_err": max_fd_slogdet_err,
            "split_conformal_cal_coverage": cov_95,
            "z2_equivariance_err": None,
        }

    expected_params = {
        5: (198339, 148719),
        6: (287049, 286168),
        7: (293625, 293400),
        8: (318243, 309872),
    }
    z2_errs: dict[str, float] = {}
    for d, bnd, c_in, n_st, check_z2 in (
        (5, BOUNDS_5D_SYNTH, 6, 9, True),
        (6, BOUNDS_6D_PLANAR, 12, 10, True),
        (7, BOUNDS_7D_HINGE, 12, 10, True),
        (8, BOUNDS_8D_TWORHO, 12, 10, False),
    ):
        torch.manual_seed(400 + d)
        rac = RACMDN(param_dim=d).eval()
        ss = SingleStreamMDN(param_dim=d).eval()
        n_rac_p = sum(p.numel() for p in rac.parameters())
        n_ss_p = sum(p.numel() for p in ss.parameters())
        exp_rac_p, exp_ss_p = expected_params[d]
        if n_rac_p != exp_rac_p or n_ss_p != exp_ss_p:
            raise AssertionError(
                f"{d}-D parameter count mismatch: got RAC={n_rac_p}, SS={n_ss_p}; expected RAC={exp_rac_p}, SS={exp_ss_p}"
            )
        x = torch.randn(3, c_in, 9, n_st)
        st = torch.linspace(-4500.0, 4500.0, n_st)
        u1 = rng.uniform(0.15, 0.85, size=(3, d))
        u2 = rng.uniform(0.15, 0.85, size=(3, d))
        th1 = bnd[:, 0] + (bnd[:, 1] - bnd[:, 0]) * u1
        th2 = bnd[:, 0] + (bnd[:, 1] - bnd[:, 0]) * u2
        y1, _ = encode_bounded_logit(th1, bnd)

        with torch.no_grad():
            out_pos = rac(x, station_m=st)
            chol = out_pos[2].double()
            if float((chol - torch.tril(chol)).abs().max()) != 0.0:
                raise AssertionError(f"{d}-D Cholesky factor is not strictly lower triangular!")
            if float(chol.diagonal(dim1=-2, dim2=-1).min()) < 0.045 - 1.0e-7:
                raise AssertionError(f"{d}-D Cholesky diagonal floor violated!")
            if check_z2:
                y1_ref, _ = encode_bounded_logit(mirror_reflect_theta(th1), bnd)
                x_ref, st_ref = mirror_reflect_observation(x, st)
                out_ref = rac(x_ref, station_m=st_ref)
                eq_err = float((mdn_log_density(out_pos, y1) - mdn_log_density(out_ref, y1_ref)).abs().max())
                if eq_err >= 1.0e-5:
                    raise AssertionError(f"{d}-D Z2 reflection equivariance error {eq_err:.2e} >= 1e-5")
                z2_errs[f"{d}D"] = eq_err

        d_ab = score_candidate_pair([rac, ss], x, th1, th2, bnd, station_m=st)
        d_ba = score_candidate_pair([rac, ss], x, th2, th1, bnd, station_m=st)
        if float(np.max(np.abs(d_ab + d_ba))) >= 1.0e-12:
            raise AssertionError(f"{d}-D candidate pair swap antisymmetry violated!")

    # Verify differentiable 7-D & 8-D CRPS backward passes
    for d_crps, bnd_crps in ((7, BOUNDS_7D_HINGE), (8, BOUNDS_8D_TWORHO)):
        rac_d = RACMDN(param_dim=d_crps, in_channels=12, n_freq=9, n_stations=10)
        loss_d = joint_basal_crps_loss(
            rac_d(torch.randn(2, 12, 9, 10)),
            torch.full((2, 10), 900.0, dtype=torch.float64),
            bnd_crps,
            station_x_m=torch.linspace(-5000.0, 4800.0, 10, dtype=torch.float64),
        )
        loss_d.backward()

    return {
        "torch_available": True,
        "max_roundtrip_err": max_rt_err,
        "max_fd_slogdet_err": max_fd_slogdet_err,
        "split_conformal_cal_coverage": cov_95,
        "z2_equivariance_err": z2_errs,
    }


def verify_suite_4_backus_identities() -> dict[str, Any]:
    """Suite 4: Verify 2-D Backus Voigt-Reuss bounds, 1-D limits, and exact Q conservation across m=1,2,4,8."""
    bk = verify_backus_identities()
    if not bk["voigt_reuss_bounds_satisfied"]:
        raise AssertionError("2-D Backus Voigt-Reuss bounds violated!")
    for key in ("horiz_sheet_xx_err", "horiz_sheet_zz_err", "vert_dike_xx_err", "vert_dike_zz_err"):
        if bk[key] >= 1.0e-14:
            raise AssertionError(f"Backus 1-D limit identity failed on {key}: {bk[key]:.2e}")
    max_q_err = max(float(v) for v in bk["hinge7d_subcell_q_rel_err"].values())
    max_q8_err = max(float(v) for v in bk["tworho8d_subcell_q_rel_err"].values())
    red_err = float(bk["tworho8d_vs_7d_reduction_err"])
    if max_q_err >= 1.0e-13 or max_q8_err >= 1.0e-13:
        raise AssertionError(f"Sub-cell multi-grid Q conservation error exceeded 1e-13: 7D={max_q_err:.2e}, 8D={max_q8_err:.2e}")
    if red_err >= 1.0e-15:
        raise AssertionError(f"8-D to 7-D Backus reduction error {red_err:.2e} >= 1e-15")
    return {
        "voigt_reuss_ok": True,
        "max_hinge7d_subcell_q_rel_err": max_q_err,
        "max_tworho8d_subcell_q_rel_err": max_q8_err,
        "tworho8d_vs_7d_reduction_err": red_err,
    }


def verify_suite_5_forward_solver() -> dict[str, Any]:
    """Suite 5: Verify 2-D MT sparse TE/TM solver vs 1-D Wait analytical formula and NodalSchurPlan2D."""
    mesh = build_nested_mt2d_mesh(refinement_m=1)
    freqs = np.array([0.3, 3.0, 30.0], dtype=np.float64)
    rx = np.linspace(-3000.0, 3000.0, 5, dtype=np.float64)
    nx, nz = len(mesh.hx), len(mesh.hz)
    sig_col = np.where(mesh.z_centers[None, :] < 0.0, 0.01, 1.0e-8)
    sig_2d = np.broadcast_to(sig_col, (nx, nz)).copy()

    z_2d = solve_mt2d_te_tm_sparse(mesh, freqs, rx, sig_2d, sig_2d, sig_2d)
    z_1d = analytical_1d_layered_mt_impedance(freqs, [], [100.0])[:, None, None]
    rel_te = float(np.max(np.abs(z_2d[:, :, 0:1] - z_1d) / np.abs(z_1d)))
    rel_tm = float(np.max(np.abs(z_2d[:, :, 1:2] - z_1d) / np.abs(z_1d)))
    if rel_te >= 5.0e-3 or rel_tm >= 5.0e-3:
        raise AssertionError(f"2-D sparse TE/TM vs 1-D Wait error exceeded tolerance: TE={rel_te:.3e}, TM={rel_tm:.3e}")

    plan = NodalSchurPlan2D(10, 12, device="cpu")
    if TORCH_AVAILABLE and torch is not None:
        diag = torch.full((2, 120), 4.0 + 0.4j, dtype=torch.complex128)
        h_ed = torch.full((2, 119), -1.0 + 0.0j, dtype=torch.complex128)
        v_ed = torch.full((2, 108), -1.0 + 0.0j, dtype=torch.complex128)
        rhs = torch.ones((2, 120), dtype=torch.complex128)
        _, rel_res = plan.solve_batch(diag, h_ed, v_ed, rhs)
        max_schur_res = float(rel_res.max())
    else:
        diag_np = np.full((2, 120), 4.0 + 0.4j, dtype=np.complex128)
        h_np = np.full((2, 119), -1.0 + 0.0j, dtype=np.complex128)
        v_np = np.full((2, 108), -1.0 + 0.0j, dtype=np.complex128)
        rhs_np = np.ones((2, 120), dtype=np.complex128)
        _, rel_res_np = plan.solve_batch(diag_np, h_np, v_np, rhs_np)
        max_schur_res = float(np.max(rel_res_np))
    if max_schur_res >= 1.0e-13:
        raise AssertionError(f"NodalSchurPlan2D relative residual {max_schur_res:.2e} >= 1e-13")

    return {"te_vs_wait1d_rel_err": rel_te, "tm_vs_wait1d_rel_err": rel_tm, "schur_rel_res": max_schur_res}


def verify_suite_6_tables_1_to_4(require_planb: bool = True) -> dict[str, Any]:
    """Suite 6: Cross-verify exact numerical values reported in Manuscript Tables I-IV (including Plan B1/B2/B3)."""
    # --- Table I: 128-group i.i.d. paired decisions (paired_regression_summary.csv) ---
    with (RESULTS_DIR / "paired_regression_summary.csv").open("r", encoding="utf-8") as fh:
        pair_rows = {(r["benchmark"], r["scenario"], r["rule"], r["arm"]): r for r in csv.DictReader(fh)}

    r_f_aug = pair_rows[("cross128", "iid_rho_0.0", "fixed_F", "aug")]
    r_f_hard = pair_rows[("cross128", "iid_rho_0.0", "fixed_F", "hard")]
    r_f_soft = pair_rows[("cross128", "iid_rho_0.0", "fixed_F", "Soft(odds)")]
    r_v_aug = pair_rows[("cross128", "iid_rho_0.0", "variable_V", "aug")]
    r_v_soft = pair_rows[("cross128", "iid_rho_0.0", "variable_V", "Soft(odds)")]

    _assert_close("Table I Fixed Analytic", float(r_f_soft["analytic_optimal"]) * 100.0, 75.640, tol=1.0e-3)
    _assert_close("Table I Fixed Aug", float(r_f_aug["balanced"]) * 100.0, 70.261, tol=1.0e-3)
    _assert_close("Table I Fixed Hard", float(r_f_hard["balanced"]) * 100.0, 71.317, tol=1.0e-3)
    _assert_close("Table I Fixed Soft", float(r_f_soft["balanced"]) * 100.0, 71.265, tol=1.0e-3)
    _assert_close("Table I Variable Analytic", float(r_v_soft["analytic_optimal"]) * 100.0, 69.987, tol=1.0e-3)
    _assert_close("Table I Variable Aug", float(r_v_aug["balanced"]) * 100.0, 63.425, tol=1.0e-3)
    _assert_close("Table I Variable Soft", float(r_v_soft["balanced"]) * 100.0, 65.332, tol=1.0e-3)

    # --- Fig. 6 / Section III-H: Three-grid template-mismatch bias (three_grid_full128_summary.csv) ---
    with (RESULTS_DIR / "three_grid_full128_summary.csv").open("r", encoding="utf-8") as fh:
        tg_rows = {
            (r["section"], r["grid_or_pair"], r["layout_or_survey"], r["rule_or_setting"], r["measure"]): r
            for r in csv.DictReader(fh)
        }
    _assert_close(
        "Three-grid 1->4 F pro-deep bias",
        float(tg_rows[("cross_mesh_pair", "1->4", "regular", "F", "deep_minus_shallow")]["mean"]),
        8.782,
        tol=2.0e-3,
    )
    _assert_close(
        "Three-grid 2->4 F pro-deep bias",
        float(tg_rows[("cross_mesh_pair", "2->4", "regular", "F", "deep_minus_shallow")]["mean"]),
        2.835,
        tol=2.0e-3,
    )

    # --- Table II: 1,536 ordinary holdout basal-depth predictions (continuous_regression_summary.csv) ---
    with (RESULTS_DIR / "continuous_regression_summary.csv").open("r", encoding="utf-8") as fh:
        cont_rows = {(r["ensemble"], r["arm"]): r for r in csv.DictReader(fh)}

    c_unt = cont_rows[("12_member_12201_12212", "Untuned(scratch)")]
    c_aug = cont_rows[("12_member_12201_12212", "aug")]
    c_hard = cont_rows[("12_member_12201_12212", "hard")]
    c_soft = cont_rows[("12_member_12201_12212", "Soft(odds)")]
    _assert_close("Table II Untuned CRPS", float(c_unt["crps_m"]), 86.944, tol=1.0e-3)
    _assert_close("Table II Aug CRPS", float(c_aug["crps_m"]), 87.106, tol=1.0e-3)
    _assert_close("Table II Hard CRPS", float(c_hard["crps_m"]), 86.828, tol=1.0e-3)
    _assert_close("Table II Soft CRPS", float(c_soft["crps_m"]), 86.801, tol=1.0e-3)
    _assert_close("Table II Soft Cov95", float(c_soft["coverage95_pct"]), 95.573, tol=2.0e-3)

    # --- Table III: Single-shot blind correlated-noise evaluation (BLIND_TEST_OFFICIAL_RESULTS.json) ---
    blind_v3 = json.loads((RESULTS_DIR / "BLIND_TEST_OFFICIAL_RESULTS.json").read_text(encoding="utf-8"))
    desig = blind_v3["primary_designations"]
    ens_pair_rac = desig["paired_candidate"]["ensemble"] if isinstance(desig["paired_candidate"], dict) else desig["paired_candidate"]
    ens_pair_ss_retr = (
        desig["paired_retrained_same_noise_baseline"]["ensemble"]
        if isinstance(desig["paired_retrained_same_noise_baseline"], dict)
        else desig["paired_retrained_same_noise_baseline"]
    )
    ens_pair_ss_froz = (
        desig["paired_frozen_v1_baseline"]["ensemble"]
        if isinstance(desig["paired_frozen_v1_baseline"], dict)
        else desig["paired_frozen_v1_baseline"]
    )
    ens_cont_rac = (
        desig["continuous_candidate"]["ensemble"]
        if isinstance(desig["continuous_candidate"], dict)
        else desig["continuous_candidate"]
    )

    p_sum = {
        (r["ensemble"], r["scenario"], r["rule"], r["threshold_mode"]): r
        for r in blind_v3["paired_blind_summary"]
    }
    o_ref = {(r["scenario"], r["rule"], r["reference_method"]): r for r in blind_v3["paired_blind_oracle_references"]}
    c_sum = {(r["ensemble"], r["scenario"], r["stratum"]): r for r in blind_v3["continuous_blind_summary"]}

    _assert_close("Table III Diag LLR varphi=0.8", float(o_ref[("rho_0.8", "F", "misspecified_iid_llr")]["balanced_acc"]) * 100.0, 66.59, tol=0.02)
    _assert_close("Table III Oracle LLR varphi=0.8", float(o_ref[("rho_0.8", "F", "oracle_known_cov_llr")]["balanced_acc"]) * 100.0, 76.89, tol=0.02)
    _assert_close("Table III Frozen Single-stream varphi=0.8", float(p_sum[(ens_pair_ss_froz, "rho_0.8", "F", "calibrated_ccal")]["balanced_acc"]) * 100.0, 63.78, tol=0.02)
    _assert_close("Table III Retrained Single-stream varphi=0.8", float(p_sum[(ens_pair_ss_retr, "rho_0.8", "F", "calibrated_ccal")]["balanced_acc"]) * 100.0, 69.40, tol=0.02)
    _assert_close("Table III RAC-MDN varphi=0.8 (hat_c)", float(p_sum[(ens_pair_rac, "rho_0.8", "F", "calibrated_ccal")]["balanced_acc"]) * 100.0, 71.44, tol=0.02)
    _assert_close("Table III RAC-MDN varphi=0.8 (c=0)", float(p_sum[(ens_pair_rac, "rho_0.8", "F", "raw_c0")]["balanced_acc"]) * 100.0, 70.88, tol=0.02)
    _assert_close("Table III RAC-MDN K_SE (hat_c)", float(p_sum[(ens_pair_rac, "K_SE", "F", "calibrated_ccal")]["balanced_acc"]) * 100.0, 69.16, tol=0.02)
    _assert_close("Table III RAC-MDN Cont CRPS varphi=0", float(c_sum[(ens_cont_rac, "rho_0.0", "all")]["crps_m"]), 79.54, tol=0.02)
    _assert_close("Table III RAC-MDN Cont CRPS varphi=0.8", float(c_sum[(ens_cont_rac, "rho_0.8", "all")]["crps_m"]), 72.13, tol=0.02)

    # --- Table IV (5-D + 6-D Full-Line + East Tennant + Plan B1, B2 & B3) ---
    res_5d = json.loads((RESULTS_DIR / "field_mdn_results.json").read_text(encoding="utf-8"))
    b5 = res_5d["borehole_ground_truth_evaluation"]
    _assert_close("Table IV 5-D RAC-MDN 78B-32 CRPS", float(b5["secondary_borehole_checks"]["well_78B_32_updip_m"]["dual_branch_v3_soft"]["crps_m"]), 239.59, tol=0.1)
    _assert_close("Table IV 5-D Single-stream 78B-32 CRPS", float(b5["secondary_borehole_checks"]["well_78B_32_updip_m"]["classic_mdn_soft"]["crps_m"]), 242.60, tol=0.1)
    _assert_close("Table IV 5-D RAC-MDN 58-32 CRPS", float(b5["ensembles"]["dual_branch_v3"]["soft"]["crps_vs_b_well_m"]), 380.71, tol=0.1)

    res_6d = json.loads((RESULTS_DIR / "dip6d_borehole_results.json").read_text(encoding="utf-8"))
    _assert_close("Table IV 6-D Full-Line Dip Median", float(res_6d["alpha_median_deg"]), 11.9, tol=0.15)
    _assert_close("Table IV 6-D Full-Line Soft 10-stn nRMS", float(res_6d["posterior_predictive_edi_fit_6d"]["rac_v3_6d_soft_deepguard_5s_rms_all_10stn"]), 3.26, tol=0.02)
    _assert_close("Table IV 6-D Full-Line Cont 10-stn nRMS", float(res_6d["posterior_predictive_edi_fit_6d"]["rac_v3_6d_cont_crps_5s_rms_all_10stn"]), 3.32, tol=0.02)

    sm = json.loads((RESULTS_DIR / "simpeg_smooth_summary.json").read_text(encoding="utf-8"))
    _assert_close("Utah FORGE Smooth FWHM", float(sm["inversion_3A_joint_te_tm"]["smearing_audit_well_58_32"]["smearing_gradient_fwhm_width_m"]), 1024.63, tol=0.05)

    et = json.loads((RESULTS_DIR / "east_tennant_corroboration.json").read_text(encoding="utf-8"))
    _assert_close("East Tennant NDIBK02 TVD", float(et["borehole_ground_truth_and_locked_pair_evaluation"]["b_well_tvd_bgl_m"]), 161.48, tol=0.02)
    _assert_close("East Tennant m=2 Backus P(A)", float(et["real_data_q_conserved_llr_summary"]["r2_backus_63648_cells"]["P_A_vs_F_full10_dof_cal"]) * 100.0, 94.16, tol=0.05)

    summary_out: dict[str, Any] = {
        "table_I_soft_F_pct": 71.265,
        "table_II_soft_crps_m": 86.801,
        "table_III_rac_mdn_varphi0p8_pct": 71.44,
        "table_III_rac_mdn_crps_0_0p8_m": [79.54, 72.13],
        "east_tennant_ndibk02_prob_A_pct": 94.16,
    }

    if require_planb:
        b1_res = json.loads((RESULTS_DIR / "b1_local6s_results.json").read_text(encoding="utf-8"))
        b2_res = json.loads((RESULTS_DIR / "b2_hinge7d_results.json").read_text(encoding="utf-8"))
        b3_res = json.loads((RESULTS_DIR / "b3_tworho8d_results.json").read_text(encoding="utf-8"))
        tab4_stats = json.loads((RESULTS_DIR / "planb_bootstrap_and_conformal_stats.json").read_text(encoding="utf-8"))

        e_b1 = b1_res["ensembles_b1"]["rac_mdn_5s"]
        _assert_close("Table IV Plan B1 78B-32 z50", float(e_b1["well_78B_32_813p96m"]["z_50_median_m"]), 441.67, tol=0.1)
        _assert_close("Table IV Plan B1 78B-32 CRPS", float(e_b1["well_78B_32_813p96m"]["crps_m"]), 341.70, tol=0.1)
        _assert_close("Table IV Plan B1 58-32 z50", float(e_b1["well_58_32_961p36m"]["z_50_median_m"]), 494.4, tol=0.2)
        _assert_close("Table IV Plan B1 58-32 CRPS", float(e_b1["well_58_32_961p36m"]["crps_m"]), 438.8, tol=0.2)
        _assert_close("Table IV Plan B1 P(alpha>0)", float(e_b1["alpha_deg_posterior"]["prob_alpha_gt_0"]) * 100.0, 99.96, tol=0.05)
        _assert_close("Table IV Plan B1 east6 nRMS", float(e_b1["east6_posterior_predictive_nrms"]["east6_nrms_posterior_median_model_ss"]), 3.19, tol=0.02)

        e_b2 = b2_res["ensembles_7d"]["rac_mdn_7d_5s"]
        _assert_close("Table IV Plan B2 78B-32 CI95 high", float(e_b2["well_78B_32_813p96m"]["conformal_ci95_m"][1]), 860.61, tol=0.15)
        if not e_b2["well_78B_32_813p96m"]["contains_in_conformal_95ci"]:
            raise AssertionError("Plan B2 7-D RAC-MDN conformal 95% CI failed to bracket Well 78B-32!")
        _assert_close("Table IV Plan B2 10-stn nRMS", float(b2_res["posterior_predictive_edi_fit_7d"]["ensembles"]["rac_mdn_7d_5s"]["nrms_all_10stn"]), 2.572, tol=0.01)
        _assert_close("Table IV Plan B2 east6 nRMS", float(b2_res["posterior_predictive_edi_fit_7d"]["ensembles"]["rac_mdn_7d_5s"]["nrms_east_forge_6stn"]), 2.717, tol=0.01)

        # Plan B3 (8-D Two-Domain Resistivity + Hinged Listric Ramp) exact verification
        e_b3 = b3_res["ensembles_8d"]["rac_mdn_8d_3s"]
        _assert_close("Table IV Plan B3 78B-32 z50", float(e_b3["well_78B_32_813p96m"]["z_median_m"]), 501.24, tol=0.1)
        _assert_close("Table IV Plan B3 78B-32 CI95 low", float(e_b3["well_78B_32_813p96m"]["conformal_ci95_m"][0]), 185.62, tol=0.1)
        _assert_close("Table IV Plan B3 78B-32 CI95 high", float(e_b3["well_78B_32_813p96m"]["conformal_ci95_m"][1]), 2368.78, tol=0.15)
        _assert_close("Table IV Plan B3 78B-32 CRPS", float(e_b3["well_78B_32_813p96m"]["crps_m"]), 190.04, tol=0.1)
        _assert_close("Table IV Plan B3 58-32 z50", float(e_b3["well_58_32_961p36m"]["z_median_m"]), 575.95, tol=0.1)
        _assert_close("Table IV Plan B3 58-32 CI95 low", float(e_b3["well_58_32_961p36m"]["conformal_ci95_m"][0]), 190.27, tol=0.1)
        _assert_close("Table IV Plan B3 58-32 CI95 high", float(e_b3["well_58_32_961p36m"]["conformal_ci95_m"][1]), 2299.91, tol=0.15)
        _assert_close("Table IV Plan B3 58-32 CRPS", float(e_b3["well_58_32_961p36m"]["crps_m"]), 237.44, tol=0.1)
        if not (e_b3["well_78B_32_813p96m"]["contains_in_conformal_95ci"] and e_b3["well_58_32_961p36m"]["contains_in_conformal_95ci"]):
            raise AssertionError("Plan B3 8-D RAC-MDN conformal 95% CIs failed to bracket both Wells 78B-32 and 58-32!")
        _assert_close("Table IV Plan B3 rho_E median", float(e_b3["rho_east_domain_posterior"]["rho_east_ohmm_median"]), 2.767, tol=0.01)
        _assert_close("Table IV Plan B3 rho_W median", float(e_b3["rho_west_domain_posterior"]["rho_west_ohmm_median"]), 1.584, tol=0.01)
        _assert_close("Table IV Plan B3 P(rho_E > rho_W)", float(e_b3["two_domain_resistivity_contrast"]["prob_rho_east_gt_rho_west"]) * 100.0, 93.76, tol=0.05)
        _assert_close("Table IV Plan B3 alpha_E median", float(e_b3["alpha_east_deg_posterior"]["median"]), 10.67, tol=0.1)
        _assert_close("Table IV Plan B3 P(alpha_E > 0)", float(e_b3["alpha_east_deg_posterior"]["prob_gt_0"]) * 100.0, 93.08, tol=0.05)
        _assert_close("Table IV Plan B3 10-stn nRMS", float(b3_res["posterior_predictive_edi_fit_8d"]["ensembles"]["rac_mdn_8d_3s"]["nrms_all_10stn"]), 2.703, tol=0.01)
        _assert_close("Table IV Plan B3 Q-pair P(A)", float(b3_res["real_field_8d_q_candidate_pair_comparison"]["scores"]["rac_mdn_8d_3s"]["post_prob_A_raw"]) * 100.0, 99.79, tol=0.02)
        _assert_close("Table IV Plan B3 Backus LLR", float(b3_res["real_field_8d_q_candidate_pair_comparison"]["backus_2d_forward_llr_A_minus_BF"]), 448.32, tol=0.05)

        # Cross-verify SHA-256 linkage across B1, B2, B3, and Table IV stats ledger
        stats_raw = (RESULTS_DIR / "planb_bootstrap_and_conformal_stats.json").read_text(encoding="utf-8")
        b1_sha = sha256_file(RESULTS_DIR / "b1_local6s_results.json")
        b2_sha = sha256_file(RESULTS_DIR / "b2_hinge7d_results.json")
        if b1_sha not in stats_raw or b2_sha not in stats_raw:
            raise AssertionError("planb_bootstrap_and_conformal_stats.json does not match B1/B2 result SHA-256 digests!")
        b3_trail = b3_res["anti_leakage_audit_trail"]
        if b3_trail["locked_v4_b1_local6s_results_sha256"] != b1_sha or b3_trail["locked_v4_b2_hinge7d_results_sha256"] != b2_sha:
            raise AssertionError("b3_tworho8d_results.json SHA-256 linkage to B1/B2 results mismatch!")

        _ = tab4_stats
        summary_out["plan_b1_78b_b50_m"] = 441.7
        summary_out["plan_b2_10stn_nrms"] = 2.572
        summary_out["plan_b3_b50_78b_58_m"] = [501.2, 576.0]
        summary_out["plan_b3_crps_78b_58_m"] = [190.0, 237.4]
        summary_out["plan_b3_prob_rhoE_gt_rhoW_pct"] = 93.76
        summary_out["plan_b3_q_pair_prob_A_pct"] = 99.79
        summary_out["plan_b1_b2_b3_and_table_IV_verified"] = True

    return summary_out


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--prelim"]
    require_planb = "--prelim" not in sys.argv[1:]
    cmd = args[0].lower() if args else "verify"
    if cmd not in ("verify", "all", "check"):
        print("Usage: python -B reproduce.py verify")
        return 2

    t0 = time.perf_counter()
    print("=== MT-compensated-conductor-RAC-MDN Offline Reproduction Verifier ===")

    s1 = verify_suite_1_manifest(require_planb=require_planb)
    print(f"  [PASS] Suite 1 — SHA-256 Manifest & Ledgers: {s1['manifest_files_verified']} files verified")

    s2 = verify_suite_2_blind_locks(require_planb=require_planb)
    print(f"  [PASS] Suite 2 — Pre-Unseal Blind Chronology & Symmetric Priors: {s2}")

    s3 = verify_suite_3_bijections_and_rac_mdn()
    if s3["torch_available"]:
        print(
            f"  [PASS] Suite 3 — 5D/6D/7D/8D Bounded-Logit slogdet ({s3['max_fd_slogdet_err']:.2e}) "
            f"& RAC-MDN Z2 Equivariance ({s3['z2_equivariance_err']['7D']:.2e})"
        )
    else:
        print(
            f"  [PASS] Suite 3 — 5D/6D/7D/8D Bounded-Logit slogdet ({s3['max_fd_slogdet_err']:.2e}) "
            f"& Conformal Calibration (cov95={s3['split_conformal_cal_coverage']:.4f})"
        )
        print("  [NOTE] Suite 3 — RACMDN neural forward equivariance skipped (install torch to run neural layer check)")

    s4 = verify_suite_4_backus_identities()
    print(
        f"  [PASS] Suite 4 — 2-D Directional Backus & Multi-Grid Q Conservation "
        f"(7D |dQ|/Q = {s4['max_hinge7d_subcell_q_rel_err']:.2e}, 8D |dQ|/Q = {s4['max_tworho8d_subcell_q_rel_err']:.2e})"
    )

    s5 = verify_suite_5_forward_solver()
    print(
        f"  [PASS] Suite 5 — 2-D MT Sparse & Schur Forward Parity "
        f"(TE={s5['te_vs_wait1d_rel_err']:.2e}, TM={s5['tm_vs_wait1d_rel_err']:.2e}, Schur={s5['schur_rel_res']:.2e})"
    )

    s6 = verify_suite_6_tables_1_to_4(require_planb=require_planb)
    print(f"  [PASS] Suite 6 — Manuscript Tables I-IV Numerical Cross-Verification: {s6}")

    elapsed = time.perf_counter() - t0
    if elapsed >= 15.0:
        raise RuntimeError(f"Runtime budget exceeded: {elapsed:.2f} s >= 15.0 s")
    print(f"=== ALL 6 VERIFICATION SUITES PASSED IN {elapsed:.2f} s (< 15 s gate) | EXIT 0 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
