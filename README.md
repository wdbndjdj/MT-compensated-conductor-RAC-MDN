# Distinguishing Compensated Conductor Depths in 2-D Magnetotelluric Inversion

Open-science source code, 2-D directional Backus homogenization operators, spectral-curvature mixture density networks (`RAC-MDN` supporting 5-D, 6-D, 7-D, and 8-D full-Cholesky heads), pre-unseal SHA-256 blind posterior locks, and single-command offline reproduction verifier accompanying the manuscript:

> **Hanlin Wu** (2026). *Distinguishing compensated conductor depths in 2-D magnetotelluric inversion*. College of Geo-Exploration Science and Technology, Jilin University, Changchun 130026, China (`wuhl2325@mails.jlu.edu.cn`).

- **Public GitHub Repository**: <https://github.com/wdbndjdj/MT-compensated-conductor-RAC-MDN>
- **Software Licence**: MIT License (`LICENSE`); upstream public field datasets carry `CC-BY-4.0` attribution (`DATA_AND_RIGHTS.md`).

---

## 1. Unified Four-Stage Scientific Storyline

This repository implements and verifies all four linked stages answering **when broadband 2-D magnetotelluric soundings can distinguish a conductor's basal depth $b$ from a deeper $Q$-conserved alternative**:

1. **Stage I — Intrinsic Diffusive Screening & 2-D Sub-Cell Backus Discretization (`Sections II-A..C, III-A, D, F, H`)**: Factorial decomposition across `[A, F, T, W, V]` proves roof uplift (`−6.54 pp`, `2.99x` whitened leverage) dominates lateral narrowing (`+0.89 pp`, net `V − F = −5.65 pp`), while coarse cell-center staircase discretization (`m = 1 -> 4`) induces a `+8.78 pp` first-order odd pro-deep bias cured by analytical 2-D directional sub-cell Backus homogenization ($\nu_{\mathrm{cell}} \in [0, 1]$).
2. **Stage II — Pairwise Density-Ratio Supervision vs Continuous Calibration (`Sections II-D..G, III-B..D, G`)**: Rao–Blackwellized `Soft` pairwise odds supervision improves unseen `Fixed F` accuracy (`+1.004 pp` over reflection augmentation, `+2.301 pp` over `RealNVP`) and separates ranking (`AUC`) from threshold calibration ($\hat{c}$), while `Control C1` establishes two-track separation between local pair discrimination and global continuous `CRPS`, and multi-host Maxwell similitude enforces exact $f/\kappa$ simulation.
3. **Stage III — Dual-Branch `RAC-MDN` Under Unknown Correlated Noise (`Sections II-H, III-E, I`)**: Combining a norm-free spatial residual branch, a 19-channel spectral-curvature branch ($\Delta_f u, \Delta_f^2 u, \Delta_f^4 u$) gated by cross-station coherence, and an unnormalized conductance bypass achieves `71.44%` accuracy (`72.13 m` CRPS) at strong $\mathrm{AR}(1)$ correlation $\varphi = 0.8$ and `69.16%` (surpassing diagonal LLR `66.88%`) on unseen squared-exponential covariance $K_{\mathrm{SE}}$ in a single-shot blind test.
4. **Stage IV — Two-Continent Blind Borehole Validation & Structural Prior Hierarchy (`Sections II-I, III-J, IV-E`)**: Across Australia's East Tennant craton (`NDIBK02`, `161.5 m` TVD-BGL, `< 0.3°` dip) and Utah FORGE (`UT-FORGE-P1`, `Well 78B-32 = 814.0 m`, `Well 58-32 = 961.4 m`, `19.5°` ramp), 2-D Backus LLR and `RAC-MDN` reject `+28%` deeper $Q$-conserved bases (`90.17%–99.93%`), while a pre-locked blind prior ladder (`5-D Flat` $\to$ `6-D Planar` misspecification detector $\to$ `Plan B1` eastern footwall window $\to$ `Plan B2` 7-D single-resistivity hinged ramp $\to$ **`Plan B3` 8-D two-domain resistivity + hinged listric ramp**) decouples Milford Valley hypersaline graben conductance ($\rho_{\mathrm{W}} = 1.58\;\Omega\,\mathrm{m}$) from the eastern FORGE alluvial/clay cap ($\rho_{\mathrm{E}} = 2.77\;\Omega\,\mathrm{m}$, $P(\rho_{\mathrm{E}} > \rho_{\mathrm{W}}) = 93.76\%$), deepening full-line medians to `501.2 / 576.0 m`, cutting dual-well CRPS to `190.0 / 237.4 m`, and bracketing **both** deep wells inside conformal 95% intervals (`[185.6, 2368.8] m` and `[190.3, 2299.9] m`).

---

## 2. Quick Offline Verification (`< 5 s`, CPU-only, Zero Network Required)

Install standard scientific Python dependencies (`numpy`, `scipy`, `torch`; see `requirements.txt`) and run:

```bash
python -B reproduce.py verify
```

`reproduce.py verify` executes six deterministic verification suites with `exit code 0` (when run in a bare NumPy/SciPy environment without `torch`, Suites 1, 2, 4, 5, 6 and pure-NumPy 5D/6D/7D/8D bounded-logit `slogdet` + conformal checks still execute cleanly and exit `0`):
1. **Cryptographic Manifest & Lock Integrity**: Verifies every file in `MANIFEST.sha256` and cross-checks SHA-256 linkages between pre-unseal posterior locks (`BLIND_*_LOCK.json`, including `BLIND_B3_TWORHO8D_LOCK.json` `3d7ad926c2d7cf3b...`) and post-unseal borehole evaluations.
2. **Anti-Leakage & Prior Symmetry Audit**: Confirms chronological pre-unseal timestamps (`freeze < lock < unseal`), single-shot blind unsealing (`evaluations_executed == 1`), `0%` `Fixed F` exposure in training/calibration, and zero-mean symmetric dip and hinge priors ($\mathbb{E}[\alpha] = 0^\circ$, $\mathbb{E}[x_{\mathrm{hinge}}] = 0\;\mathrm{m}$) across 6-D, `Plan B1`, `Plan B2`, and `Plan B3`.
3. **5-D / 6-D / 7-D / 8-D Bounded-Logit Bijection & `RAC-MDN` Equivariance**: Verifies exact round-trip invertibility ($< 10^{-12}$), analytical Jacobian $\ln |\det \mathbf{J}|$ against central finite-difference `slogdet` ($< 10^{-9}$), lower-triangular Cholesky positive-definiteness (`15`, `21`, `28`, and `36` entries/component), candidate-pair swap antisymmetry, and $\mathbb{Z}_2$ profile-reflection equivariance.
4. **2-D Sub-Cell Directional Backus Identities**: Verifies Voigt–Reuss ordering ($\sigma_{\mathrm{harm}} \le \sigma_{xx}, \sigma_{zz} \le \sigma_{\mathrm{arith}}$), exact horizontal-sheet and vertical-dike limits, exact nested reduction of 8-D two-domain Backus tensors to 7-D ($< 10^{-15}$), and machine-precision ($< 10^{-14}$) conservation of cross-sectional excess conductance $Q$ across mesh refinement factors $m \in \{1, 2, 4, 8\}$.
5. **Live 2-D MT Forward Solver Parity**: Verifies 2-D TE ($Z_{yx}$) and anisotropic Backus TM ($-Z_{xy}$) finite-volume sparse solves against the 1-D Wait analytical layered-earth recursion and tests `NodalSchurPlan2D` nested-dissection residuals ($< 10^{-14}$).
6. **Exact Manuscript `Tables I–IV` Audit**: Reconciles every headline metric across `Tables I–IV` (including `Plan B1`, `Plan B2`, and `Plan B3`) directly against the locked ledgers in `results_locked/`.

---

## 3. Repository Layout

- `src/rac_mdn_models.py` — `RACMDN` (Spatial Conv-Res Branch + 19-channel Spectral-Curvature Branch $\Delta_f u, \Delta_f^2 u, \Delta_f^4 u$ + `LayerNorm(112)` + Conductance Bypass + 5-D, 6-D, 7-D, and 8-D full-covariance Cholesky heads) and matched `SingleStreamMDN`, pure-NumPy / PyTorch bounded-box logit bijections, posterior sampler, and swap-antisymmetric candidate-pair scorer.
- `src/backus_2d_subcell.py` — Analytical piecewise-linear sub-cell volume fractions ($\nu_{\mathrm{cell}} \in [0, 1]$) and 2-D directional Backus / Keller–Wiener tensor homogenization ($\sigma_{yy}, \sigma_{xx}, \sigma_{zz}$) for 5-D flat prisms, 6-D planar ramps, 7-D single-resistivity hinged ramps, and 8-D two-domain resistivity hinged ramps across $m \in \{1, 2, 4, 8\}$.
- `src/mt2d_schur_forward.py` — Self-contained 2-D MT TE & TM direct sparse forward solver (`solve_mt2d_te_tm_sparse`), device-agnostic nested-dissection batched solver (`NodalSchurPlan2D`), 1-D Wait analytical impedance (`analytical_1d_layered_mt_impedance`), and $Q$-conserved 5-arm (`[A, F, T, W, V]`) family constructor.
- `src/crps_and_conformal.py` — Differentiable antithetic unbiased mixture CRPS (`joint_basal_crps_loss`), exact $O(M \log M)$ order-statistic CRPS, finite-sample valid split-conformal 95% interval calibration, leakage-free calibrated log-odds threshold ($\hat{c}$), and 10,000-resample paired cluster bootstrap.
- `results_locked/` — Official pre-unseal cryptographic posterior locks and unsealed evaluation JSON/CSV ledgers (`22` locked files covering synthetic `Tables I–III`, `East Tennant NDIBK02`, and `Utah FORGE` `5-D`, `6-D`, `Plan B1`, `Plan B2`, and `Plan B3`).
- `DATA_AND_RIGHTS.md` — Provenance, persistent DOIs, datum definitions (`TVD-BGL`), and `CC-BY-4.0` citations for US DOE GDR Utah FORGE and Geoscience Australia EFTF East Tennant datasets.
- `CITATION.cff` & `LICENSE` — Software citation metadata and MIT licence.

---

## 4. Mapping Manuscript `Tables I–IV` and `Figures 1–8` to Scripts & Locked Ledgers

| Manuscript Item | Scientific Content & Key De-Collided Quantities | Source Module / Locked Ledger | Verification Command |
|---|---|---|---|
| **Table I** | 128-group synthetic $Q$-conserved paired decisions at $\eta = 0.05$ (`Fixed` $F$: analytic `75.64%`, `Soft` `71.265%` vs `Aug` `70.261%`; `Variable` $V$: analytic `69.99%`, `Soft` `65.332%`) | `src/mt2d_schur_forward.py`, `results_locked/paired_regression_summary.csv` | `python -B reproduce.py verify` (Suite 6) |
| **Table II** | 1,536 ordinary holdout basal-depth $b = t + h$ distributions (`12`-member pool: `Soft` CRPS `86.801 m`, 95% coverage `95.57%`, width `654.89 m`) | `src/crps_and_conformal.py`, `results_locked/continuous_regression_summary.csv` | `python -B reproduce.py verify` (Suite 6) |
| **Table III** | Single-shot blind benchmark (`256` unseen $F$ groups, `512` ordinary models) under unknown correlated noise ($\varphi \in \{0, 0.8\}$, unseen $K_{\mathrm{SE}}$): `RAC-MDN` `71.44%` at $\varphi = 0.8$ ($\hat{c}$) vs `Single-stream MDN` `69.40%` vs frozen baseline `63.78%`; `69.16%` on $K_{\mathrm{SE}}$; continuous CRPS `79.54 m` / `72.13 m` | `src/rac_mdn_models.py`, `results_locked/BLIND_TEST_OFFICIAL_RESULTS.json`, `results_locked/BLIND_UNSEALED_LOCK.json` | `python -B reproduce.py verify` (Suites 2, 3 & 6) |
| **Table IV** | Two-continent real-field blind validation: **(Part A)** Known-pair $Q$-conserved rejection on `UT-FORGE-P1` (`93.3%–100.0%`, including 2-D Backus `>99.99%` [$\Phi(\delta/2)=97.81\%$] and `Plan B3` domain-wise $Q$-pair rejection `99.79%`, `+6.17 nats` neural / `+448.3 nats` Backus LLR) & Australia East Tennant `NDIBK02` (`161.48 m` TVD, `94.2%` at $m = 2$ Backus); **(Part B)** Candidate-free geometric prior hierarchy on `UT-FORGE-P1` (`Well 78B-32` `814.0 m`, `Well 58-32` `961.4 m`, `19.5°` ramp) across `5-D Flat`, `6-D Planar` (`nRMS = 3.26`), `Plan B1` (`S5–S10` footwall window: $b_{50} = 441.7 / 494.4\;\mathrm{m}$, CRPS `341.7 / 438.8 m`, $P(\alpha > 0) = 99.96\%$), `Plan B2` (`7-D` hinged ramp: `nRMS = 2.57`, $\alpha_{\mathrm{E}} = +15.2^\circ$, `78B-32` in `[179.4, 860.6] m`), and **`Plan B3` (`8-D` two-domain resistivity + hinged ramp: $b_{50} = 501.2 / 576.0\;\mathrm{m}$, CRPS `190.0 / 237.4 m`, `78B-32` in `[185.6, 2368.8] m`, `58-32` in `[190.3, 2299.9] m`, $P(\rho_{\mathrm{E}} > \rho_{\mathrm{W}}) = 93.76\%$, `10-stn nRMS = 2.70`)** | `src/rac_mdn_models.py`, `src/backus_2d_subcell.py`, `results_locked/BLIND_6D_POSTERIOR_LOCK.json`, `results_locked/dip6d_borehole_results.json`, `results_locked/BLIND_B1_LOCAL6S_LOCK.json`, `results_locked/b1_local6s_results.json`, `results_locked/BLIND_B2_HINGE7D_LOCK.json`, `results_locked/b2_hinge7d_results.json`, `results_locked/BLIND_B3_TWORHO8D_LOCK.json`, `results_locked/b3_tworho8d_results.json`, `results_locked/east_tennant_corroboration.json`, `results_locked/planb_bootstrap_and_conformal_stats.json` | `python -B reproduce.py verify` (Suites 2, 4 & 6) |
| **Fig. 1** | Reference ($A$) and $Q$-conserved compensated deeper candidates (`Fixed` $F$, `Variable` $V$; $Q = 45,302\;\mathrm{S\,m}$) | `src/mt2d_schur_forward.py::construct_q_conserved_5arm_family` | `python -B reproduce.py verify` (Suite 5) |
| **Fig. 2** | Spectral TE/TM shares of squared separation $\delta^2$ across `0.1–100 Hz` (peak at `7.50 Hz`, $b_A / \delta_0 \approx 1.03$) | `src/mt2d_schur_forward.py::solve_mt2d_te_tm_sparse` | `python -B reproduce.py verify` (Suite 5) |
| **Fig. 3** | Pairwise ratio supervision (`Soft - Aug` on Rule $F$) across training ensembles and calibrated threshold $\hat{c}$ vs $c = 0$ | `src/crps_and_conformal.py::fit_calibrated_llr_threshold`, `results_locked/paired_regression_summary.csv` | `python -B reproduce.py verify` (Suite 6) |
| **Fig. 4** | $2 \times 2$ factorial decomposition across `[F, T, W, V]` (roof uplift `−6.54 pp` vs lateral narrowing `+0.89 pp`) | `src/mt2d_schur_forward.py::construct_q_conserved_5arm_family` | `python -B reproduce.py verify` (Suite 5) |
| **Fig. 5** | Continuous basal-depth CRPS, 95% coverage, and width under uncertain host resistivity $\rho_{\mathrm{host}} = \kappa \rho_0$ ($\kappa \in [0.85, 1.15]$) | `src/crps_and_conformal.py` | `python -B reproduce.py verify` (Suite 3) |
| **Fig. 6** | Three-grid ($m = 1, 2, 4$) template-mismatch asymmetry (`+8.78 pp` on $1 \to 4$ contracting by `67.7%` to `+2.84 pp` on $2 \to 4$) | `src/backus_2d_subcell.py`, `results_locked/three_grid_full128_summary.csv` | `python -B reproduce.py verify` (Suites 4 & 6) |
| **Fig. 7** | `RAC-MDN` architecture, causal ablations (`Controls C1–C6`), and single-shot blind test across $\varphi \in \{0, 0.5, 0.8\}$ & $K_{\mathrm{SE}}$ | `src/rac_mdn_models.py`, `results_locked/BLIND_TEST_OFFICIAL_RESULTS.json` | `python -B reproduce.py verify` (Suites 3 & 6) |
| **Fig. 8** | Two-continent blind borehole validation (`UT-FORGE-P1` `Stations S1–S10`, `Plan B1 / B2 / B3` credible intervals against `Well 58-32` & `Well 78B-32`, plus East Tennant `NDIBK02`) | `results_locked/b1_local6s_results.json`, `results_locked/b2_hinge7d_results.json`, `results_locked/b3_tworho8d_results.json`, `results_locked/dip6d_borehole_results.json`, `results_locked/east_tennant_corroboration.json` | `python -B reproduce.py verify` (Suites 2, 4 & 6) |

---

## 5. Notation Summary

| Symbol | Physical or Statistical Meaning |
|---|---|
| $\rho, \rho_{\mathrm{E}}, \rho_{\mathrm{W}}, \rho_0, \rho_{\mathrm{host}}$ | Electrical resistivity ($\Omega\,\mathrm{m}$): conductor $\rho$ (eastern footwall $\rho_{\mathrm{E}}$, western graben $\rho_{\mathrm{W}}$), nominal host $\rho_0$, perturbed host $\rho_{\mathrm{host}}$ |
| $\kappa = \rho_{\mathrm{host}} / \rho_0$ | Host-resistivity scaling ratio |
| $\varphi \in \{0, 0.5, 0.8\}$ | First-order autoregressive AR(1) log-frequency error correlation |
| $\eta \in [0.02, 0.05]$ | Relative complex impedance noise floor scale |
| $m \in \{1, 2, 4, 8\}$ | Nested 2-D tensor-mesh core refinement factor |
| $\nu_{\mathrm{cell}} \in [0, 1]$ | Analytical sub-cell conductor area fraction |
| $\alpha, \alpha_{\mathrm{E}}, \alpha_{\mathrm{W}}$ | Basement ramp dip angle ($^\circ$): single-plane $\alpha$, eastern footwall $\alpha_{\mathrm{E}}$, western graben $\alpha_{\mathrm{W}}$ |
| $\hat{c}$ vs $c = 0$ | Leakage-free calibrated candidate log-odds threshold vs uncalibrated zero threshold |
| $R_{\mathrm{P}}$ | Pearson linear correlation coefficient |

---

## 6. Author & Contact

**Hanlin Wu**  
College of Geo-Exploration Science and Technology, Jilin University, Changchun 130026, China  
Email: `wuhl2325@mails.jlu.edu.cn`
