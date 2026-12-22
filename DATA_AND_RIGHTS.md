# Data Provenance, Attribution, and Scope of Reuse

The original software modules, analytical verification tools, and pre-registered SHA-256 numerical result ledgers in this repository are released under the **MIT License** (`LICENSE`, Copyright (c) 2026 Hanlin Wu).

All real-field magnetotelluric (`.edi`) soundings, borehole stratigraphy reports, and wireline induction logs evaluated in this study originate from publicly funded open-access repositories licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**. The upstream agencies and investigators do not endorse the parametric models, neural posterior architectures, or statistical conclusions presented in this reanalysis. When reusing any field observations or borehole ground-truth records, please cite the primary data releases listed below in addition to this software archive.

---

## 1. US Department of Energy Geothermal Data Repository (Utah FORGE, Milford Valley, Utah, USA)

### 1.1 Broadband Magnetotelluric Survey (`UT-FORGE-P1`, Stations `S1`–`S10`)
- **Citation**: Wannamaker, P. E., & Marris, V. (2024). *Utah FORGE: Southwestern Utah Magnetotelluric (MT) Data* [Data set]. US DOE Geothermal Data Repository (Submission 1578). <https://doi.org/10.15121/2283064>
- **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- **Scope of use in this study**: Ten west-to-east broadband MT soundings (`Stations S1–S10`, spanning `[-5558.9, +4834.9] m` along azimuth `91.12°` E of N across Milford Valley and the Utah FORGE footprint; individual station archive IDs and UTM coordinates are catalogued in Supplementary `Table S20`) evaluated at nine native frequencies (`0.352–187.5 Hz`) with zero spectral interpolation, rotated clockwise by `14.72°` to the regional `N14.72°E` phase-tensor strike (`86.30%` of `0.3–100 Hz` tensors satisfy `|\beta| <= 3°`).

### 1.2 Sealed Borehole Ground-Truth Records (`Well 58-32`, `Well 78B-32`, and `Well 56-32`)
- **Well 58-32 (`MU-ESW1`, downdip primary validation well)**:
  - **Citation**: Nash, G., & Moore, J. N. (2018). *Utah FORGE: Logs and Data from Deep Well 58-32 (MU-ESW1)* [Data set]. US DOE Geothermal Data Repository (Submission 1006). <https://doi.org/10.15121/1452735>
  - **Geological context**: Gwynn, M., Allis, R., Hardwick, C., Jones, C. G., Nielsen, P., & Hurlbut, W. (2019). Compilation of rock properties from FORGE Well 58-32, Milford, Utah. *Utah Geological Survey Miscellaneous Publication 169-L*, 1–43. <https://doi.org/10.34191/MP-169-L>; Allis, R., Gwynn, M., Hardwick, C., Hurlbut, W., & Moore, J. N. (2019). *Utah Geological Survey Miscellaneous Publication 169-D*, 1–22. <https://doi.org/10.34191/MP-169-D>
  - **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
  - **Datum & stratigraphy note**: Located at profile coordinate `x = +3803.54 m` (`19.09 m` perpendicular offset from `UT-FORGE-P1`). Cored/logged alluvial basin-fill base over granitoid unconformity occurs at **`961.36 m` True Vertical Depth below Ground Level (`TVD-BGL`)** (`3,176.0 ft` MD-KB; Kelly-bushing elevation offset `APD = 6.55 m`), above an `81.98 m` clay-altered sheared damage zone transitioning into intact resistive granitoid at `1,043.34 m` TVD-BGL (`38.7x` resistivity step; open-hole induction below the `656.4 m` TVD-BGL casing shoe yields `12.19 Ohm m` harmonic mean across the lower alluvial conglomerate wedge beneath the shallower smectite/illite hydrothermal clay cap).
- **Well 78B-32 (updip on-line monitoring well)**:
  - **Citation**: McLennan, J. (2021). *Utah FORGE Well 78B-32 Daily Drilling Reports and Logs* [Data set]. US DOE Geothermal Data Repository (Submission 1330). <https://doi.org/10.15121/1814488>
  - **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
  - **Datum & contact note**: Located `416.5 m` updip along profile at `x = +4220.04 m` (`70.42 m` perpendicular offset). Top of granitoid basement occurs at **`813.96 m` TVD-BGL** (`2,700.0 ft` MD-KB; `APD = 8.99 m`; note earlier preliminary reporting relative to rotary/drilling datum `830.6 m` differs solely by the `16.6 m` elevation reference). Together with `Well 58-32`, the two on-line penetrations define a **`19.5°`** westward-deepening granitoid footwall ramp.
- **Well 56-32 (northern off-line structural check)**:
  - **Citation**: Bristol, J., Caldwell, S., Welch, V., Stroud, P., Williams-Mieding, B., & Broderick, P. (2021). *Utah FORGE: Well 56-32 Drilling Data and Logs* [Data set]. US DOE Geothermal Data Repository (Submission 1295). <https://doi.org/10.15121/1777170>
  - **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
  - **Datum & contact note**: Located `365.92 m` north of `UT-FORGE-P1` (`x = +3862.96 m`), intersecting granitoid at **`938.37 m` TVD-BGL** (`3,110.0 ft` MD-KB; `APD = 9.27 m`).

> **Strict Anti-Leakage Protocol**: Across the entire Utah FORGE blind structural prior hierarchy—`5-D Flat`, `6-D Planar` (`BLIND_6D_POSTERIOR_LOCK.json`), `Plan B1` (6-station eastern footwall window `S5–S10`, `BLIND_B1_LOCAL6S_LOCK.json`), `Plan B2` (7-D single-resistivity hinged listric ramp `S1–S10`, `BLIND_B2_HINGE7D_LOCK.json`), and `Plan B3` (8-D two-domain resistivity + hinged listric ramp `S1–S10`, `BLIND_B3_TWORHO8D_LOCK.json`)—borehole coordinates and contact depths (`813.96 m`, `961.36 m`, `938.37 m`, `19.5°`) were sealed out of prior construction, simulation cohort generation, neural training, conformal/threshold calibration, and posterior sampling. Every posterior draw ensemble used symmetric zero-mean dip and hinge priors ($\mathbb{E}[\alpha] = 0^\circ$, $\mathbb{E}[x_{\mathrm{hinge}}] = 0\;\mathrm{m}$) and was cryptographically hashed on disk strictly prior to reading borehole ground truth.

---

## 2. Geoscience Australia Exploring for the Future (East Tennant Cratonic Transect & Borehole `NDIBK02`, Northern Territory, Australia)

### 2.1 Audio- and Broadband Magnetotelluric Survey (`AU_ET_Line4_NDIBK02`)
- **Primary MT Data Citation**: Geoscience Australia (2020). *Exploring for the Future — East Tennant Magnetotelluric Survey (Zonge Survey MT086, July–August 2019)* [Data set]. Geoscience Australia eCat Record `132016`. <https://doi.org/10.26186/5df80d8615367>
- **Companion 1-D Probabilistic Release**: Brodie, R. C., Jiang, W., Duan, J., & Doublier, M. P. (2020). *1D Inversion of East Tennant Magnetotelluric Data* [Data set]. Geoscience Australia eCat Record `144339`. <https://doi.org/10.26186/144339>
- **Peer-Reviewed Benchmark**: Jiang, W., Roach, I. C., Doublier, M. P., Duan, J., Schofield, A., Clark, A., & Brodie, R. C. (2024). Application of audio-frequency magnetotelluric data to cover characterisation – validation against borehole petrophysics in the East Tennant region, Northern Australia. *Exploration Geophysics*, 55(5), 466–485. <https://doi.org/10.1080/08123985.2023.2246492>
- **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (Commonwealth of Australia, Geoscience Australia)

### 2.2 MinEx CRC National Drilling Initiative Borehole `NDIBK02`
- **Stratigraphy Citation**: Schofield, A., Clark, A., Doublier, M. P., et al. (2021). *National Drilling Initiative East Tennant Stratigraphic Drilling Completion Records (`NDIBK01`–`NDIBK10`)*. Geoscience Australia Record `2021/036`. <https://doi.org/10.11636/Record.2021.036>
- **Wireline Petrophysics Citation**: Roach, I. C., et al. (2022). *East Tennant National Drilling Initiative Borehole Wireline Logging Data Package*. Geoscience Australia Record `2022/025`. <https://doi.org/10.11636/Record.2022.025>
- **Licence**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- **Pre-drill blind chronology & contact note**: MT Line 4 (`ET052`–`ET070`, `51.10 km` aperture) was acquired in July–August 2019, **14 months before** cored borehole `NDIBK02` (`76.02 m` from station `ET059`) was collared in October 2020. `NDIBK02` intersects a `567.0x` induction resistivity step at **`161.48 m` TVD-BGL** (`165.22 m` MD) from conductive Helen Springs Volcanics clay/saprolite (`11.73 Ohm m` median `ILD`) into resistive Paleoproterozoic Alroy Formation crystalline basement (`6,651.23 Ohm m` median `RLLD`), across a quasi-horizontal cratonic unconformity (`< 0.3°` four-well regional dip across `NDIBK01`–`NDIBK04`).

---

## 3. Auxiliary Acquisition-Geometry Mask Archives (US DOE GDR)

In synthetic survey-projection sensitivity experiments (`Section III-H` / Supplementary `Sections S21–S24`), station coordinates and native frequency masks—without using recorded impedances for depth estimation—were extracted from two additional `CC-BY-4.0` US DOE Geothermal Data Repository surveys:
- **Newberry Volcano (`DEEPEN`)**: Schultz, A., Tu, X., Bowles-Martinez, E., & Bonneville, A. (2023). *DEEPEN: Newberry Volcano MT and Gravity Data – 2022 and 2023 Acquisition and Processing* [Data set]. US DOE Geothermal Data Repository. <https://doi.org/10.15121/2281888> ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Mountain Home, Idaho**: Peacock, J., & Gasperikova, E. (2020). *Magnetotelluric Data from Mountain Home, ID* [Data set]. US DOE Geothermal Data Repository. <https://doi.org/10.15121/1666377> ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).

For the optional external pretraining control reported in Supplementary `Section S13`, synthetic responses were referenced from:
- **RDON v2 Synthetic Dataset**: Zhang, H. (2026). *A reversible deep operator network for grid-independent, multi-scale magnetotelluric inversion and uncertainty quantification (Version 2)* [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.19343192> ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).

---

## 4. Redistribution Scope

This repository redistributes **only** derived numerical evaluation ledgers, pre-unseal cryptographic posterior locks, statistical summaries (`results_locked/`), and clean-room Python source code (`src/`, `reproduce.py`). Raw `.edi` archives and `.las` wireline files remain hosted at their official permanent DOIs above so users always retrieve canonical agency releases directly under their source `CC-BY-4.0` terms.
