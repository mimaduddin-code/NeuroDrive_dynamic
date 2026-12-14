# NeuroDrive: code, data and reproduction tests (paper 2)

This repository holds the code and data behind the manuscript

> Kurnia, A. Y., Arliansyah, J., Kadarsa, E., & Imaduddin, M. *NeuroDrive: Dynamic Condition-Classified Calibration of
> VISSIM Driver Behaviour from Continuous Crowdsourced Travel Times.* Submitted to the Journal of Engineering and
> Technological Sciences (Institut Teknologi Bandung), December 2026.

NeuroDrive calibrates the ten Wiedemann 74 car-following parameters (P1 to P10) of a VISSIM 8 model of the Charitas
signalized intersection in Palembang, Indonesia, where motorcycles make up most of the traffic. Calibration targets come
from 114 days of continuous travel-time monitoring (18 August to 9 December 2026) on the four arms, grouped into four
traffic condition classes (free-flowing, normal, congested, saturated). Neural network surrogates trained on VISSIM runs
link the parameters to delay, queue and volume, and Bayesian calibration (NUTS) tests whether one parameter set serves all
classes.

Every sub-process is written as one function in the `ndd/` library, run by one script per stage in `jalankan/`, and
checked against the original result files of 9 to 14 December 2026. Most file, function and column names are in
Indonesian; `KAMUS_DATA.md` (data dictionary) and `PETA_ALUR.md` (step to function to file map) explain them. An
Indonesian version of this README is in `README_ID.md`.

## Contents

| Path | Contents |
| --- | --- |
| `ndd/` | Library. `konfigurasi.py` holds every constant (geometry, cycle, parameter ranges, thresholds, seeds, criteria); `uji.py` logs reproduction checks; one sub-package per stage (`tahap1_data`, `tahap2_konsep_a`, `tahap3_konsep_b`, `tahap4_kalibrasi`). |
| `jalankan/` | One runner per stage (`01` to `04`, plus `02b` for the three-target demand anchor), `uji_reproduksi.py` (all checks) and `00_manifest.py` (builds `MANIFEST.csv`). |
| `data/tahap1/` | VISSIM network (`l00_jaringan_vissim/charitas_p2.inpx`), raw travel-time records (`l01_google_mentah/`), hourly precipitation from Open-Meteo, delay and queue proxies, condition classes and targets, 20 synthetic replicates. |
| `data/tahap2/` | Latin hypercube design (800 points), surrogate training data and performance, Sobol, PRCC and Olden sensitivity, identifiability, round-1 fast calibration, demand anchors. |
| `data/tahap3/` | Profile design B300, learning curves and the inverse reader (concept B). |
| `data/tahap4/` | Surrogate weights (2,140 runs), NUTS posteriors of models M0, L and M2, re-run designs, validation, H0b test and triangulation. |
| `vissim/` | The five VISSIM campaigns as original jsonl output with their supervisor logs: LHS800 (800 runs), round-1 verification (40), B300 (1,200), round 2 (100) and round 3 (60), 2,200 runs in all. |
| `hasil/` | Output of the runners as run on 14 December 2026, including `UJI_REPRODUKSI.md` and `uji_reproduksi.csv`. |
| `MANIFEST.csv` | Every file with size, SHA-256, stage and step of the research flow diagram. |

### Travel-time records

`data/tahap1/l01_google_mentah/sp_caritas_mentah_20261209.csv` holds 30,191 records with columns `lengan` (arm),
`waktu` (time stamp, local time), `ser` (spreadsheet serial date), `t500` and `t50` (s). A scheduled script queried the
Google Maps directions service for the current travel time from a point about 500 m upstream (`t500`) and about 50 m
upstream (`t50`) to the stop line of each arm. Only these two travel times were kept from each response. Fourteen
records were zero or empty and are removed by `tahap1_data.pemantauan.bersihkan`, leaving 30,177.

Arms (standard order, equal to VISSIM `VehicleInput` 1 to 4): Barat (West, Jl. Kapten A. Rivai), Utara (North,
Jl. Jend. Sudirman), Timur (East, Jl. Veteran), Selatan (South, Jl. Jend. Sudirman). Classes: `lenggang`
(free-flowing), `normal`, `padat` (congested), `jenuh` (saturated).

## Running

Python 3.10 or later. From the repository root:

```
pip install -r requirements.txt
python jalankan/01_tahap1_data.py                 # stage I, about 10 s (numpy, pandas)
python jalankan/02_tahap2_konsep_a.py             # stage II, about 3-5 min on 2 cores (cache in hasil/.cache)
python jalankan/02b_tahap2_jangkar.py             # three-target demand anchor, about 10 min
python jalankan/03_tahap3_konsep_b.py             # stage III, about 30-60 min
python jalankan/04_tahap4_kalibrasi_validasi.py   # stage IV from the stored posteriors, a few seconds
python jalankan/uji_reproduksi.py                 # all checks: hasil/uji_reproduksi.csv and hasil/UJI_REPRODUKSI.md
```

Environment variables: `NDD_HASIL` (output folder, default `hasil/`), `NDD_DATA` (folder holding `data/` and `vissim/`,
default the repository root), `NDD_JOBS` (parallel jobs in stage II). Stage IV: `NDD_SURR=1` retrains the 2,140-run
surrogate and its cross-validation; `NDD_NUTS=1` reruns the round-3 NUTS sampling (needs jax and numpyro, 1-3 h). To
follow the original path exactly, use `NDD_SURR=1 NDD_NUTS=1 NDD_HASIL=hasil/nuts_ulang`, so that NUTS uses the float64
weights from retraining.

Posteriors and surrogate weights in `data/tahap4/l12_kalibrasi_bayes/` are stored as float32 to save space; the
quantities derived from them (representative parameter sets, WAIC, contrasts, triangulation, validation) match the
original files within 1e-4.

The VISSIM COM runner (`ndd/tahap2_konsep_a/vissim_com.py`) needs Windows, PTV VISSIM 8 and pywin32. Here it is tested
dry with a mock COM object; the repository runs no new simulations and does not include VISSIM itself.

## Reproduction status

`hasil/UJI_REPRODUKSI.md` lists every check. Tolerances: surrogate R² ±0.005, MAPE ±0.3 points, posterior median ±1
Monte Carlo error; validation and Sobol indices with fixed seeds must be identical.

| Stage | Identical | Within tolerance | Different |
| --- | --- | --- | --- |
| I | 14 | 1 | 0 |
| II | 45 | 4 | 6 |
| III | 23 | 0 | 0 |
| IV | 25 | 13 | 1 |

A fresh copy of this repository was run again on 14 December 2026 (numpy 2.5.3, scikit-learn 1.9.1, OpenBLAS SkylakeX
kernel). Every check gave the same status as the stored results: stage I 15 checks, stage II 45, demand anchor 9,
stage III 22 and stage IV 24. Two checks were skipped because they need intermediate files that are not included (the
round-2 posterior of model M2 and the 840-run surrogate pickle).

With the NUTS rerun (`hasil/nuts_ulang/`), the round-3 samples of models M2 and L and the log evidence of the nine M0
strata are bit-identical to the original samples once the likelihood standard deviation is taken from the original
cross-validation file.

Stage II retrains the 800-point surrogate (scikit-learn MLP fitted with L-BFGS), and this training is sensitive to
rounding in the linear algebra library. The stored results were produced with numpy 2.5.3 on OpenBLAS 0.3.34 using its
SkylakeX kernel (Intel Xeon). On the same machine, forcing the Haswell kernel (`OPENBLAS_CORETYPE=Haswell`) changed
cross-validated surrogate R² by up to 0.006, Sobol total indices by up to 0.10 and Olden importances by up to 19
percentage points, and 11 of the 45 stage II checks fell outside tolerance. Other processors may show the same effect;
the original values in `data/tahap2/` remain the reference.

Parts that cannot be reproduced in full (details in `README_ID.md`):

1. The round-1 differential evolution cost function: the original script was not kept; the rewritten cost matches the
   data term of the original M0 candidate but not its demand prior term. Six stage II differences come from this and
   from item 2.
2. The three-target demand anchor: the original module and its 840-run surrogate were not kept. The rewrite agrees
   within 0.6% for the normal to saturated classes; the free-flowing class differs because its cost surface is flat.
3. The B300 design generator: the original generator was not kept; the design that was actually run is included and
   its properties are checked.
4. The 840-run surrogate is sensitive to input differences of 6e-14; it is identical when trained from the CSV
   training data.

The one stage IV difference is a rounding slip in an early manuscript draft (upper credible bound of P6, 2.65 instead
of 2.64), corrected before submission. The manuscript numbers are taken from the original result files.

## Licence

Code (`ndd/`, `jalankan/`): MIT, see `LICENSE`. Data, VISSIM network files, results and documentation: Creative Commons
Attribution 4.0 International, see `LICENSE-DATA.md`. PTV VISSIM is proprietary software of PTV Planung Transport
Verkehr GmbH and is not part of this repository.

## Citation

Please cite the manuscript above (see `CITATION.cff`). The reference will be updated when the article is published.

## Contact

Joni Arliansyah (corresponding author), Department of Civil Engineering, Faculty of Engineering, Universitas Sriwijaya,
joniarliansyah@ft.unsri.ac.id.
