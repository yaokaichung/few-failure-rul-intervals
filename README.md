# Few-failure RUL intervals: code for the IEEE Transactions on Reliability resubmission

Code for

> W.-C. Yeh and K.-C. Yao, "Remaining-Useful-Life Intervals for New Fleets With Few Failures: Two Failure Modes of
> Conformalized Head Adaptation and How to Avoid Them," submitted to *IEEE Transactions on Reliability* (resubmission of TR-2026-2045).

A frozen feature extractor is trained on source fleets; a 66-parameter Gaussian head is adapted on the k failed units
of a new (target) fleet and calibrated by unit-disjoint cross-conformal prediction. The code reproduces every table and
figure of the paper on four problems: C-MAPSS, N-CMAPSS, XJTU-SY/FEMTO bearings and the 124 LFP cells of Severson et al.

## Environment

Experiments were run with Python 3.11.9, PyTorch 2.11.0 (CUDA 12.8), NumPy 2.3.4, SciPy 1.16.2, scikit-learn 1.7.2,
pandas 2.3.3, cma 4.5.0 and h5py 3.16.0 on an NVIDIA GeForce RTX 5080 GPU under Windows. Seeds 0-4 are used for every target.

```
pip install -r requirements.txt
```

Re-running the same script with the same seed on the same hardware and library versions reproduces the per-run results
exactly; other GPUs or library versions can change the last digits.

## Data (not included; all public)

Place the raw files as follows (paths are relative to the repository root):

| Data set | Source | Expected location |
|---|---|---|
| C-MAPSS | NASA Prognostics Center of Excellence data repository | `data/raw_data/CMAPSS/` (`train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`) |
| N-CMAPSS | NASA Prognostics Center of Excellence data repository ("Turbofan Engine Degradation Simulation Data Set 2") | `data/raw_data/N-CMAPSS/**/N-CMAPSS_*.h5` |
| XJTU-SY bearings | Xi'an Jiaotong University / Changxing Sumyoung | `data/raw_data/XJTU_SY/Test_set/` |
| FEMTO / PRONOSTIA bearings | IEEE PHM 2012 Prognostic Challenge | `data/raw_data/PHM2012/raw_PHM2012_Data/Full_Test_Set/` |
| LFP batteries | Severson et al., *Nature Energy* 2019 (data.matr.io) | `data/raw_data/Severson/<date>_batchdata_updated_struct_errorcorrect.mat` (3 files) |

Feature extraction (run once):

```
python data/ncmapss_preprocess.py        # -> data/processed/ncmapss/*.csv
python data/build_bearing_features.py    # -> data/processed/bearing/*.csv   (10-20 min)
python data/build_battery_features.py    # -> data/processed/battery/*.csv
```

C-MAPSS is read directly from the text files.

## Running the experiments

Each runner skips finished jobs, so it can be interrupted and restarted. Results go to `results/<set>/results/*.json`
(per-run summaries) and `results/<set>/preds/*.npz` (predictions and out-of-fold scores).

| Result set(s) | Command | Approx. time* |
|---|---|---|
| `cmapss_v3` (C-MAPSS single and multi source, LSTM and WKN-BiGRU-MSA) | `python -B experiments/cmapss_lstm/runq_cmapss_v3.py` | 8-10 h |
| `cmapss_lstm` (C-MAPSS multi-source source-only reference, k = 0) | `python -B experiments/cmapss_lstm/runq_lstm.py` | 2 h |
| `cmapss_to_nofix`, `cmapss_to_fix` (target-only fitness) | `python -B experiments/cmapss_lstm/runq_cmapss_targetonly.py` | 3-4 h |
| `ncmapss_v3` | `python -B experiments/ncmapss/runq_ncmapss_v3.py` | 30 min |
| `ncmapss_v4u_random`, `ncmapss_v4u_early` | `SUFFIX=u python -B experiments/ncmapss/runq_ncmapss_v4.py` | 1 h |
| `bearing_random`, `bearing_early`, `bearing_random_nofix` | `python -B experiments/bearing/runq_bearing.py` | 1 h |
| `battery_random`, `battery_early`, `battery_random_nofix` | `python -B experiments/battery/runq_battery.py` | 2 h |
| `cvp_<data>_{fix,nofix}` (standard CV+ vs refit, scale identification on/off) | `python -B experiments/runq_cvplus.py` | 2 h |
| `sens_<data>_anchor{0,1,2,8}`, `sens_<data>_budget{600,5400}` | `python -B experiments/runq_sensitivity.py` | 3 h |
| `auto_cmapss1`, `auto_ncmapss`, `auto_battery` (ratio chosen by leave-one-unit-out) | `python -B experiments/runq_autoanchor.py` | 6 h |

\* on the GPU above. On Windows PowerShell set the variable first: `$env:SUFFIX="u"; python -B experiments/ncmapss/runq_ncmapss_v4.py`.

## Tables and figures

```
python analysis/make_tables.py      # Tables II-VI -> tables/*.tex and tables/*.csv
python analysis/make_fig2.py        # Fig. 2 -> figures/fig2_anchor.png (reads tables/fig2_anchor.csv)
```

Fig. 1 is drawn in TikZ: `figures/fig1_framework.tex`.

| Paper item | Result sets used |
|---|---|
| Table II (scale trap) | `cvp_ncmapss_*`, `cvp_bearing_*`, `cvp_battery_*` |
| Table III (overfitting) | `cmapss_to_nofix`, `cmapss_to_fix`, `cmapss_v3`, `auto_cmapss1` |
| Fig. 2 (anchoring ratio) | `sens_*_anchor*`, `ncmapss_v4u_random`, `battery_random`, `auto_ncmapss`, `auto_battery` |
| Table IV (calibration rules) | `cvp_*_fix` |
| Table V (when adaptation pays) | `cmapss_v3`, `cmapss_lstm`, `ncmapss_v3`, `bearing_random`, `battery_random` |
| Table VI (maintenance) | `ncmapss_v3`, `battery_random` |

Further analyses quoted in the text:

| Script | Purpose |
|---|---|
| `analysis/analyze_hcp.py` | hierarchical conformal rule (Lee et al.) vs window and unit rules; earliest-failure protocol |
| `analysis/analyze_autoanchor.py`, `analysis/analyze_autoanchor_cov.py` | automatic ratio vs fixed ratios; same-run coverage check |
| `analysis/compare_ref33.py` | engine-maximum rule of Yan vs the unit rule |
| `analysis/analyze_coverage_v4.py` | weighted conformal prediction and protocols on N-CMAPSS |
| `analysis/maint_first_replacement.py` | first-replacement maintenance policy for any result set |
| `analysis/analyze_ncmapss.py`, `analysis/analyze_cmapss.py` | target-level Wilcoxon, cluster bootstrap and equivalence tests |

## Per-run results

The per-run results of every set listed above (`results/*/results/*.json` and `results/*/preds/*.npz`) are archived
separately on Zenodo: https://doi.org/10.5281/zenodo.25172872 (files `results_part1.zip` to `results_part6.zip`). Unpack all six into the repository root to run the
analysis scripts without re-running the experiments.

## Main environment switches of the experiment scripts

| Variable | Meaning |
|---|---|
| `SCALEFIX=1/0` | scale identification of every head (Remedy 1a) on/off |
| `CVPLUS=1` | also build standard CV+ intervals (Remedy 1b) |
| `ANCHOR=a` | source-anchoring ratio (default 4; 0 = target-only) |
| `BUDGET=n` | fitness evaluations of the black-box searches (default 1800) |
| `PICK=random/early` | random labelled units or the k earliest failures |
| `WCP=1` | also weighted conformal prediction |
| `KS=...` | label budgets k |
| `ONLY=...` | methods to run (TGT_CAL, G_HEAD, G_FULL, ADAM-IS, RS, GA, PSO, CMA-ES, SSO, SSO-SI; suffix `-1` = single best head, `-A` = automatic anchoring ratio) |

## License

MIT (see `LICENSE`).
