# TWAQ-Cam code: image-based air quality estimation from station cameras, with on-device inference

Code for *Do Station-Camera Images Measure Air Quality? A Blocked Evaluation Across Stations, Years and Camera
Changes* (manuscript under review; the citation is added when it appears). It trains and evaluates PM2.5, PM10 and AQI
estimators from camera frames of five Taiwanese air quality monitoring stations plus hourly weather, compares them with
non-image baselines and prior methods on month-blocked, station-blocked and later-year splits, tests whether the loss
at an unseen station comes from the station or from a smaller training set, and runs the exported networks on Android
phones with Google LiteRT. The data are the TWAQ-Cam dataset,
https://doi.org/10.5281/zenodo.24550422.

![The five station cameras as cropped for the networks: the 12:00 frame closest to 15 November 2024 (top) and to 15 April 2026 (bottom); labels: camera change (Fig. 1 of the paper)](docs/images/stations.jpg)
Frames: Ministry of Environment (MOENV), Taiwan, open data (Open Government Data License v1; CC BY 4.0 for frames
before 2024-07-04).

## Main results

Month-blocked cross-validation on 2024, RMSE as mean ± SD over the six folds (µg/m³; AQI points). Persistence (1 h)
is the station's own MOENV reading of the previous hour (baseline `persistence_moenv`). Persistence and the nearest
station are scored on the rows where they exist; on the rows with a nearest-station reading (Matsu has none), the
image + weather network's RMSE is 5.93, 14.62 and 18.00 against the nearest station's 6.28, 15.43 and 10.73 (`month_cv_nearest` in
`results/analysis/claims.json`).

| Target | Image + weather | Image only | Gradient-boosted trees | Persistence (1 h) | Nearest station |
|---|---|---|---|---|---|
| PM2.5 | 6.29 ± 0.59 | 6.98 ± 0.75 | 10.52 ± 1.13 | 5.29 ± 0.58 | 6.28 ± 0.49 |
| PM10 | 14.65 ± 2.38 | 15.50 ± 2.46 | 18.43 ± 1.55 | 9.58 ± 1.05 | 15.43 ± 2.08 |
| AQI | 18.47 ± 1.41 | 19.83 ± 1.05 | 25.66 ± 2.61 | 4.72 ± 0.74 | 10.73 ± 0.76 |

Unseen stations: ten transfer folds, each holding out one station and one half-year (odd or even months); image +
weather network, RMSE mean ± SD over the folds. W: stations, of the four with another MOENV station nearby, where the
network beats that station's same-hour reading on matched rows; R²: stations, of five, with R² ≥ 0.1. Site-specific
training adds the test station's own frames of the other months, drawn to the transfer fold's training size;
adaptation fine-tunes the zero-shot network on 1, 3, 7, 14 or 28 days of those frames (28 days shown; every budget in
`results/analysis/transfer_regimes.json`).

| Target | Zero-shot | Adapted, 28 days | Site-specific | W: zero-shot / 28 days / site-specific | R²: same order |
|---|---|---|---|---|---|
| PM2.5 | 14.01 ± 5.19 | 9.44 ± 1.81 | 7.19 ± 0.96 | 0 / 0 / 0 | 1 / 4 / 5 |
| PM10 | 23.60 ± 5.40 | 23.68 ± 10.98 | 14.95 ± 2.22 | 0 / 1 / 1 | 1 / 2 / 5 |
| AQI | 32.09 ± 8.72 | 25.79 ± 6.66 | 21.44 ± 4.64 | 0 / 0 / 0 | 3 / 4 / 5 |

Month CV subsampled to the median transfer training size (5,884 frames), RMSE for PM2.5, PM10 and AQI: random frames
7.05 ± 1.09, 52.90 ± 69.85 and 26.42 ± 15.76; whole station-days 7.11 ± 0.50, 18.25 ± 7.19 and 20.55 ± 1.49 (full
month CV in the first table). Estimates above the highest 2024 label (PM2.5 146 µg/m³, PM10 251 µg/m³, AQI 182),
from `results/analysis/out_of_range.json`: random frames 55 PM10 (of 18,310 test frames; up to 4,845 µg/m³) and 30
AQI (up to 1,633); whole days 1 PM10 (1,617 µg/m³) and 7 AQI (up to 195); 28-day adaptation 7 PM10, all at Taixi (up
to 1,062 µg/m³); zero-shot transfer 1 AQI; full month CV none.

Later year (trained on 2024, tested on October 2025 to November 2026): image + weather RMSE 7.97 (PM2.5) and 19.61
(PM10). On the phones (Google Pixel 9a, Redmi Note 13 Pro+ 5G) the exported networks match the float32 desktop
network to within 2.1e-4 µg/m³ from the JPEG file, with a median inference time of 19.0 and 31.5 to 31.7 ms.

## Layout

| Path | What |
|---|---|
| `aq/` | Python package: `paths` (where data and results live), `labels`, `splits`, `moenv`, `weather`, `manifest_2025`, `cache`, `data`, `model`, `train`, `convergence`, `queue`, `evaluate` (later-year test), `baselines`, `zhu2019` and `pe_pm25` (prior methods), `metrics`, `analysis` (statistics), `random_split`, `params`, `sensitivity`, `export`, `size_controls` and `adapt`/`regimes` (training-size controls and few-day adaptation), `label_quality` (label check), `out_of_range` (estimates above the 2024 label range), `camera_time` (camera time stored in the frame files) |
| `docs/SETTINGS.md` | every network, input, training and adaptation setting |
| `configs/queues/` | the experiment queues, one job per line |
| `scripts/` | `run_all.sh` / `stop_all.sh` (run or pause every queue; resume = run again), `crawl_moenv_images.py` (station camera frames) |
| `diagnostics/` | phone parity (`phone_parity_*`), `litert_eval.py` (LiteRT accuracy on the desktop) |
| `app/` | Flutter app (`airquality_app/`), LiteRT C shim (`native/`), `phone_run.sh` (measurement jobs over adb), `setup_toolchain.sh` |
| `tests/` | `python -m pytest -q tests` |
| `data/` | the dataset (not in git): the Zenodo record unpacked here, or point `AQ_DATA` to it |
| `results/` | outputs (not in git): runs, baselines, logs; or point `AQ_RESULTS` elsewhere |

## Requirements

Linux, conda, an NVIDIA GPU with CUDA and 12 GB of memory (we used a GeForce RTX 3060, 12 GB), and about 30 GB of
disk for the frame caches next to the dataset. `environment.yml` (env `aq`) holds the versions
used for training and evaluation; `environment-export.yml` (env `aq-export`, CPU) those for the LiteRT export.

## Data

1. Download every file of the TWAQ-Cam record and unzip all its archives into `data/` (they hold disjoint paths); put
   its `README.md`, `LICENSE` and `SHA256SUMS` there too and check the files with `cd data && sha256sum -c SHA256SUMS`.
   Do this before step 3, which rewrites the two manifests.
2. Download the weather inputs, which the record cannot include (the CWA terms do not allow reposting them): register
   at CODiS (https://codis.cwa.gov.tw) and download the hourly monthly reports of air temperature, relative humidity
   and wind speed for stations C0K400, C0K530, C0V680, C0V720 and 467990, for January to December 2024 and October
   2025 to November 2026, as `data/weather/codis/<station>/<Element>_<YYYY-MM>.csv` (`Element` = `AirTemperature`,
   `RelativeHumidity`, `WindSpeed`).
3. Add them to the manifests:

```bash
python -m aq.weather attach --tag 2024 --out data/manifests/frames_2024.csv
python -m aq.weather attach --tag 2025_26 --out data/manifests/frames_2025_26.csv
```

Layout of `data/`:

```
frames/2024/<station>/<station>_<YYYYMMDD>_<HH>00.jpg     2024 frames (training and cross-validation)
frames/2025_26/<station>/...                                2025-10..2026-11 frames (later-year test)
manifests/frames_2024.csv, frames_2025_26.csv              one row per frame: labels, weather, keys, crop boxes
manifests/camera_time.csv                                   one row per frame: camera time stored in the file (aq.camera_time)
splits/                                                     month6, transfer, oyear, random_*, month6sub, month6day, transferseen role files
moenv/hourly_<site>.csv                                     MOENV hourly records (labels, baselines)
weather/codis/<station>/                                    the CODiS files of step 2
```

## Reproduce

```bash
conda env create -f environment.yml && conda activate aq
python -m aq.splits                                # every split file (deterministic; equal to the record's files)
python -m pytest -q tests
python -m aq.cache --tag 2024 --dct                # decode the frames once into data/cache (and the DCT inputs)
python -m aq.cache --tag 2025_26
git clone https://github.com/lizhangray/PE-PM2.5 external/PE-PM2.5 && git -C external/PE-PM2.5 checkout 52e7552
python -m aq.pe_pm25 cache                         # PE-PM2.5 inputs (the authors' code, not part of this repository)
python -m aq.zhu2019 features                      # Zhu et al. (our reimplementation)
python -m aq.zhu2019 fit --scheme month6
bash scripts/run_all.sh T01 T2 T3 T4 R RETRY T5 T6 T7   # every network and baseline, the training-size controls
                                                   # and adaptation, then the later-year test and the weather
                                                   # sensitivity; resumable: run it again after a crash
python -m aq.baselines --scheme oyear              # later-year persistence and nearest station
python -m aq.analysis                              # statistics: results/analysis/claims.json
python -m aq.random_split                          # random-split leakage: results/analysis/random_split_copy.json
python -m aq.params                                # parameter counts: results/analysis/params.json
python -m aq.size_controls                         # controls: results/analysis/size_controls.json
python -m aq.regimes                               # zero-shot, adaptation, site-specific: results/analysis/transfer_regimes.json
python -m aq.out_of_range                          # estimates above the highest 2024 label: results/analysis/out_of_range.json
python -m aq.label_quality                         # label check, its effect and frame coverage: results/analysis/label_quality.json
python -m aq.camera_time                           # camera time stored in each frame file: data/manifests/camera_time.csv
```

Every network run (`aq.train`, `aq.adapt`, `aq.pe_pm25`) writes `results/runs/<run_id>/` (`config.json`, `metrics.json`,
`history.csv`, and `predictions_test.csv` when its split has 2024 test frames; the later-year test of `aq.evaluate`
writes `oyear_test/`); the baselines (`aq.baselines`, `aq.zhu2019`) write `metrics.json` and `predictions_test.csv` to
`results/baselines/<target>__<baseline>__<scheme>__<fold>/`. Runs of `aq.train`
early-stop on their validation split; if early stopping ends a run whose best epoch is the third or earlier, the run is
trained once more with seed 43 (`aq.convergence`) and the analysis uses that run. PE-PM2.5 (`aq.pe_pm25`) keeps its
authors' schedule, and adaptation runs (`aq.adapt`) train a fixed 20 epochs and keep the last.

| Paper | Output |
|---|---|
| Tables 2 and 3, frames and labels per station and class | `data/manifests/frames_2024.csv`, `frames_2025_26.csv` |
| Table 2 note and Sect. 3.2, distances to the nearest MOENV station and to the CWA weather station | listed in `aq/baselines.py` and `aq/weather.py` (haversine on MOENV's and CWA's station coordinates) |
| Sect. 3.1, frame coverage of 2025–26 (99.0 to 99.7% of the daytime hours) | `data/manifests/frames_2025_26.csv`: frames per station over 417 days × 11 hours |
| Sect. 3.2, label check, its effect on the results and frame coverage | `results/analysis/label_quality.json` |
| Sect. 3.2, frame timing (camera clock 0 to 10 min before the hour stamp; stored in 10,405 frames of 2024) | `data/manifests/camera_time.csv` (`python -m aq.camera_time`) |
| Sect. 5.1, random split (84 to 86%; RMSE 5.06, the network 5.58, its month-CV predictions on the same frames 6.22) | `results/analysis/random_split_copy.json` |
| Sect. 5.1, training sizes and station-days of each split | the split files in `data/splits/` (frames and days per role) |
| Sect. 5.1, adaptation windows (up to 120 days) | `adapt_dates` in `config.json` of each adaptation run (`results/runs/<target>__s0+w__adapt<k>d__<fold>/`) |
| Sects. 6.1, 6.2, 6.4 and 6.6, Fig. 6, Table 5 (RMSE and p; in Sect. 6.1 also accuracy and balanced accuracy) | `results/analysis/claims.json` |
| Fig. 4, month-CV scores of each model; Fig. 5, Matsu estimates; Sect. 6.2, R² at unseen stations; Sect. 6.6, balanced accuracy of the imbalance methods, EfficientFormerV2-S2 estimates above 150 µg/m³ and the undersampled training sizes | `metrics.json`, `predictions_test.csv` and `config.json` (`n_train`) of each run (`results/runs/`, `results/baselines/`), mean ± SD over the folds |
| Table 5, parameters | `results/analysis/params.json` |
| Sect. 6.3 and Table 4, unseen stations by regime and the controls | `results/analysis/transfer_regimes.json`, `results/analysis/size_controls.json`, `results/analysis/out_of_range.json` |
| Sect. 6.4, later-year test | `results/runs/<run_id>/oyear_test/`; persistence: `results/baselines/<target>__persistence_moenv__oyear__all2024/metrics.json` |
| Sect. 6.5, weather errors | `results/sensitivity/` |
| Sect. 6.5, LiteRT on the desktop (whole later-year test set) | `diagnostics/litert_eval.py` (below), `<run>/oyear_test_litert/` |
| Sect. 6.5, phones | phone workflow below |

## On-device inference

```bash
conda env create -f environment-export.yml && conda activate aq-export
python -m aq.export --run results/runs/<run_id> --out results/phone/models      # .tflite + JSON sidecar, desktop parity
python diagnostics/litert_eval.py --run results/runs/<run_id> --model results/phone/models/<run_id>   # whole later-year test set
python diagnostics/phone_parity_prep.py --run results/runs/<run_id> --set <set> --n 50 --role val   # env aq (GPU)
python diagnostics/phone_parity_litert.py --model results/phone/models/<run_id> --set <set> --out results/phone
bash app/setup_toolchain.sh                         # Flutter, Android SDK and NDK (you accept the SDK licences)
export PATH=$HOME/tools/flutter-3.47.9/bin:$HOME/Android/Sdk/platform-tools:$PATH   # flutter and adb
bash app/native/build.sh                            # LiteRT C shim (downloads LiteRT 2.3.2 and its C headers)
(cd app/airquality_app && flutter build apk --release)
adb -s <serial> install -r app/airquality_app/build/app/outputs/flutter-apk/app-release.apk
bash app/phone_run.sh <serial> <run_id> <set>       # fidelity (tensor and JPEG input) and latency jobs over adb
python diagnostics/phone_parity_compare.py --phone-dir results/phone/out/<serial> --model <run_id> --set <set>
```

Use one set name per network (we used `v50` for the PM2.5 network and `v50pm10` for PM10): `app/phone_run.sh` copies
a set to the phone only once, so a set name reused for another network would test it on the first network's frames.

The app runs the network with LiteRT on the phone CPU and reads the input order, normalisation and class names from
the sidecar. The later-year networks use `--role val` (December 2024 frames). `MUTE_MEDIA=1 bash app/phone_run.sh ...`
mutes the phone's media volume during the jobs and restores it afterwards.

## Trained networks

The later-year networks (trained on January to November 2024, December 2024 for validation; PM2.5, PM10 and AQI,
image and weather inputs) are attached to this repository's v1.1 release as `twaq-cam-networks.zip` (the same networks
as in v1.0): PyTorch checkpoints
(`best.pt`, `config.json`, `metrics.json`, `history.csv`) and, for PM2.5 and PM10, the LiteRT models with their JSON
sidecars as run on the phones. Put a run folder under `results/runs/` to evaluate or export it.

## Licence

- Code: PolyForm Noncommercial License 1.0.0 (`LICENSE.md`), research and other non-commercial use.
- Trained networks: CC BY-NC 4.0 (the licence file in `twaq-cam-networks.zip`).
- Dataset: CC BY 4.0, with the MOENV attribution, as stated in the TWAQ-Cam record.
- PE-PM2.5 (cloned into `external/`) and the LiteRT headers and runtime (downloaded by `app/native/build.sh`) keep
  their own licences and are not part of this repository.
