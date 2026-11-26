# TWAQ-Cam code: image-based air quality estimation from station cameras, with on-device inference

Code for *A Systematic Evaluation of Multimodal Inputs for Mobile Image-Based Air Quality Monitoring*
(manuscript under review; the citation is added when it appears). It trains and evaluates PM2.5, PM10 and AQI
estimators from camera frames of five Taiwanese air quality monitoring stations plus hourly weather, compares them with
non-image baselines and prior methods on month-blocked, station-blocked and later-year splits, and runs the exported
networks on Android phones with Google LiteRT. The data are the TWAQ-Cam dataset,
https://doi.org/10.5281/zenodo.24550423.

![The five station cameras in 2024 (top) and 2025-26 (bottom)](docs/images/stations.jpg)
Frames: Ministry of Environment (MOENV), Taiwan, open data (Open Government Data License v1; CC BY 4.0 for frames
before 2024-07-04).

## Main results

Month-blocked cross-validation on 2024, RMSE as mean ± SD over the six folds (µg/m³; AQI points). Persistence and the
nearest station are scored on the rows where they exist.

| Target | Image + weather | Image only | Gradient-boosted trees | Persistence (1 h) | Nearest station |
|---|---|---|---|---|---|
| PM2.5 | 6.29 ± 0.59 | 6.98 ± 0.75 | 10.52 ± 1.13 | 5.29 ± 0.58 | 6.28 ± 0.49 |
| PM10 | 14.65 ± 2.38 | 15.50 ± 2.46 | 18.43 ± 1.55 | 9.58 ± 1.05 | 15.43 ± 2.08 |
| AQI | 18.47 ± 1.41 | 19.83 ± 1.05 | 25.66 ± 2.61 | 4.72 ± 0.74 | 10.73 ± 0.76 |

Later year (trained on 2024, tested on October 2025 to November 2026): image + weather RMSE 7.97 (PM2.5) and 19.61
(PM10). On the phones (Google Pixel 9a, Redmi Note 13 Pro+ 5G) the exported networks match the float32 desktop
network to within 2.1e-4 µg/m³ from the JPEG file, with a median inference time of 19.0 and 31.5 to 31.7 ms.

## Layout

| Path | What |
|---|---|
| `aq/` | Python package: `paths` (where data and results live), `labels`, `splits`, `moenv`, `weather`, `manifest_2025`, `cache`, `data`, `model`, `train`, `convergence`, `queue`, `evaluate` (later-year test), `baselines`, `zhu2019` and `pe_pm25` (prior methods), `metrics`, `analysis` (statistics), `random_split`, `params`, `sensitivity`, `export` |
| `configs/queues/` | the experiment queues, one job per line |
| `scripts/` | `run_all.sh` / `stop_all.sh` (run or pause every queue; resume = run again), `crawl_moenv_images.py` (station camera frames) |
| `diagnostics/` | phone parity (`phone_parity_*`), `litert_eval.py` (LiteRT accuracy on the desktop) |
| `app/` | Flutter app (`airquality_app/`), LiteRT C shim (`native/`), `phone_run.sh` (measurement jobs over adb), `setup_toolchain.sh` |
| `tests/` | `python -m pytest -q tests` |
| `data/` | the dataset (not in git): the Zenodo record unpacked here, or point `AQ_DATA` to it |
| `results/` | outputs (not in git): runs, baselines, logs; or point `AQ_RESULTS` elsewhere |

## Requirements

Linux, conda, an NVIDIA GPU with CUDA and 12 GB of memory, about 140 GPU-hours for all experiment queues on such a
card, and about 30 GB of disk for the frame caches next to the dataset. `environment.yml` (env `aq`) holds the versions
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
splits/                                                     month6, transfer, oyear, random_* role files
moenv/hourly_<site>.csv                                     MOENV hourly records (labels, baselines)
weather/codis/<station>/                                    the CODiS files of step 2
```

## Reproduce

```bash
conda env create -f environment.yml && conda activate aq
python -m pytest -q tests
python -m aq.cache --tag 2024 --dct                # decode the frames once into data/cache (and the DCT inputs)
python -m aq.cache --tag 2025_26
git clone https://github.com/lizhangray/PE-PM2.5 external/PE-PM2.5 && git -C external/PE-PM2.5 checkout 52e7552
python -m aq.pe_pm25 cache                         # PE-PM2.5 inputs (the authors' code, not part of this repository)
python -m aq.zhu2019 features                      # Zhu et al. (our reimplementation)
python -m aq.zhu2019 fit --scheme month6
bash scripts/run_all.sh T01 T2 T3 T4 R RETRY      # every network and baseline, then the later-year test and the
                                                   # weather sensitivity; resumable: run it again after a crash
python -m aq.baselines --scheme oyear              # later-year persistence and nearest station
python -m aq.analysis                              # statistics: results/analysis/claims.json
python -m aq.random_split                          # random-split leakage: results/analysis/random_split_copy.json
python -m aq.params                                # parameter counts: results/analysis/params.json
```

Every training run early-stops on its validation split and writes `results/runs/<run_id>/` (`config.json`,
`metrics.json`, `predictions_test.csv`). If early stopping ends a run whose best epoch is the third or earlier, the run
is trained once more with seed 43 (`aq.convergence`) and the analysis uses that run.

| Paper | Output |
|---|---|
| Sect. 5.1, random split (84 to 86%, RMSE 5.06) | `results/analysis/random_split_copy.json` |
| Sects. 6.1 to 6.3 and 6.5, Fig. 6, Table 3 (RMSE, p) | `results/analysis/claims.json` |
| Fig. 4, month-CV scores of each model | `metrics.json` of each run (`results/runs/`, `results/baselines/`), mean ± SD over the six folds |
| Table 3, parameters | `results/analysis/params.json` |
| Later-year test | `results/runs/<run_id>/oyear_test/` |
| Sect. 6.4, weather errors | `results/sensitivity/` |
| Sect. 6.4, phones | phone workflow below |

## On-device inference

```bash
conda env create -f environment-export.yml && conda activate aq-export
python -m aq.export --run results/runs/<run_id> --out results/phone/models      # .tflite + JSON sidecar, desktop parity
python diagnostics/phone_parity_prep.py --run results/runs/<run_id> --set r50 --n 50 --role val   # env aq (GPU)
python diagnostics/phone_parity_litert.py --model results/phone/models/<run_id> --set r50 --out results/phone
bash app/setup_toolchain.sh                         # Flutter, Android SDK and NDK (you accept the SDK licences)
export PATH=$HOME/tools/flutter-3.47.9/bin:$HOME/Android/Sdk/platform-tools:$PATH   # flutter and adb
bash app/native/build.sh                            # LiteRT C shim (downloads LiteRT 2.3.2 and its C headers)
(cd app/airquality_app && flutter build apk --release)
adb -s <serial> install -r app/airquality_app/build/app/outputs/flutter-apk/app-release.apk
bash app/phone_run.sh <serial> <run_id> r50         # fidelity (tensor and JPEG input) and latency jobs over adb
python diagnostics/phone_parity_compare.py --phone-dir results/phone/out/<serial> --model <run_id> --set r50
```

The app runs the network with LiteRT on the phone CPU and reads the input order, normalisation and class names from
the sidecar. The later-year networks use `--role val` (December 2024 frames). `MUTE_MEDIA=1 bash app/phone_run.sh ...`
mutes the phone's media volume during the jobs and restores it afterwards.

## Trained networks

The later-year networks (trained on January to November 2024, December 2024 for validation; PM2.5, PM10 and AQI,
image and weather inputs) are attached to this repository's release as `twaq-cam-networks.zip`: PyTorch checkpoints
(`best.pt`, `config.json`, `metrics.json`, `history.csv`) and, for PM2.5 and PM10, the LiteRT models with their JSON
sidecars as run on the phones. Put a run folder under `results/runs/` to evaluate or export it.

## Licence

- Code: PolyForm Noncommercial License 1.0.0 (`LICENSE.md`), research and other non-commercial use.
- Trained networks: CC BY-NC 4.0 (the licence file in `twaq-cam-networks.zip`).
- Dataset: CC BY 4.0, with the MOENV attribution, as stated in the TWAQ-Cam record.
- PE-PM2.5 (cloned into `external/`) and the LiteRT headers and runtime (downloaded by `app/native/build.sh`) keep
  their own licences and are not part of this repository.
