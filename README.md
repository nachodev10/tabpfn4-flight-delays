# Will my flight be late? TabPFN-4 on every US flight of 2025

**Advent of TabPFN-4 · Door 01 "Go Big" · Track 1 (Apply it) + Track 3 (how accuracy and runtime scale)**

A problem everyone has lived through: *will this flight arrive 15+ minutes late?*
We give TabPFN-4 **all 6.86 million US domestic flights of 2025** in one context and predict delays using only what is known at booking time (airline, route, schedule, date). No feature engineering, no tuning, no sampling.

![scaling](results/scaling.png)

## Headline results (classification: arrival delay ≥ 15 min, 20,000 held-out flights)

| Model | Training rows | ROC AUC | Log loss | Accuracy | Time (fit + predict) | Hardware |
|---|---:|---:|---:|---:|---:|---|
| **TabPFN-4** | 100,000 | 0.731 | 0.472 | 79.1% | 16 s | Prior Labs API (cloud GPU) |
| **TabPFN-4** | 300,000 | 0.750 | 0.459 | 79.8% | 21 s | Prior Labs API (cloud GPU) |
| **TabPFN-4** | 1,000,000 | 0.766 | 0.446 | 80.6% | 55 s | Prior Labs API (cloud GPU) |
| **TabPFN-4** | **6,859,484 (all)** | **0.788** | **0.429** | **81.6%** | 578 s | Prior Labs API (cloud GPU) |
| TabPFN-3.5 | 1,000,000 (its max) | 0.766 | 0.447 | 80.6% | ~1,607 s* | Prior Labs API (cloud GPU) |
| XGBoost | 100,000 | 0.682 | 0.516 | 77.3% | 4 s | local, 2 vCPU |
| XGBoost | 300,000 | 0.712 | 0.487 | 78.4% | 8 s | local, 2 vCPU |
| XGBoost | 1,000,000 | 0.739 | 0.468 | 79.1% | 28 s | local, 2 vCPU |
| XGBoost | 3,000,000 | 0.752 | 0.460 | 79.5% | 71 s | local, 2 vCPU |
| XGBoost | 6,859,484 (all) | 0.756 | 0.457 | 79.6% | 166 s | local, 2 vCPU |

Base rate: 22.3% of flights arrive 15+ minutes late (always predicting "on time" gives 77.7% accuracy, so AUC and log loss are the metrics to watch).
Full per-run log: [`results/runs.csv`](results/runs.csv).
\* The TabPFN-3.5 run outlived the client's polling window, so its result was fetched afterwards by prediction id (`src/recover_prediction.py`); its time is approximate (from submission to retrieval; the server reports 1,602 s of prediction).

### What the extra rows buy
- **Going from 100k to 6.86M rows lifts TabPFN-4 from 0.731 to 0.788 AUC** (+0.057) and cuts log loss by 9%. The curve has not flattened: more context keeps helping.
- **The 10x jump: TabPFN-3.5 tops out at 1M rows (0.766 AUC, ~27 min); TabPFN-4 takes all 6.86M and reaches 0.788 AUC in under 10 min.** At the same 1M rows the two models are tied on accuracy (0.766 vs 0.766 AUC), but TabPFN-4 is ~29x faster (55 s vs ~1,607 s). The +0.022 AUC and the 4% lower log loss come from the rows TabPFN-3.5 cannot take.
- **TabPFN-4 on 300k rows already matches XGBoost on 3M rows** (0.750 vs 0.752).
- **With everything, TabPFN-4 beats XGBoost on everything by +0.032 AUC**, where XGBoost's own curve flattens after ~3M rows.
- The whole year of US air traffic fits in a single context, in under 10 minutes of wall clock through the API.

## Setup

| | |
|---|---|
| Data | US DOT / BTS *Reporting Carrier On-Time Performance*, Jan–Dec 2025 (public, [transtats.bts.gov](https://www.transtats.bts.gov/)). Cancelled and diverted flights removed → **6,879,484 flights**. |
| Features (11, all known before departure) | month, day of month, day of week, airline, flight number, origin, destination (categorical), scheduled departure & arrival time, scheduled block time, distance |
| Targets | `ArrDel15` (classification). Regression on arrival delay minutes (clipped to [-60, 300]) is the next step. |
| Split | A fixed random 20,000-flight test set (seed 42). The remaining 6,859,484 flights are shuffled once; each smaller training set is a prefix, so samples are nested. |
| TabPFN | `tabpfn-client 0.11.2`, `model_path="v4_default"` (and `"v3.5_default"`), server defaults (4 estimators for v4), categorical indices passed, no tuning. |
| Baseline | XGBoost 3.4 `hist`, 600 trees, depth 9, lr 0.08, same features (categories as integer codes). |
| Timing | Wall clock from `fit()` until predictions are back, measured on the client; includes upload and queueing. XGBoost timed locally on a 2-vCPU ARM machine. |

## How to run

```bash
git clone https://github.com/nachodev10/tabpfn4-flight-delays && cd tabpfn4-flight-delays
export TABPFN_TOKEN=...          # free key from https://platform.priorlabs.ai
./run_all.sh                     # download → prepare → all runs → plot
```

Single run: `python src/run_experiment.py --model v4 --task clf --n-train 0` (`0` = all rows). Each run appends one row to `results/runs.csv`; `python src/analyze.py` redraws the plot.

Note on quota: a run with ≥1M training rows costs ~2M tokens, so the free daily quota (5M) allows about two of them per day.

## Repository

```
run_all.sh              one command, end to end
src/download_data.sh    fetch the 12 monthly BTS files
src/prepare_data.py     clean and save data/flights_2025.parquet
src/run_experiment.py   one model × task × training size → results/runs.csv
src/recover_prediction.py  fetch a long run's result by id if the client stopped waiting
src/analyze.py          scaling plot + AUC by route rarity
results/                runs.csv, scaling.png
```

## Honest notes
- Random split, not a time split: this measures how well the model learns the 2025 delay structure, not a forecast of 2026.
- Only booking-time features; no weather or upstream-delay data, which caps achievable AUC for any model.
- TabPFN runs on Prior Labs' cloud GPUs; the API does not report the GPU type, so hardware is listed as "Prior Labs API".
- We looked for a "rare routes gain most" effect; gains were roughly uniform across route frequency, so we don't claim it (`results/auc_by_route_rarity.csv`).

## License
Apache 2.0. Built by Ignacio Ibaibarriaga for the Advent of TabPFN-4.
