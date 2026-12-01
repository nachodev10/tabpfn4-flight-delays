#!/usr/bin/env bash
# One command to reproduce everything:  TABPFN_TOKEN=... ./run_all.sh
# Note: the Prior Labs free tier allows ~2 runs of >=1M training rows per day (5M tokens/day).
set -euo pipefail
pip install -q -r requirements.txt
bash src/download_data.sh
python src/prepare_data.py
for n in 100000 300000 1000000 3000000 0; do python src/run_experiment.py --model xgb --n-train $n; done
for n in 100000 300000 1000000 0; do python src/run_experiment.py --model v4 --n-train $n; done
python src/run_experiment.py --model v3.5 --n-train 1000000
python src/analyze.py
