#!/usr/bin/env bash
# Download the 12 monthly 2025 files of the US DOT / BTS "Reporting Carrier On-Time Performance" table.
set -euo pipefail
mkdir -p data/raw
for m in $(seq 1 12); do
  f="data/raw/2025_${m}.zip"
  [ -s "$f" ] || curl -sSfL -o "$f" "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_${m}.zip" &
done
wait
