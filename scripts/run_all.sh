#!/usr/bin/env bash
# รัน CPU และ GPU ทุก Configuration ซ้ำ RUNS รอบ แล้วสรุปเวลาไว้ที่ outputs/summary.csv
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=${RUNS:-5}
SIZES=${SIZES:-"256 512 1024 2048"}
THREADS=${THREADS:-"32 64 128 256 512 1024"}
OUT=outputs/summary.csv

mkdir -p outputs
echo "device,N,threads,run,time_ms" > "$OUT"

for n in $SIZES; do
  for r in $(seq 1 "$RUNS"); do
    t=$(./cpu "$n" | awk '/Execution Time/ {print $3}')
    echo "cpu,$n,-,$r,$t" | tee -a "$OUT"
  done
  for th in $THREADS; do
    for r in $(seq 1 "$RUNS"); do
      t=$(./gpu "$n" "$th" | awk '/Execution Time/ {print $3}')
      echo "gpu,$n,$th,$r,$t" | tee -a "$OUT"
    done
  done
done

echo "Saved: $OUT"
