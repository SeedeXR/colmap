#!/bin/bash
# COLMAP macOS interrupt (process-contract) regression test.
#
# Sends SIGINT/SIGTERM mid-run to feature_extractor, exhaustive_matcher and
# mapper and asserts each exits with 128+signal (130/143) within a deadline
# instead of hanging. Guards the queue-driven worker shutdown in
# controllers/feature_extraction.cc + feature_matching_utils.cc: a worker that
# quits on the interrupt by itself deadlocks the pipeline.
#
# Usage: scripts/macos/interrupt_regression.sh [--bin PATH] [--dataset DIR]
# Exit code 0 = all commands stopped cleanly; non-zero = a hang or wrong code.

set -u

BIN="${COLMAP_BIN:-build/src/colmap/exe/colmap}"
DATASET="${COLMAP_DATASET:-datasets/south-building}"
NUM_IMAGES=32
DEADLINE_S=60

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --dataset) DATASET="$2"; shift 2;;
    *) echo "unknown arg: $1"; exit 2;;
  esac
done

if [[ ! -x "$BIN" ]]; then echo "FAIL: colmap binary not found: $BIN"; exit 2; fi
BIN="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"
DATASET="$(cd "$DATASET" && pwd)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/images" "$WORK/sparse"
ls "$DATASET/images" | sort | head -"$NUM_IMAGES" | while read -r f; do
  ln -s "$DATASET/images/$f" "$WORK/images/$f"
done

FAILED=0

# expect_stop DELAY SIGNAL CMD... : run CMD, signal it after DELAY seconds,
# require exit 128+signum within DEADLINE_S.
expect_stop() {
  local delay="$1" sig="$2"; shift 2
  local want=$((128 + $(kill -l "$sig")))
  "$BIN" "$@" >"$WORK/log" 2>&1 &
  local pid=$!
  sleep "$delay"
  kill -"$sig" "$pid"
  local waited=0
  while kill -0 "$pid" 2>/dev/null && [[ $waited -lt $DEADLINE_S ]]; do
    sleep 1; waited=$((waited + 1))
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid"; wait "$pid" 2>/dev/null
    echo "FAIL  $1 $sig: still running ${DEADLINE_S}s after the signal (hang)"
    FAILED=1; return
  fi
  wait "$pid"; local code=$?
  if [[ $code -eq $want ]]; then
    echo "PASS  $1 $sig: exit $code after ~${waited}s"
  else
    echo "FAIL  $1 $sig: exit $code, expected $want"; FAILED=1
  fi
}

# Fully prepared databases so matching / mapping have real work to interrupt.
"$BIN" feature_extractor --image_path "$WORK/images" \
  --database_path "$WORK/feat.db" --SiftExtraction.first_octave 0 >/dev/null 2>&1
cp "$WORK/feat.db" "$WORK/matched.db"
"$BIN" exhaustive_matcher --database_path "$WORK/matched.db" >/dev/null 2>&1

expect_stop 3 INT feature_extractor --image_path "$WORK/images" \
  --database_path "$WORK/e_int.db"
expect_stop 3 TERM feature_extractor --image_path "$WORK/images" \
  --database_path "$WORK/e_term.db"
cp "$WORK/feat.db" "$WORK/m_int.db"
expect_stop 2 INT exhaustive_matcher --database_path "$WORK/m_int.db"
cp "$WORK/feat.db" "$WORK/m_term.db"
expect_stop 2 TERM exhaustive_matcher --database_path "$WORK/m_term.db"
expect_stop 2 INT mapper --image_path "$WORK/images" \
  --database_path "$WORK/matched.db" --output_path "$WORK/sparse"

echo "-----"
if [[ $FAILED -eq 0 ]]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
exit $FAILED
