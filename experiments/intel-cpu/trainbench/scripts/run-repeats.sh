#!/usr/bin/env bash
# Runs the frozen benchmark several times and leaves one run directory per repeat.
#
# usage: scripts/run-repeats.sh LABEL REPEATS [cargo feature flags]
#   e.g. scripts/run-repeats.sh base-default 3
#        scripts/run-repeats.sh base-v4 3 --features x86-v4
#
# Run from the trainbench directory on an otherwise idle machine, with the data prepared in
# `data/`. Builds with `x86-v4` use their own target directory so the two builds do not collide.
set -euo pipefail

label=${1:?usage: run-repeats.sh LABEL REPEATS [cargo feature flags]}
repeats=${2:?usage: run-repeats.sh LABEL REPEATS [cargo feature flags]}
shift 2

target=../target
case "$*" in *x86-v4*) target=../target-v4 ;; esac
export CARGO_TARGET_DIR=$target
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}

cargo build --release -p trainbench "$@"
for i in $(seq 1 "$repeats"); do
    "$target/release/trainbench" train \
        --config configs/baseline-v1.json --data data \
        --out "runs/$label-$i" --label "$label-$i"
done
"$target/release/trainbench" summary $(for i in $(seq 1 "$repeats"); do echo "runs/$label-$i"; done)
