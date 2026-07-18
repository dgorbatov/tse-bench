#!/usr/bin/env bash
# Generate Libri2Mix using the upstream LibriMix generator.
# This is heavy (downloads LibriSpeech + WHAM noise, then mixes). Run once.
#
# Usage: scripts/generate_libri2mix.sh /path/to/output_root
set -euo pipefail

OUT="${1:?usage: generate_libri2mix.sh <output_root>}"
WORK="$(mktemp -d)"

echo "[libri2mix] cloning LibriMix generator into $WORK"
git clone https://github.com/JorisCos/LibriMix "$WORK/LibriMix"

echo "[libri2mix] generating into $OUT (16kHz, min mode, clean)"
echo "  NOTE: edit generate_librimix.sh args for freq/mode/type as needed."
cd "$WORK/LibriMix"
# The upstream script downloads LibriSpeech + wham_noise and builds the mixtures.
# For clean TSE benchmarking we only need mix_clean + s1 + s2.
bash generate_librimix.sh "$OUT"

echo "[libri2mix] done -> $OUT"
echo "  Point configs/datasets/libri2mix.yaml:libri2mix_root at this, and"
echo "  librispeech_root at $OUT/LibriSpeech (or wherever LibriSpeech landed)."
