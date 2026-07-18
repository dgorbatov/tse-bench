#!/usr/bin/env bash
# Runs the whole eval on a RunPod GPU pod: install deps, build a Libri2Mix-style
# mini test set, serve the live dashboard immediately, then run each model and
# update the leaderboard as results come in. Models run independently so one
# failing install never blocks the others.
#
# Expects the tsebench repo present at the current directory (cd here first).
#   PORT=8080 N_MIX=100 bash scripts/pod_bootstrap.sh
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PORT="${PORT:-8080}"
N_MIX="${N_MIX:-100}"
DEVICE="${DEVICE:-cuda}"
MANIFEST="data/manifests/mini.jsonl"
LS_ROOT="/workspace/LibriSpeech/test-clean"
export PYTHONUNBUFFERED=1
# runpod images ship an externally-managed system Python (PEP 668) — allow pip.
export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_ROOT_USER_ACTION=ignore
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p results outputs data/manifests logs

log(){ echo "[$(date +%H:%M:%S)] $*"; }

# ---- 0. system + python deps -------------------------------------------------
log "installing system + python deps"
apt-get update -qq && apt-get install -y -qq ffmpeg libsndfile1 sox git wget >/dev/null 2>&1
pip install -q --upgrade pip
pip install -q numpy soundfile librosa tqdm pyyaml pesq pystoi pandas speechbrain
# torch/torchaudio are baked into the runpod image; install only if missing.
python -c "import torch, torchaudio" 2>/dev/null || pip install -q torch torchaudio
pip install -q -e . 2>&1 | tail -1

# ---- 1. dashboard up EARLY (serves / and /logs over the HTTP proxy) ----------
log "starting dashboard on :$PORT (view /logs to follow this bootstrap)"
pkill -f tsebench.report.dashboard 2>/dev/null || true
nohup python -m tsebench.report.dashboard --results results --outputs outputs \
    --logs logs --manifest "$MANIFEST" --clips 6 --port "$PORT" >logs/dashboard.log 2>&1 &

# ---- 2. data: LibriSpeech test-clean ----------------------------------------
if [ ! -d "$LS_ROOT" ]; then
  log "downloading LibriSpeech test-clean (~346MB)"
  ( cd /workspace && wget -q https://www.openslr.org/resources/12/test-clean.tar.gz \
      && tar xzf test-clean.tar.gz && rm -f test-clean.tar.gz )
fi

log "building mini test set (n=$N_MIX)"
python -m tsebench.data.make_mini_testset --librispeech-root "$LS_ROOT" \
    --out-dir data/mini --manifest "$MANIFEST" --n-mix "$N_MIX" --sr 16000 2>&1 | tee logs/data.log

score(){ python -m tsebench.metrics.aggregate --manifest "$MANIFEST" \
           --outputs outputs --results results 2>&1 | tee -a logs/score.log; }

# ---- 3. model: WeSep BSRNN (VoxCeleb; cross-domain data point) ---------------
run_wesep(){
  log "WeSep: install"
  git clone -q https://github.com/wenet-e2e/wesep.git /workspace/wesep 2>/dev/null || true
  pip install -q -r /workspace/wesep/requirements.txt >/dev/null 2>&1
  pip install -q -e /workspace/wesep >/dev/null 2>&1
  log "WeSep: inference"
  python -m tsebench.inference.runner --model wesep_bsrnn --manifest "$MANIFEST" \
      --out outputs/wesep_bsrnn --device "$DEVICE" && score
  log "WeSep: done"
}

# ---- 4. model: ESPnet TD-SpeakerBeam (Libri2Mix; validated anchor) -----------
run_espnet(){
  log "ESPnet: install"
  pip install -q espnet espnet_model_zoo >/dev/null 2>&1
  log "ESPnet: inference"
  python -m tsebench.inference.runner --model espnet_speakerbeam --manifest "$MANIFEST" \
      --out outputs/espnet_speakerbeam --device "$DEVICE" && score
  log "ESPnet: done"
}

run_wesep  2>&1 | tee logs/wesep.log  || log "WeSep FAILED (see logs/wesep.log)"
run_espnet 2>&1 | tee logs/espnet.log || log "ESPnet FAILED (see logs/espnet.log)"

log "ALL DONE. dashboard still serving on :$PORT"
log "final leaderboard:"; cat results/leaderboard.md 2>/dev/null || true
# keep the container foreground alive so the dashboard stays up
wait
