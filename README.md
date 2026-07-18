# TSE-Bench

Benchmark harness for **Target Speaker Extraction (TSE)** — run pretrained SOTA
checkpoints on standard test sets and compute comparable metrics.

Scope: **inference + metrics only** (no training). Local GPU. Dataset: **Libri2Mix**.

## Design

Two decoupled stages, connected only by files on disk:

1. **Inference** — per-model, runs in that model's own Docker image (uv-locked
   deps). Reads a shared manifest, writes standardized `.wav` estimates + a
   `run_record.json`. GPU-bound.
2. **Scoring** — one shared image, model-agnostic. Consumes the estimated wavs
   and computes all metrics. CPU-bound.

The contract between them is the manifest + output wavs. Adding a model never
touches scoring code, and scoring is identical across all models — which is what
makes the leaderboard comparable.

```
manifest.jsonl ──► [model image: extract] ──► outputs/<model>/*.wav + run_record.json
                                                        │
                                                        ▼
                                          [scoring image: metrics] ──► results/leaderboard.{md,csv}
```

## Layout

```
configs/        bench + dataset + per-model configs
envs/           uv requirements per stack (used by Docker images)
docker/         one Dockerfile per model stack + scoring; docker-compose.yml
tsebench/       core package (manifest, adapter interface, runner, metrics)
scripts/        thin CLI wrappers around the two stages
data/           datasets (gitignored)
outputs/        estimated wavs + run records (gitignored)
results/        committed leaderboards + plots
```

## Prerequisites

- Docker + NVIDIA Container Toolkit (GPU passthrough).
- [`uv`](https://docs.astral.sh/uv/) for local dev of the core package.
- A generated **Libri2Mix** dataset (see below).

## Quickstart

```bash
# 0. local dev env for the core package
uv sync

# 1. Generate Libri2Mix (heavy; uses the upstream LibriMix generator).
#    See scripts/generate_libri2mix.sh — produces wav16k/min/test/{mix_clean,s1,s2}.
bash scripts/generate_libri2mix.sh /path/to/librimix_out

# 2. Build the TSE manifest (mixture + enrollment + target triples).
uv run python -m tsebench.data.prepare_libri2mix \
    --libri2mix-root /path/to/librimix_out \
    --librispeech-root /path/to/LibriSpeech \
    --subset wav16k/min/test \
    --out data/manifests/libri2mix_test.jsonl

# 3. Run inference for a model (isolated image).
docker compose run --rm clearvoice \
    --manifest data/manifests/libri2mix_test.jsonl \
    --out outputs/clearvoice

# 4. Score all model outputs (shared image).
docker compose run --rm scoring \
    --manifest data/manifests/libri2mix_test.jsonl \
    --outputs outputs --results results
```

## Adding a model

1. Write `tsebench/models/<name>_adapter.py` implementing `TSEModel`
   (`load()` + `extract()`), register it in `tsebench/models/registry.py`.
2. Add `envs/<name>.txt` (uv requirements) and `docker/Dockerfile.<name>`.
3. Add a service in `docker/docker-compose.yml` and a config in
   `configs/models/<name>.yaml`.

That's it — scoring is untouched.

## Status

Phases 1–2 scaffolded (interface, manifest, data prep, config + Docker skeleton).
See the plan / issue tracker for remaining phases (runner, metrics, adapters).
