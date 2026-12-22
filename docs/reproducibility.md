# Reproducibility

## One-command paths

```bash
# Environment (exact versions from uv.lock); the vjepa2 extra adds timm for torch.hub
uv sync --extra vjepa2

# Unit tests + smoke experiment (CPU, no downloads, < 1 minute)
uv run pytest -v
bash scripts/run_smoke.sh

# Full pipeline (GPU, requires weights and data)
bash scripts/download_weights.sh          # V-JEPA 2, DINOv2, Cosmos 3 Nano (HF_TOKEN for Cosmos)
bash scripts/generate_cosmos3_trajectories.sh
bash scripts/run_baseline.sh               # Euclidean head over the sweep's dimensions and seeds
bash scripts/run_curvature_sweep.sh both
bash scripts/make_report.sh               # regenerates every table and figure from outputs/
```

## Seeds

- `seed` in the experiment config seeds `torch` (CPU and CUDA) at the start of `run()`.
- The synthetic dataset and synthetic encoder are seeded independently of the training seed so
  that changing `seed` changes only the head initialisation and data order.
- The frozen projection and the initial weights inside every predictor head are seeded by
  `models.head.seed`, which defaults to `${seed}`, so that the Euclidean and hyperbolic heads
  see the *same* projected latents and start from the same weights at the same seed, and a
  seed sweep varies the head initialisation as well as the data order.
- Sweeps run `seed ∈ {0, 1, 2}`; tables report mean ± std over seeds.
- Cosmos 3 generation is seeded per prompt; the seed is stored in `manifest.jsonl`.

Full determinism on GPU additionally requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
`torch.use_deterministic_algorithms(True)`; these are not enabled by default because they slow
attention kernels, and seed-to-seed variance is reported anyway.

## Lockfile

`uv.lock` pins every dependency (including transitive ones) and is committed. `uv sync` installs
exactly those versions. CI installs the same versions: torch as the CPU build of the locked
release, from the PyTorch wheel index for speed, and everything else constrained to the lockfile
(`uv export` gives the versions). It used to take the newest release of each package, and went
red with no commit changed on the day torch 2.16 removed `torch.jit.script`, which geoopt calls
when it is imported. Do not edit `uv.lock` by hand; run `uv lock` after changing
`pyproject.toml`.

torch is bounded below 2.16 in `pyproject.toml` for that reason: geoopt 0.5.1 is its latest
release and nothing in this package imports without it. Lift the bound when a geoopt release
supports newer torch.

## Weights and data provenance

- Encoder weights: model id and optional `revision` (commit hash) in `configs/models/*.yaml`.
  Pin a `revision` before reporting results; the resolved config is saved next to every run.
- DROID: version recorded in `data/droid/metadata.json` by the user's download.
- Cosmos 3 outputs: model revision and seed in `data/cosmos3/manifest.jsonl`.

## What every run writes

```text
outputs/<experiment>/geometry=<name>,K=<curvature>,dim=<latent_dim>,seed=<seed>/
├── config.yaml                 # fully resolved Hydra config (no ${...} left), including seed, data root and model ids
├── metrics.json                # geometry + curvature + latent_dim + seed + provenance + latent-cache record + per-task metrics + train loss history
├── <task>_curves.csv           # one per task: error vs horizon, dist0 vs depth, divergence vs horizon, seen vs unseen
└── hydra/                      # Hydra's own logs and override records
```

`metrics.json` carries a `provenance` block: the device the run actually used (`HWM_DEVICE`
overrides the config), the Python, torch, geoopt and package versions, and the git commit of the
source checkout (`null` from an installed wheel). It is written last and in one step, through a
temporary file, so a `metrics.json` on disk means the run finished; a run that was killed leaves
none, and the report stops with the file named if it ever meets one it cannot parse.

Training stops with `FloatingPointError` at the first non-finite loss and writes no
`metrics.json`. A diverged run is therefore a missing run with an error in the Hydra log, never a
row of NaN that the tables would leave out of a mean; the `n_seeds` column of
`tables/summary.md` shows how many seeds each configuration has.

The seed is part of the directory name so the three seeds of a sweep never overwrite each other
and the report can show mean ± std. The report (`outputs/report/`) is a pure function of these
files: running `make_report.sh` twice gives byte-identical output (see `outputs/README.md` for
the list of tables and figures).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `HF_TOKEN` | unset | Authenticates Hugging Face downloads (needed for gated Cosmos 3) |
| `DATA_ROOT` | `data` | Root for datasets |
| `CKPT_ROOT` | `checkpoints` | Root for encoder weights and trained heads |
| `HWM_DEVICE` | config `device` (`cpu`) | Forces the device (CI sets `cpu`) |

A variable that is set but blank counts as unset. `.env.example` lists `DATA_ROOT=` and
`CKPT_ROOT=` with no value and the run scripts export `.env` as it stands; `paths.py` reads every
variable through one helper and the trainer drops blank ones before the config is resolved, so
`${oc.env:DATA_ROOT,data}` gives `data/droid` rather than `/droid`.

## Latents shared across the runs of a sweep

The encoder is frozen, so the 90 runs of a hyperbolic sweep and the 15 of the baseline all get
the same latents from the same frames. With `training.latent_cache: true` (set by
`baseline_euclidean.yaml`, `poincare_sweep.yaml` and `lorentz_sweep.yaml`; off otherwise) the
first run writes each split's encoder outputs to `training.latent_cache_dir`
(`DATA_ROOT/latent_cache/<key>.pt`) and later runs read them. Three things keep an old file from
reaching a new result (`training/latent_cache.py`):

- **The key is a fingerprint of what produced the file.** For the encoder: its class, its config
  section (`normalize_reps`, `pooling`, the pinned `hub_ref` or `revision`) and a checksum of
  every parameter and buffer actually loaded. For the data: the resolved data config, the split
  and the content, either the dataset's own `fingerprint()` (the Cosmos 3 loader hashes the bytes
  of its rollout files with its windows and action statistics) or a hash of every item. Other
  weights, another option, regenerated rollouts or another stride give another key, and the old
  file is never opened.
- **Every reuse is spot-checked.** `training.latent_cache_verify` items (default 8, drawn
  differently by each run) are encoded again and compared with the stored rows. A mismatch means
  something the fingerprint does not see has changed, such as the encoder's code; the split is
  encoded again and the file replaced, with a warning in the log.
- **Every run records what it did.** `metrics.json` has a `latent_cache` block with, per split,
  the key, the file, the number of items checked and `status`: `written`, `hit` or `replaced`
  (`null` when the cache is off).

A seed gives the same numbers whether its run wrote the cache, reused it or ran without one: the
cache never draws from the global random generator, so the head sees the same data order
(`tests/test_smoke_experiment.py` compares the three). Deleting the directory is always safe; the
next run encodes again. The cache keeps a split in memory, so it is refused when
`training.cache_latents` is off.

`training.cache_latents` (default `true`) encodes the training set once with the frozen encoder
and trains the head on cached latents, and lets the tasks share one pass of the encoder over the
evaluation set instead of one pass each; set it to `false` only when the latents do not fit in
memory.
