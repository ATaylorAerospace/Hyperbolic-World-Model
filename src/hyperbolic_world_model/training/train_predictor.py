"""Train a predictor head on top of a frozen encoder, then run the configured tasks.

Hydra entry point::

    python -m hyperbolic_world_model.training.train_predictor experiments=smoke
    python -m hyperbolic_world_model.training.train_predictor experiments=poincare_sweep --multirun

Invariants enforced here (see docs/methodology.md):
    * ``encoder.assert_frozen()`` runs before the first optimiser step and again before writing
      any checkpoint; only ``predictor.state_dict()`` is ever saved.
    * the loss is ``predictor.loss`` = squared geodesic distance in the head's geometry.
    * the geometry, curvature, latent dimension and seed are written next to every metric.
    * every configured task is built, and checked against the evaluation data, *before* the
      encoder is loaded or anything is trained, so a misconfigured task, an empty split or an
      invalid held-out combination fails in seconds.
    * when ``data.holdout_combinations`` is set, the head is trained on the seen
      (embodiment, primitive) combinations only, so the compositional-generalisation task
      evaluates combinations the head never saw.
    * training stops with ``FloatingPointError`` at the first non-finite loss, so a diverged head
      or a corrupt batch never writes a ``metrics.json`` full of NaN that a report would then
      quietly leave out of its means.
    * ``metrics.json`` is written once, through a temporary file, with the device and the
      package versions the run used; ``config.yaml`` is saved with every interpolation resolved.
    * with ``training.latent_cache`` the encoder outputs of each split are kept on disk and
      shared by every run with the same encoder and data (``training/latent_cache.py``): the
      file is named by a fingerprint of both, spot-checked on every reuse, and ``metrics.json``
      records whether the run wrote, reused or replaced it.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from hyperbolic_world_model.data import build_dataset
from hyperbolic_world_model.data.synthetic import collate
from hyperbolic_world_model.models.registry import ModelBundle, build_model
from hyperbolic_world_model.paths import ckpt_root, device_override, drop_blank_env
from hyperbolic_world_model.tasks import Task, build_task
from hyperbolic_world_model.tasks.base import EncoderCache
from hyperbolic_world_model.tasks.compositional_generalization import (
    normalise_holdout,
    split_dataset_by_combination,
)
from hyperbolic_world_model.training.latent_cache import build_latent_store
from hyperbolic_world_model.training.riemannian_optim import build_optimizer

log = logging.getLogger(__name__)


def resolve_config_dir(module_file: str | os.PathLike[str] = __file__) -> str:
    """Hydra config directory: the source checkout's ``configs/`` or the copy shipped in the wheel.

    The wheel force-includes ``configs/`` as ``hyperbolic_world_model/configs`` so the
    ``hwm-train`` console script works from a non-editable install, not only from a checkout.
    """
    here = Path(module_file).resolve()
    candidates = [here.parents[3] / "configs", here.parents[1] / "configs"]
    for cand in candidates:
        if (cand / "config.yaml").exists():
            return str(cand)
    raise FileNotFoundError(
        "no Hydra config directory found; looked in "
        + ", ".join(str(c) for c in candidates)
        + " (a source checkout keeps configs/ at the repository root; the wheel ships a copy)"
    )


CONFIG_DIR = resolve_config_dir()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_subset(dataset: Dataset, holdout) -> Dataset:
    """The seen-combination subset of ``dataset`` when ``holdout`` is non-empty, else ``dataset``."""
    holdout = normalise_holdout(holdout)
    if not holdout:
        return dataset
    seen, held = split_dataset_by_combination(dataset, holdout)
    log.info(
        "training on %d seen items; %d items of held-out combinations %s excluded",
        len(seen),
        len(held),
        [list(c) for c in holdout],
    )
    return Subset(dataset, seen)


def build_tasks(cfg: DictConfig) -> list[Task]:
    """Instantiate every task in ``cfg.tasks`` (done before training so bad configs fail fast).

    Raises:
        ValueError: if a task is listed twice. Results are keyed by task name in
            ``metrics.json`` and in ``<task>_curves.csv``, so the second would overwrite the first.
    """
    tasks = [build_task(OmegaConf.to_container(task_cfg, resolve=True)) for task_cfg in cfg.tasks]
    names = [task.name for task in tasks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(
            f"tasks listed more than once: {repeated}; results are stored per task name, so a "
            "repeated task would overwrite the earlier one (run the variants as separate runs)"
        )
    return tasks


def non_finite_loss_error(
    bundle: ModelBundle, epoch: int, step: int, z: torch.Tensor, actions: torch.Tensor
) -> FloatingPointError:
    """The error raised when the training loss is NaN or infinite, saying where it came from."""
    if not bool(torch.isfinite(z).all()):
        cause = "the encoder latents of this batch are not finite (check the frames)"
    elif not bool(torch.isfinite(actions).all()):
        cause = "the actions of this batch are not finite (check the data and its normalisation)"
    else:
        cause = (
            "the inputs are finite, so the head diverged (lower training.lr, keep "
            "training.grad_clip set, or lower models.head.max_radius)"
        )
    return FloatingPointError(
        f"non-finite training loss at epoch {epoch}, step {step} "
        f"({bundle.manifold.name}, K={bundle.manifold.curvature}, "
        f"dim={bundle.predictor.latent_dim}): {cause}"
    )


@torch.no_grad()
def encode_dataset(
    bundle: ModelBundle, dataset: Dataset, batch_size: int, device: str
) -> TensorDataset:
    """Run the frozen encoder over the whole dataset once and return ``(latents, actions)`` tensors.

    The encoder never changes, so re-encoding every epoch only burns compute: with the 1B-parameter
    ViT-g the encoder forward dominates a head-training step. Latents live on ``device``.
    """
    bundle.encoder.assert_frozen()
    # The loader carries its own generator so this pass takes nothing from the global one: the
    # head's data order is then the same whether the latents were encoded here or read from the
    # on-disk cache (training/latent_cache.py).
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator(),
    )
    zs, acts = [], []
    for batch in loader:
        zs.append(bundle.encoder.encode(batch["frames"].to(device)))
        acts.append(batch["actions"].to(device))
    return TensorDataset(torch.cat(zs), torch.cat(acts))


def train(
    bundle: ModelBundle,
    dataset,
    cfg: DictConfig,
    device: str,
    encoded: TensorDataset | None = None,
) -> list[dict[str, float]]:
    """Optimise the head only. Returns a per-epoch log.

    With ``training.cache_latents`` (default true) the dataset is encoded once by
    :func:`encode_dataset` and the epochs iterate over cached latents; otherwise frames are
    re-encoded every step (only useful when the latents do not fit in memory). ``encoded`` is the
    already encoded ``(latents, actions)`` of ``dataset`` (from the on-disk latent cache); when
    given, the encoder is not run at all.
    """
    bundle.encoder.assert_frozen()
    head = bundle.predictor.train()
    opt = build_optimizer(
        head.trainable_parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )
    batch_size = int(cfg.training.batch_size)
    cache = bool(cfg.training.get("cache_latents", True))
    if encoded is not None and not cache:
        raise ValueError("pre-encoded latents were passed but training.cache_latents is off")
    if cache:
        if encoded is None:
            encoded = encode_dataset(bundle, dataset, batch_size, device)
        loader = DataLoader(encoded, batch_size=batch_size, shuffle=True)
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=False
        )
    history: list[dict[str, float]] = []
    for epoch in range(int(cfg.training.epochs)):
        total, n = 0.0, 0
        t0 = time.time()
        for step, batch in enumerate(loader):
            if cache:
                z, actions = batch
            else:
                frames = batch["frames"].to(device)
                actions = batch["actions"].to(device)
                with torch.no_grad():
                    z = bundle.encoder.encode(frames)
            pred, target = head(z, actions)
            loss = head.loss(pred, target)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                # One NaN update makes every weight NaN; stop before it reaches the results.
                raise non_finite_loss_error(bundle, epoch, step, z, actions)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.training.grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    head.trainable_parameters(), float(cfg.training.grad_clip)
                )
            opt.step()
            total += loss_value * z.shape[0]
            n += z.shape[0]
        rec = {"epoch": epoch, "loss": total / max(n, 1), "seconds": time.time() - t0}
        history.append(rec)
        log.info("epoch %d  loss=%.5f  (%.1fs)", epoch, rec["loss"], rec["seconds"])
    bundle.encoder.assert_frozen()
    return history


def evaluate(
    bundle: ModelBundle,
    dataset,
    cfg: DictConfig,
    device: str,
    tasks: list[Task] | None = None,
    encoded: torch.Tensor | None = None,
) -> list[Any]:
    """Run every task listed in ``cfg.tasks`` (or the pre-built ``tasks``) and return the results.

    With ``training.cache_latents`` (default true) the tasks share one :class:`EncoderCache`, so
    the frozen encoder runs over the evaluation data once instead of once per task. ``encoded``
    is the ``(N, T, D)`` encoder output of every item of ``dataset`` (from the on-disk latent
    cache); when given, the shared cache starts full and the tasks that stream the dataset do not
    run the encoder.
    """
    out = []
    if bool(cfg.training.get("cache_latents", True)):
        bundle.encoder_cache = EncoderCache(dataset)
        if encoded is not None:
            bundle.encoder_cache.put(dataset, range(len(dataset)), encoded)
    try:
        for task in build_tasks(cfg) if tasks is None else tasks:
            res = task.run(bundle, dataset, device=device)
            log.info("task %s (%s, K=%s): %s", res.task, res.geometry, res.curvature, res.metrics)
            out.append(res)
    finally:
        bundle.encoder_cache = None  # the latents are only valid for this dataset and this call
    return out


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    """Commit of the source checkout the package runs from, or ``None`` (a wheel, no git)."""
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():  # an installed wheel: never report an enclosing repository
        return None
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def provenance(device: str | None = None) -> dict[str, Any]:
    """What a run needs recorded to be repeated: the device and the versions that produced it."""
    return {
        "device": device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "geoopt": _version("geoopt"),
        "hyperbolic_world_model": _version("hyperbolic-world-model"),
        "git_commit": _git_commit(),
    }


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` (UTF-8) to ``path`` through a temporary file in the same directory.

    A run killed mid-write then leaves either the previous file or none, never a truncated
    ``metrics.json`` that would stop the next report.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_outputs(
    out_dir: Path,
    cfg: DictConfig,
    bundle: ModelBundle,
    history,
    results,
    n_train: int | None = None,
    device: str | None = None,
    latent_cache: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Resolved, so the file records the values the run used (the seed behind ``${seed}``, the
    # data root behind ``${oc.env:DATA_ROOT,data}``) rather than the interpolations.
    OmegaConf.save(cfg, out_dir / "config.yaml", resolve=True)
    payload = {
        "experiment": cfg.experiment_name,
        "geometry": bundle.manifold.name,
        "curvature": bundle.manifold.curvature,
        "latent_dim": bundle.predictor.latent_dim,
        "seed": int(cfg.seed),
        "model": bundle.name,
        "n_train": n_train,
        "provenance": provenance(device),
        # Per split: the cache key, the file and whether it was written, a hit or replaced;
        # null when the run encoded its own latents (training.latent_cache off).
        "latent_cache": latent_cache,
        "train_history": history,
        "tasks": {r.task: r.to_json_dict() for r in results},
    }
    for r in results:
        if r.curves is not None:
            r.curves.to_csv(out_dir / f"{r.task}_curves.csv", index=False)
    if cfg.training.save_head:
        bundle.encoder.assert_frozen()
        # One file per run: the sweep's 90 runs share experiment_name, so the output_dir leaf
        # (geometry=...,K=...,dim=...,seed=...) keeps them from overwriting each other.
        ckpt_dir = ckpt_root() / "predictors" / cfg.experiment_name / Path(cfg.output_dir).name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "head.pt"
        torch.save(bundle.predictor.state_dict(), ckpt_path)
        payload["head_checkpoint"] = str(ckpt_path)
    # Last, and in one step: a metrics.json on disk means the run finished and saved its head.
    write_text_atomic(out_dir / "metrics.json", json.dumps(payload, indent=2))


def run(cfg: DictConfig) -> dict[str, Any]:
    """Programmatic entry point (used by ``tests/test_smoke_experiment.py``)."""
    # Before any config value is read: a blank DATA_ROOT (the .env template exported as is) must
    # fall back to the ``oc.env`` default rather than resolve the data root to "/droid".
    drop_blank_env()
    device = device_override() or cfg.get("device", "cpu")
    set_seed(int(cfg.seed))
    store = build_latent_store(cfg.training)  # a contradictory cache config fails here, early
    tasks = build_tasks(cfg)
    train_ds = build_dataset(cfg.data, split="train")
    eval_ds = build_dataset(cfg.data, split="val")
    for task in tasks:  # fail before training if the evaluation data cannot support a task
        task.check_dataset(eval_ds)
    # Also before the encoder is loaded: an invalid hold-out or an empty split needs no model.
    train_subset = training_subset(train_ds, cfg.data.get("holdout_combinations"))
    if len(train_subset) == 0:
        raise ValueError(
            f"the training split of data={cfg.data.name} is empty; there is nothing to train on"
        )
    bundle = build_model(cfg, action_dim=int(train_ds.action_dim), device=device)
    encoded_train, encoded_eval, cache_info = None, None, None
    if store is not None:
        batch_size, seed = int(cfg.training.batch_size), int(cfg.seed)
        # The whole split is cached, whatever is held out of it, so one file serves every run.
        cached = store.fetch(
            bundle, train_ds, cfg.models, cfg.data, "train", batch_size, device, seed
        )
        rows = list(train_subset.indices) if isinstance(train_subset, Subset) else slice(None)
        encoded_train = TensorDataset(
            cached.latents[rows].to(device), cached.actions[rows].to(device)
        )
        cache_info = {"train": cached.info}
        if tasks and len(eval_ds) > 0:
            cached = store.fetch(
                bundle, eval_ds, cfg.models, cfg.data, "val", batch_size, device, seed
            )
            encoded_eval, cache_info["val"] = cached.latents, cached.info
    history = train(bundle, train_subset, cfg, device, encoded=encoded_train)
    results = evaluate(bundle, eval_ds, cfg, device, tasks=tasks, encoded=encoded_eval)
    out_dir = Path(cfg.output_dir)
    write_outputs(
        out_dir,
        cfg,
        bundle,
        history,
        results,
        n_train=len(train_subset),
        device=device,
        latent_cache=cache_info,
    )
    return {
        "history": history,
        "results": results,
        "output_dir": str(out_dir),
        "n_train": len(train_subset),
        "latent_cache": cache_info,
    }


@hydra.main(config_path=CONFIG_DIR, config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
