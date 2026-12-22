"""Encoder outputs kept on disk and shared by every run that uses the same encoder and data.

A sweep trains one head per ``(curvature, latent dimension, seed)``: 90 runs per hyperbolic
geometry and 15 for the flat baseline. The encoder is frozen, so all of them push the same frames
through the same 1B-parameter ViT-g and get the same latents. With ``training.latent_cache`` the
first run writes each split's latents to ``training.latent_cache_dir`` and every later run reads
them back instead of encoding.

A cache that outlives the thing it was computed from would silently feed old latents into new
results, so three independent guards stand between a file on disk and a run:

1. **The file name is a fingerprint of what produced it.** :func:`encoder_fingerprint` covers the
   encoder class, its config section and a checksum of every parameter and buffer actually loaded;
   :func:`dataset_fingerprint` covers the resolved data config, the split and the content of the
   data (the dataset's own ``fingerprint()``, or a hash of every item's frames and actions).
   Different weights, a different ``normalize_reps``, regenerated rollouts or another window
   stride give another file name, and the old file is simply never opened.
2. **Every reuse is spot-checked.** ``training.latent_cache_verify`` items, drawn differently by
   each run, are encoded again with the encoder and data in hand and compared with the stored
   rows. This is the guard that does not depend on anyone having thought of the cause: a change to
   the encoder's code, a nondeterministic transform or a fingerprint that missed something all
   show up as a mismatch, and the split is then encoded again and the file replaced.
3. **Every run says what it did.** ``metrics.json`` records, per split, the cache key, the file
   and whether the latents were ``written``, a ``hit`` or ``replaced``.

A seed gives the same result whether its run wrote the cache, reused it or ran without one:
nothing here draws from the global random generator (building a ``DataLoader`` iterator does, so
the loaders below carry their own), and :meth:`LatentStore.fetch` restores the generator's state
on the way out. The head's data order therefore never depends on the state of the cache.

The cache holds a whole split in memory, like ``training.cache_latents``; it is refused without it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

from hyperbolic_world_model.data.synthetic import collate
from hyperbolic_world_model.models.registry import ModelBundle

log = logging.getLogger(__name__)

#: Bumped whenever the file layout or the meaning of a fingerprint changes; part of every key.
CACHE_VERSION = 1
#: Tolerances of the spot check. Re-encoding on another device or in another batch moves float32
#: latents in the last few digits; a different encoder or different frames moves them by O(1).
VERIFY_RTOL = 1e-3
VERIFY_ATOL = 1e-3
#: Items re-encoded and compared on every reuse unless the config says otherwise.
DEFAULT_VERIFY_ITEMS = 8

STATUS_WRITTEN = "written"
STATUS_HIT = "hit"
STATUS_REPLACED = "replaced"


def _plain(cfg: Any) -> Any:
    """A config (Hydra container or mapping) as plain, fully resolved Python data."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(cfg):
        return OmegaConf.to_container(cfg, resolve=True)
    if isinstance(cfg, Mapping):
        return {str(k): _plain(v) for k, v in cfg.items()}
    if isinstance(cfg, list | tuple):
        return [_plain(v) for v in cfg]
    return cfg


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()


def encoder_fingerprint(encoder: nn.Module, model_cfg: Mapping[str, Any]) -> str:
    """Hex digest identifying the encoder that produced a set of latents.

    Covers the encoder's class, the ``name``, ``embed_dim`` and ``encoder`` section of the model
    config (options such as ``normalize_reps`` or ``pooling`` change the output without changing a
    weight) and, for every parameter and buffer, its name, shape, dtype, sum, absolute sum and a
    position-weighted sum (so the same values in another order are a different encoder).
    The head's section is left out on purpose: it changes in every run of a sweep and never
    reaches the encoder.
    """
    cfg = _plain(model_cfg)
    h = hashlib.sha256()
    h.update(f"{type(encoder).__module__}.{type(encoder).__qualname__}".encode())
    h.update(
        _canonical({k: cfg.get(k) for k in ("name", "embed_dim", "encoder")})
        if isinstance(cfg, Mapping)
        else _canonical(cfg)
    )
    tensors = chain(encoder.named_parameters(), encoder.named_buffers())
    for name, tensor in sorted(tensors, key=lambda item: item[0]):
        t = tensor.detach().to(torch.float64).flatten()
        ramp = torch.linspace(1.0, 2.0, t.numel(), dtype=torch.float64, device=t.device)
        stats = (float(t.sum()), float(t.abs().sum()), float((t * ramp).sum()))
        h.update(f"{name}|{tuple(tensor.shape)}|{tensor.dtype}|".encode())
        h.update("|".join(f"{s:.10e}" for s in stats).encode())
    return h.hexdigest()


def content_fingerprint(dataset: Dataset) -> str:
    """Hex digest of every item's frames and actions: exact, and as slow as reading the data."""
    h = hashlib.blake2b(digest_size=32)
    for i in range(len(dataset)):
        item = dataset[i]
        for key in ("frames", "actions"):
            t = item[key].detach().cpu().contiguous()
            h.update(f"{key}|{tuple(t.shape)}|{t.dtype}".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def dataset_fingerprint(dataset: Dataset, data_cfg: Mapping[str, Any], split: str) -> str:
    """Hex digest identifying the items of ``dataset``: config, split, size and content.

    A dataset may offer ``fingerprint()`` (the Cosmos 3 loader hashes its rollout files and its
    window and normalisation settings); otherwise every item is read and hashed, which is always
    right and costs one pass over the data per run.
    """
    h = hashlib.sha256()
    h.update(_canonical(_plain(data_cfg)))
    h.update(f"|{split}|{len(dataset)}|{type(dataset).__qualname__}|".encode())
    own = getattr(dataset, "fingerprint", None)
    h.update((own() if callable(own) else content_fingerprint(dataset)).encode())
    return h.hexdigest()


def cache_key(encoder_fp: str, dataset_fp: str) -> str:
    """The file stem of a cached split: both fingerprints and the cache format version."""
    digest = hashlib.sha256(f"v{CACHE_VERSION}|{encoder_fp}|{dataset_fp}".encode()).hexdigest()
    return digest[:32]


@torch.no_grad()
def encode_items(
    bundle: ModelBundle,
    dataset: Dataset,
    batch_size: int,
    device: str,
    indices: Sequence[int] | None = None,
) -> tuple[Tensor, Tensor]:
    """``(latents (N, T, D), actions (N, T - 1, a))`` on the CPU for ``dataset`` or a subset of it."""
    bundle.encoder.assert_frozen()
    ds = dataset if indices is None else Subset(dataset, list(indices))
    # Its own generator: a DataLoader iterator otherwise takes its base seed from the global one,
    # and the head's data order would then depend on how many encoding passes came before it.
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator(),
    )
    zs, acts = [], []
    for batch in loader:
        zs.append(bundle.encoder.encode(batch["frames"].to(device)).cpu())
        acts.append(batch["actions"].cpu())
    if not zs:
        raise ValueError("cannot encode an empty dataset")
    return torch.cat(zs), torch.cat(acts)


@dataclass
class CachedSplit:
    """One split's encoder outputs and how they were obtained.

    Attributes:
        latents: ``(N, T, D)`` pooled encoder outputs, on the CPU, one row per dataset item.
        actions: ``(N, T - 1, a)`` the items' actions, on the CPU.
        info: what ``metrics.json`` records: ``status`` (``written``, ``hit`` or ``replaced``),
            ``key``, ``file``, ``n_items`` and ``verified_items``.
    """

    latents: Tensor
    actions: Tensor
    info: dict[str, Any]


class LatentStore:
    """Directory of cached splits, one ``<key>.pt`` per ``(encoder, data, split)``.

    Args:
        root: directory holding the files (created on the first write).
        verify_items: items re-encoded and compared every time a file is reused. ``0`` trusts the
            fingerprints alone and is only for tests and debugging.
    """

    def __init__(self, root: str | os.PathLike[str], verify_items: int = DEFAULT_VERIFY_ITEMS):
        if int(verify_items) < 0:
            raise ValueError("verify_items must be >= 0")
        self.root = Path(root)
        self.verify_items = int(verify_items)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.pt"

    def _load(self, path: Path, key: str, n_items: int) -> dict[str, Any] | None:
        """The stored payload, or ``None`` if there is none or it cannot be this split's."""
        if not path.exists():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            latents, actions = payload["latents"], payload["actions"]
            ok = (
                payload["version"] == CACHE_VERSION
                and payload["key"] == key
                and latents.shape[0] == n_items == actions.shape[0]
            )
        except Exception as e:  # a truncated or foreign file is a miss, never a crash
            log.warning("latent cache %s is unreadable (%s); encoding again", path, e)
            return None
        if not ok:
            log.warning("latent cache %s does not match this split; encoding again", path)
            return None
        return payload

    def _save(self, path: Path, payload: dict[str, Any]) -> None:
        """Write through a temporary file, so a killed run never leaves a truncated cache."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def verify(
        self,
        bundle: ModelBundle,
        dataset: Dataset,
        payload: Mapping[str, Any],
        batch_size: int,
        device: str,
        seed: int,
    ) -> tuple[int, str | None]:
        """Re-encode a sample of items and compare; ``(items checked, reason or None)``.

        The sample depends on ``seed`` and on the key, so the runs of a sweep check different
        items. It is drawn from a local generator: the global one, which decides the head's data
        order, is left exactly as it would be without a cache.
        """
        n = len(dataset)
        k = min(self.verify_items, n)
        if k == 0:
            return 0, None
        gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(payload["key"][:8], 16))
        idx = torch.randperm(n, generator=gen)[:k].tolist()
        latents, actions = encode_items(bundle, dataset, batch_size, device, idx)
        stored_z, stored_a = payload["latents"][idx], payload["actions"][idx]
        if latents.shape != stored_z.shape or actions.shape != stored_a.shape:
            return k, f"shapes differ ({tuple(latents.shape)} vs {tuple(stored_z.shape)})"
        if not torch.allclose(actions, stored_a.to(actions.dtype), rtol=1e-5, atol=1e-6):
            return k, "the actions of the sampled items differ"
        stored_z = stored_z.to(latents.dtype)
        if not torch.allclose(latents, stored_z, rtol=VERIFY_RTOL, atol=VERIFY_ATOL):
            gap = float((latents - stored_z).abs().max())
            return k, f"the latents of the sampled items differ (max gap {gap:.3g})"
        return k, None

    def fetch(
        self,
        bundle: ModelBundle,
        dataset: Dataset,
        model_cfg: Mapping[str, Any],
        data_cfg: Mapping[str, Any],
        split: str,
        batch_size: int,
        device: str = "cpu",
        seed: int = 0,
    ) -> CachedSplit:
        """The encoder outputs of every item of ``dataset``: from disk if a verified file exists,
        otherwise encoded now and written for the next run.

        The global random generator is left exactly as it was found, whichever path is taken.
        """
        rng_state = torch.random.get_rng_state()
        try:
            return self._fetch(
                bundle, dataset, model_cfg, data_cfg, split, batch_size, device, seed
            )
        finally:
            torch.random.set_rng_state(rng_state)

    def _fetch(
        self,
        bundle: ModelBundle,
        dataset: Dataset,
        model_cfg: Mapping[str, Any],
        data_cfg: Mapping[str, Any],
        split: str,
        batch_size: int,
        device: str,
        seed: int,
    ) -> CachedSplit:
        bundle.encoder.assert_frozen()  # only a frozen encoder's outputs can outlive a run
        n = len(dataset)
        if n == 0:
            raise ValueError(f"the {split} split is empty; there is nothing to encode or cache")
        key = cache_key(
            encoder_fingerprint(bundle.encoder, model_cfg),
            dataset_fingerprint(dataset, data_cfg, split),
        )
        path = self.path(key)
        info: dict[str, Any] = {"key": key, "file": str(path), "n_items": n, "verified_items": 0}
        payload = self._load(path, key, n)
        status = STATUS_WRITTEN
        if payload is not None:
            checked, reason = self.verify(bundle, dataset, payload, batch_size, device, seed)
            if reason is None:
                log.info(
                    "latent cache hit for %s split (%s, %d items checked)", split, path, checked
                )
                info.update(status=STATUS_HIT, verified_items=checked)
                return CachedSplit(payload["latents"], payload["actions"], info)
            log.warning(
                "latent cache %s failed its spot check for the %s split: %s. Its fingerprint "
                "matched, so something the fingerprint does not see changed; encoding again and "
                "replacing the file.",
                path,
                split,
                reason,
            )
            status = STATUS_REPLACED
        latents, actions = encode_items(bundle, dataset, batch_size, device)
        self._save(
            path,
            {
                "version": CACHE_VERSION,
                "key": key,
                "split": str(split),
                "encoder": type(bundle.encoder).__qualname__,
                "model": str(bundle.name),
                "latents": latents,
                "actions": actions,
            },
        )
        log.info("latent cache %s for %s split: %s (%d items)", status, split, path, n)
        info.update(status=status)
        return CachedSplit(latents, actions, info)


def build_latent_store(training_cfg: Mapping[str, Any]) -> LatentStore | None:
    """The store described by the ``training`` config block, or ``None`` when it is switched off.

    Raises:
        ValueError: if ``latent_cache`` is on while ``cache_latents`` is off (the disk cache holds
            a split in memory, which is exactly what turning ``cache_latents`` off avoids) or no
            directory is configured.
    """
    if not bool(training_cfg.get("latent_cache", False)):
        return None
    if not bool(training_cfg.get("cache_latents", True)):
        raise ValueError(
            "training.latent_cache needs training.cache_latents: the disk cache loads a whole "
            "split into memory. Turn latent_cache off, or cache_latents back on."
        )
    root = training_cfg.get("latent_cache_dir")
    if not root:
        raise ValueError("training.latent_cache is on but training.latent_cache_dir is empty")
    return LatentStore(root, int(training_cfg.get("latent_cache_verify", DEFAULT_VERIFY_ITEMS)))


__all__ = [
    "CACHE_VERSION",
    "DEFAULT_VERIFY_ITEMS",
    "STATUS_HIT",
    "STATUS_REPLACED",
    "STATUS_WRITTEN",
    "VERIFY_ATOL",
    "VERIFY_RTOL",
    "CachedSplit",
    "LatentStore",
    "build_latent_store",
    "cache_key",
    "content_fingerprint",
    "dataset_fingerprint",
    "encode_items",
    "encoder_fingerprint",
]
