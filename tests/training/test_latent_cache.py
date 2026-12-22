"""The on-disk latent cache: reuse across runs, and every way it refuses to serve stale latents."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from hyperbolic_world_model.training.latent_cache import (
    CACHE_VERSION,
    STATUS_HIT,
    STATUS_REPLACED,
    STATUS_WRITTEN,
    LatentStore,
    build_latent_store,
    cache_key,
    content_fingerprint,
    dataset_fingerprint,
    encode_items,
    encoder_fingerprint,
)
from tests.tasks.helpers import synthetic_dataset, tiny_bundle

MODEL_CFG = {
    "name": "synthetic",
    "embed_dim": 16,
    "encoder": {"frozen": True, "frame_shape": [1, 8, 8], "seed": 0},
    "head": {"type": "hyperbolic", "latent_dim": 8, "seed": 0},
}
DATA_CFG = {"name": "synthetic", "n_episodes": 12, "horizon": 3}


def _count_encoder_calls(bundle) -> dict[str, int]:
    calls = {"n": 0}
    orig = bundle.encoder.forward

    def counting(frames):
        calls["n"] += 1
        return orig(frames)

    bundle.encoder.forward = counting  # type: ignore[method-assign]
    return calls


def _fetch(store: LatentStore, bundle, ds, model_cfg=MODEL_CFG, data_cfg=DATA_CFG, seed=0):
    return store.fetch(bundle, ds, model_cfg, data_cfg, "val", batch_size=4, seed=seed)


# ---------------------------------------------------------------------------- fingerprints
def test_encoder_fingerprint_follows_the_weights_and_the_encoder_config() -> None:
    a, b = tiny_bundle().encoder, tiny_bundle().encoder
    base = encoder_fingerprint(a, MODEL_CFG)
    assert base == encoder_fingerprint(b, MODEL_CFG)  # two loads of the same encoder agree
    # The head's section changes in every run of a sweep and must not split the cache.
    other_head = {**MODEL_CFG, "head": {"type": "euclidean", "latent_dim": 128, "seed": 2}}
    assert encoder_fingerprint(a, other_head) == base
    # An option that changes the output without touching a weight is a different encoder.
    option = {**MODEL_CFG, "encoder": {**MODEL_CFG["encoder"], "normalize_reps": False}}
    assert encoder_fingerprint(a, option) != base
    assert encoder_fingerprint(a, {**MODEL_CFG, "name": "other"}) != base
    with torch.no_grad():
        b.weight[0, 0] += 1e-3  # one weight, slightly
    assert encoder_fingerprint(b, MODEL_CFG) != base


def test_encoder_fingerprint_sees_reordered_weights_and_buffers() -> None:
    enc = tiny_bundle().encoder
    base = encoder_fingerprint(enc, MODEL_CFG)
    with torch.no_grad():
        enc.weight.copy_(enc.weight.flip(0))  # same values, same sum, another order
    assert encoder_fingerprint(enc, MODEL_CFG) != base
    enc = tiny_bundle().encoder
    enc.register_buffer("mean", torch.zeros(3))
    with_buffer = encoder_fingerprint(enc, MODEL_CFG)
    assert with_buffer != base
    enc.mean += 0.5
    assert encoder_fingerprint(enc, MODEL_CFG) != with_buffer


def test_dataset_fingerprint_follows_config_split_and_content() -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    base = dataset_fingerprint(ds, DATA_CFG, "val")
    assert base == dataset_fingerprint(synthetic_dataset(n_episodes=12, horizon=3), DATA_CFG, "val")
    assert dataset_fingerprint(ds, DATA_CFG, "train") != base
    assert dataset_fingerprint(ds, {**DATA_CFG, "stride": 2}, "val") != base
    # Same config, same size, one pixel of one frame changed: different data.
    assert content_fingerprint(ds) == content_fingerprint(synthetic_dataset(12, 3))
    ds.frames[5, 1, 0, 2, 2] += 0.25
    assert dataset_fingerprint(ds, DATA_CFG, "val") != base
    changed_action = synthetic_dataset(n_episodes=12, horizon=3)
    changed_action.actions[0, 0, 0] += 0.25
    assert dataset_fingerprint(changed_action, DATA_CFG, "val") != base
    assert dataset_fingerprint(synthetic_dataset(n_episodes=8, horizon=3), DATA_CFG, "val") != base


def test_dataset_fingerprint_prefers_the_datasets_own() -> None:
    class Fingerprinted(torch.utils.data.Dataset):
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __len__(self) -> int:
            return 3

        def __getitem__(self, idx: int):
            raise AssertionError("items must not be read when the dataset has a fingerprint")

        def fingerprint(self) -> str:
            return self.tag

    a = dataset_fingerprint(Fingerprinted("x"), DATA_CFG, "val")
    assert a == dataset_fingerprint(Fingerprinted("x"), DATA_CFG, "val")
    assert a != dataset_fingerprint(Fingerprinted("y"), DATA_CFG, "val")


def test_cache_key_depends_on_both_fingerprints_and_the_format_version() -> None:
    assert cache_key("e", "d") == cache_key("e", "d") and len(cache_key("e", "d")) == 32
    assert len({cache_key("e", "d"), cache_key("e2", "d"), cache_key("e", "d2")}) == 3
    assert CACHE_VERSION >= 1


# ---------------------------------------------------------------------------- the store
def test_first_fetch_writes_and_the_second_reuses(tmp_path: Path) -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    bundle = tiny_bundle()
    calls = _count_encoder_calls(bundle)
    store = LatentStore(tmp_path / "cache", verify_items=4)
    first = _fetch(store, bundle, ds)
    assert first.info["status"] == STATUS_WRITTEN and first.info["verified_items"] == 0
    assert first.info["n_items"] == 12 and Path(first.info["file"]).exists()
    assert calls["n"] == 3  # 12 items in batches of 4
    assert first.latents.shape == (12, 4, 16) and first.actions.shape == (12, 3, 4)
    expected, actions = encode_items(tiny_bundle(), ds, 4, "cpu")
    assert torch.equal(first.latents, expected) and torch.equal(first.actions, actions)
    assert not list((tmp_path / "cache").glob("*.tmp"))  # written through a temporary file

    # A second run: another head (other geometry, dimension and seed), the same encoder.
    other = tiny_bundle("lorentz", -0.5, latent_dim=5, seed=3)
    calls = _count_encoder_calls(other)
    second = _fetch(store, other, ds, seed=3)
    assert second.info["status"] == STATUS_HIT and second.info["verified_items"] == 4
    assert second.info["key"] == first.info["key"]
    assert calls["n"] == 1  # only the spot check's four items, not the split
    assert torch.equal(second.latents, first.latents)
    assert torch.equal(second.actions, first.actions)
    assert len(list((tmp_path / "cache").glob("*.pt"))) == 1


def test_another_encoder_or_other_data_never_opens_the_old_file(tmp_path: Path) -> None:
    store = LatentStore(tmp_path, verify_items=0)  # the fingerprints alone must separate these
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    first = _fetch(store, tiny_bundle(), ds)

    retrained = tiny_bundle()
    with torch.no_grad():
        retrained.encoder.weight.mul_(1.01)  # different weights behind the same config
    second = _fetch(store, retrained, ds)
    assert second.info["status"] == STATUS_WRITTEN and second.info["key"] != first.info["key"]
    assert not torch.allclose(second.latents, first.latents)

    regenerated = synthetic_dataset(n_episodes=12, horizon=3)
    regenerated.frames.mul_(0.5)  # same names, same config, different frames
    third = _fetch(store, tiny_bundle(), regenerated)
    assert third.info["status"] == STATUS_WRITTEN
    assert third.info["key"] not in {first.info["key"], second.info["key"]}

    option = {**MODEL_CFG, "encoder": {**MODEL_CFG["encoder"], "pooling": "mean"}}
    assert _fetch(store, tiny_bundle(), ds, model_cfg=option).info["status"] == STATUS_WRITTEN
    assert len(list(tmp_path.glob("*.pt"))) == 4
    # And the original is still served to the original encoder and data.
    again = _fetch(store, tiny_bundle(), ds)
    assert again.info["status"] == STATUS_HIT and torch.equal(again.latents, first.latents)


def test_a_file_whose_latents_no_longer_match_is_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The guard that needs no fingerprint: something changed that the key does not see (here
    the stored latents themselves), and the spot check finds it whichever items it draws."""
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    store = LatentStore(tmp_path, verify_items=2)
    good = _fetch(store, tiny_bundle(), ds)
    path = Path(good.info["file"])
    payload = torch.load(path, weights_only=True)
    payload["latents"] = payload["latents"] * 1.05  # every row stale, as after an encoder change
    torch.save(payload, path)

    bundle = tiny_bundle()
    calls = _count_encoder_calls(bundle)
    with caplog.at_level(logging.WARNING):
        fixed = _fetch(store, bundle, ds)
    assert fixed.info["status"] == STATUS_REPLACED and fixed.info["key"] == good.info["key"]
    assert "failed its spot check" in caplog.text and "latents" in caplog.text
    assert calls["n"] == 1 + 3  # the check, then the whole split again
    assert torch.equal(fixed.latents, good.latents)  # the run used fresh latents, not the file's
    assert _fetch(store, tiny_bundle(), ds).info["status"] == STATUS_HIT  # and the file is fixed


def test_stale_actions_are_caught_too(tmp_path: Path) -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    store = LatentStore(tmp_path, verify_items=12)
    good = _fetch(store, tiny_bundle(), ds)
    path = Path(good.info["file"])
    payload = torch.load(path, weights_only=True)
    payload["actions"] = payload["actions"] + 0.5
    torch.save(payload, path)
    fixed = _fetch(store, tiny_bundle(), ds)
    assert fixed.info["status"] == STATUS_REPLACED and torch.equal(fixed.actions, good.actions)


def test_a_single_stale_row_is_found_when_every_item_is_checked(tmp_path: Path) -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    good = _fetch(LatentStore(tmp_path, verify_items=0), tiny_bundle(), ds)
    path = Path(good.info["file"])
    payload = torch.load(path, weights_only=True)
    payload["latents"][7] += 1.0
    torch.save(payload, path)
    # verify_items=0 trusts the fingerprint (documented as debugging only) ...
    trusted = _fetch(LatentStore(tmp_path, verify_items=0), tiny_bundle(), ds)
    assert trusted.info["status"] == STATUS_HIT and trusted.info["verified_items"] == 0
    # ... a full check does not.
    checked = _fetch(LatentStore(tmp_path, verify_items=12), tiny_bundle(), ds)
    assert checked.info["status"] == STATUS_REPLACED
    assert torch.equal(checked.latents, good.latents)


def test_runs_with_different_seeds_check_different_items(tmp_path: Path) -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    store = LatentStore(tmp_path, verify_items=3)
    payload = torch.load(Path(_fetch(store, tiny_bundle(), ds).info["file"]), weights_only=True)
    drawn = set()
    for seed in range(6):
        gen = torch.Generator().manual_seed(seed * 1_000_003 + int(payload["key"][:8], 16))
        drawn.add(tuple(torch.randperm(12, generator=gen)[:3].tolist()))
    assert len(drawn) > 1


@pytest.mark.parametrize("path", ["written", "hit", "replaced"])
def test_the_global_generator_is_left_as_it_was(tmp_path: Path, path: str) -> None:
    """A DataLoader iterator draws its base seed from the global generator. If the cache did,
    the head's data order, and so a seed's result, would depend on whether the cache was hit."""
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    store = LatentStore(tmp_path, verify_items=3)
    bundle = tiny_bundle()
    if path != "written":
        file = Path(_fetch(store, bundle, ds).info["file"])
        if path == "replaced":
            payload = torch.load(file, weights_only=True)
            payload["latents"] = payload["latents"] + 1.0
            torch.save(payload, file)
    torch.manual_seed(123)
    state = torch.random.get_rng_state()
    assert _fetch(store, bundle, ds, seed=4).info["status"] == path
    assert torch.equal(torch.random.get_rng_state(), state)
    encode_items(bundle, ds, 4, "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize("damage", ["truncated", "not a cache", "other key", "wrong size"])
def test_an_unusable_file_is_a_miss_not_a_crash(tmp_path: Path, damage: str) -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    store = LatentStore(tmp_path, verify_items=2)
    good = _fetch(store, tiny_bundle(), ds)
    path = Path(good.info["file"])
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:100])
    elif damage == "not a cache":
        torch.save({"something": "else"}, path)
    else:
        payload = torch.load(path, weights_only=True)
        if damage == "other key":
            payload["key"] = "0" * 32
        else:
            payload["latents"], payload["actions"] = payload["latents"][:5], payload["actions"][:5]
        torch.save(payload, path)
    again = _fetch(store, tiny_bundle(), ds)
    assert again.info["status"] == STATUS_WRITTEN and torch.equal(again.latents, good.latents)
    assert _fetch(store, tiny_bundle(), ds).info["status"] == STATUS_HIT


def test_an_empty_split_is_refused(tmp_path: Path) -> None:
    empty = torch.utils.data.Subset(synthetic_dataset(n_episodes=4, horizon=2), [])
    with pytest.raises(ValueError, match="empty"):
        _fetch(LatentStore(tmp_path), tiny_bundle(), empty)
    with pytest.raises(ValueError, match="empty dataset"):
        encode_items(tiny_bundle(), empty, 4, "cpu")
    with pytest.raises(ValueError, match="verify_items"):
        LatentStore(tmp_path, verify_items=-1)


def test_encode_items_honours_a_subset_in_order() -> None:
    ds = synthetic_dataset(n_episodes=12, horizon=3)
    full, actions = encode_items(tiny_bundle(), ds, 5, "cpu")
    sub, sub_actions = encode_items(tiny_bundle(), ds, 2, "cpu", indices=[9, 0, 4])
    assert torch.allclose(sub, full[[9, 0, 4]]) and torch.equal(sub_actions, actions[[9, 0, 4]])


def test_a_thawed_encoder_is_never_cached(tmp_path: Path) -> None:
    bundle = tiny_bundle()
    bundle.encoder.register_parameter("leak", torch.nn.Parameter(torch.zeros(1)))
    with pytest.raises(RuntimeError, match="frozen"):
        _fetch(LatentStore(tmp_path), bundle, synthetic_dataset(n_episodes=4, horizon=2))
    assert not list(tmp_path.glob("*.pt"))


# ---------------------------------------------------------------------------- configuration
def test_build_latent_store_from_the_training_block(tmp_path: Path) -> None:
    assert build_latent_store({}) is None
    assert build_latent_store({"latent_cache": False, "latent_cache_dir": str(tmp_path)}) is None
    store = build_latent_store({"latent_cache": True, "latent_cache_dir": str(tmp_path)})
    assert store.root == tmp_path and store.verify_items == 8
    store = build_latent_store(
        {"latent_cache": True, "latent_cache_dir": str(tmp_path), "latent_cache_verify": 0}
    )
    assert store.verify_items == 0
    with pytest.raises(ValueError, match="cache_latents"):
        build_latent_store(
            {"latent_cache": True, "cache_latents": False, "latent_cache_dir": str(tmp_path)}
        )
    with pytest.raises(ValueError, match="latent_cache_dir"):
        build_latent_store({"latent_cache": True, "latent_cache_dir": None})
