"""Runs configs/experiments/smoke.yaml end to end on CPU and checks the harness invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from hyperbolic_world_model.geometry import Euclidean
from hyperbolic_world_model.models.predictors import EuclideanHead, HyperbolicHead
from hyperbolic_world_model.training.train_predictor import CONFIG_DIR, run

pytestmark = pytest.mark.smoke


def _compose(tmp_path: Path, *overrides: str):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["experiments=smoke", f"output_dir={tmp_path}", *overrides],
        )
    return cfg


def test_smoke_config_is_tiny_and_cpu() -> None:
    cfg = _compose(Path("outputs/smoke-test"))
    assert cfg.models.name == "synthetic" and cfg.data.name == "synthetic"
    assert cfg.device == "cpu" and cfg.training.epochs <= 20
    assert cfg.geometry.name == "poincare" and cfg.geometry.curvature < 0


@pytest.mark.parametrize("geometry", ["poincare", "lorentz", "euclidean"])
def test_smoke_runs_end_to_end(tmp_path: Path, geometry: str) -> None:
    overrides = [f"geometry={geometry}"]
    if geometry == "euclidean":
        overrides.append("models.head.type=euclidean")
    cfg = _compose(tmp_path / geometry, *overrides)
    out = run(cfg)
    history = out["history"]
    assert history[-1]["loss"] < history[0]["loss"], "training must reduce the geodesic loss"
    (res,) = out["results"]
    assert res.geometry == geometry
    assert res.metrics["geodesic_error_h1"] < res.metrics["geodesic_error_hmax"]
    payload = json.loads((Path(out["output_dir"]) / "metrics.json").read_text())
    assert payload["geometry"] == geometry and "curvature" in payload
    assert (Path(out["output_dir"]) / "latent_rollout_curves.csv").exists()
    saved = OmegaConf.load(Path(out["output_dir"]) / "config.yaml")
    assert saved.geometry.name == geometry


def test_latent_cache_encodes_the_dataset_once(tmp_path: Path) -> None:
    from hyperbolic_world_model.data import build_dataset
    from hyperbolic_world_model.models.registry import build_model
    from hyperbolic_world_model.training.train_predictor import train

    cfg = _compose(tmp_path)
    ds = build_dataset(cfg.data, split="train")
    n_batches = -(-len(ds) // int(cfg.training.batch_size))
    for cache in (True, False):
        bundle = build_model(cfg, action_dim=ds.action_dim)
        calls = {"n": 0}
        orig = bundle.encoder.forward

        def counting(frames, _orig=orig, _calls=calls):
            _calls["n"] += 1
            return _orig(frames)

        bundle.encoder.forward = counting  # type: ignore[method-assign]
        cfg.training.cache_latents = cache
        history = train(bundle, ds, cfg, "cpu")
        assert history[-1]["loss"] < history[0]["loss"]
        expected = n_batches if cache else n_batches * int(cfg.training.epochs)
        assert calls["n"] == expected, (cache, calls["n"], expected)


def test_evaluation_encodes_the_dataset_once_across_tasks(tmp_path: Path) -> None:
    """Every task used to push the evaluation set through the frozen encoder again. With
    ``cache_latents`` the rollout, hierarchy and compositional tasks share one pass; the
    long-horizon task encodes its own branch windows."""
    from hyperbolic_world_model.data import build_dataset
    from hyperbolic_world_model.models.registry import build_model
    from hyperbolic_world_model.training.train_predictor import build_tasks, evaluate

    cfg = _compose(
        tmp_path, "tasks=all", "data.n_branches=2", "data.holdout_combinations=[[arm_b,grasp]]"
    )
    ds = build_dataset(cfg.data, split="val")
    calls, metrics = {}, {}
    for cache in (True, False):
        bundle = build_model(cfg, action_dim=ds.action_dim)
        counter = {"n": 0}
        orig = bundle.encoder.forward

        def counting(frames, _orig=orig, _counter=counter):
            _counter["n"] += 1
            return _orig(frames)

        bundle.encoder.forward = counting  # type: ignore[method-assign]
        cfg.training.cache_latents = cache
        results = evaluate(bundle, ds, cfg, "cpu", tasks=build_tasks(cfg))
        assert bundle.encoder_cache is None  # dropped once the evaluation is over
        calls[cache] = counter["n"]
        metrics[cache] = {r.task: r.metrics for r in results}
    per_pass = -(-len(ds) // 32)  # rollout, hierarchy and compositional tasks use batch_size 32
    long_horizon = calls[True] - per_pass
    assert long_horizon > 0
    # Uncached: one pass for the rollout task, one for the hierarchy task, and the compositional
    # task's seen and unseen subsets (each rounded up to whole batches).
    assert calls[False] - long_horizon >= 3 * per_pass
    assert calls[True] < calls[False]
    for task, values in metrics[False].items():
        assert set(values) == set(metrics[True][task])
        for name, value in values.items():
            assert metrics[True][task][name] == pytest.approx(
                value, rel=1e-5, abs=1e-6, nan_ok=True
            )


def _count_synthetic_encoder_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    from hyperbolic_world_model.models.encoders.synthetic import SyntheticEncoder

    calls = {"n": 0}
    orig = SyntheticEncoder.forward

    def counting(self, frames):
        calls["n"] += 1
        return orig(self, frames)

    monkeypatch.setattr(SyntheticEncoder, "forward", counting)
    return calls


def _numbers(out_dir: Path) -> tuple[list[float], dict[str, dict[str, float]]]:
    payload = json.loads((out_dir / "metrics.json").read_text())
    losses = [rec["loss"] for rec in payload["train_history"]]
    return losses, {task: res["metrics"] for task, res in payload["tasks"].items()}


def test_disk_latent_cache_is_shared_by_runs_and_changes_no_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every run of a sweep used to encode the same frames with the same frozen encoder. With
    ``training.latent_cache`` the first run writes the latents and the rest read them, and a
    seed gives the same numbers whether its run had no cache, wrote it or reused it."""
    calls = _count_synthetic_encoder_calls(monkeypatch)
    cache = f"training.latent_cache_dir={tmp_path / 'cache'}"

    def one(name: str, *overrides: str) -> tuple[int, dict]:
        calls["n"] = 0
        out = run(_compose(tmp_path / name, "training.epochs=3", *overrides))
        return calls["n"], out

    n_off, off = one("off")
    assert off["latent_cache"] is None
    assert json.loads((tmp_path / "off" / "metrics.json").read_text())["latent_cache"] is None
    n_first, first = one("first", "training.latent_cache=true", cache)
    assert {k: v["status"] for k, v in first["latent_cache"].items()} == {
        "train": "written",
        "val": "written",
    }
    n_again, again = one("again", "training.latent_cache=true", cache)
    assert {k: v["status"] for k, v in again["latent_cache"].items()} == {
        "train": "hit",
        "val": "hit",
    }
    assert again["latent_cache"]["train"]["verified_items"] == 8
    # 64 train and 64 val items, training batches of 16: the writing run encodes each split once
    # (8 batches); the reusing run only re-encodes its two 8-item spot checks.
    assert (n_first, n_again) == (8, 2) and n_again < n_off
    recorded = json.loads((tmp_path / "again" / "metrics.json").read_text())["latent_cache"]
    assert recorded == again["latent_cache"] and Path(recorded["val"]["file"]).exists()

    # The same seed, three cache states, the same loss curve and metrics.
    base_losses, base_metrics = _numbers(tmp_path / "off")
    for name in ("first", "again"):
        losses, metrics = _numbers(tmp_path / name)
        assert losses == pytest.approx(base_losses, rel=1e-6)
        for task, values in base_metrics.items():
            assert metrics[task] == pytest.approx(values, rel=1e-6)

    # Another point of the grid (geometry, curvature, dimension, seed) reuses the same two files.
    _, other = one(
        "other",
        "training.latent_cache=true",
        cache,
        "geometry=lorentz",
        "geometry.curvature=-0.5",
        "models.head.latent_dim=4",
        "seed=2",
    )
    assert {v["status"] for v in other["latent_cache"].values()} == {"hit"}
    assert other["latent_cache"]["train"]["key"] == first["latent_cache"]["train"]["key"]
    assert len(list((tmp_path / "cache").glob("*.pt"))) == 2


def test_disk_latent_cache_with_a_held_out_combination_and_all_tasks(tmp_path: Path) -> None:
    """The whole train split is cached and the held-out rows are dropped afterwards, so the file
    does not depend on what is held out of it and the head still never sees those rows."""
    common = (
        "tasks=all",
        "data.n_branches=2",
        "data.holdout_combinations=[[arm_b,grasp]]",
        "training.epochs=2",
    )
    cached = (
        "training.latent_cache=true",
        f"training.latent_cache_dir={tmp_path / 'cache'}",
    )
    run(_compose(tmp_path / "off", *common))
    first = run(_compose(tmp_path / "first", *common, *cached))
    again = run(_compose(tmp_path / "again", *common, *cached))
    assert first["n_train"] == again["n_train"] == 48
    assert first["latent_cache"]["train"]["n_items"] == 64  # the split, not the seen subset
    assert {v["status"] for v in again["latent_cache"].values()} == {"hit"}
    base_losses, base_metrics = _numbers(tmp_path / "off")
    for name in ("first", "again"):
        losses, metrics = _numbers(tmp_path / name)
        assert losses == pytest.approx(base_losses, rel=1e-5)
        assert set(metrics) == set(base_metrics) and len(metrics) == 4
        for task, values in base_metrics.items():
            assert metrics[task] == pytest.approx(values, rel=1e-4, abs=1e-6, nan_ok=True)


def test_disk_latent_cache_needs_cache_latents(tmp_path: Path) -> None:
    cfg = _compose(
        tmp_path,
        "training.latent_cache=true",
        "training.cache_latents=false",
        f"training.latent_cache_dir={tmp_path / 'cache'}",
    )
    with pytest.raises(ValueError, match="cache_latents"):
        run(cfg)
    assert not (tmp_path / "metrics.json").exists() and not (tmp_path / "cache").exists()


def test_the_sweeps_share_latents_and_the_smoke_run_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("baseline_euclidean", "poincare_sweep", "lorentz_sweep"):
        exp = OmegaConf.load(Path(CONFIG_DIR) / "experiments" / f"{name}.yaml")
        assert exp.training.latent_cache is True, name
    cfg = _compose(tmp_path)
    assert cfg.training.latent_cache is False and cfg.training.latent_cache_verify == 8
    monkeypatch.delenv("DATA_ROOT", raising=False)
    assert cfg.training.latent_cache_dir == "data/latent_cache"
    monkeypatch.setenv("DATA_ROOT", "/mnt/sets")
    assert cfg.training.latent_cache_dir == "/mnt/sets/latent_cache"


def test_blank_environment_variables_fall_back_to_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cp .env.example .env`` leaves ``DATA_ROOT=`` and ``CKPT_ROOT=`` blank and the run scripts
    export them: the data root resolved to ``/droid``, and a blank ``HWM_DEVICE`` to no device."""
    import os

    monkeypatch.chdir(tmp_path)
    for name in ("DATA_ROOT", "CKPT_ROOT", "HWM_DEVICE"):
        monkeypatch.setenv(name, "")
    out_dir = tmp_path / "run"
    cfg = _compose(out_dir, "training.epochs=1", "training.save_head=true")
    run(cfg)
    payload = json.loads((out_dir / "metrics.json").read_text())
    assert payload["provenance"]["device"] == "cpu"  # the config's device, not ""
    head = Path(payload["head_checkpoint"])
    assert head.parts[:3] == ("checkpoints", "predictors", "smoke") and head.exists()
    assert "DATA_ROOT" not in os.environ  # so ``${oc.env:DATA_ROOT,data}`` takes its default
    droid = _compose(out_dir, "data=droid")
    assert droid.data.root == "data/droid"


def test_baseline_runs_the_same_dimensions_seeds_and_training_as_the_sweeps() -> None:
    """The report compares each curvature with the flat head at the same dimension and its
    one-std rule needs two seeds on both sides; a baseline at one dimension and one seed (as it
    was) could never be flagged and had no dimension curve."""
    exp = {
        name: OmegaConf.load(Path(CONFIG_DIR) / "experiments" / f"{name}.yaml")
        for name in ("baseline_euclidean", "poincare_sweep", "lorentz_sweep")
    }
    grids = {name: dict(cfg.hydra.sweeper.params) for name, cfg in exp.items()}
    base = grids["baseline_euclidean"]
    assert set(base) == {"models.head.latent_dim", "seed"}  # the flat head has no curvature
    assert len(str(base["seed"]).split(",")) >= 2
    for name in ("poincare_sweep", "lorentz_sweep"):
        assert set(grids[name]) == {*base, "geometry.curvature"}
        for key in base:
            assert grids[name][key] == base[key], (name, key)
        assert exp[name].training == exp["baseline_euclidean"].training, name
    assert grids["poincare_sweep"] == grids["lorentz_sweep"]
    assert all(cfg.hydra.mode == "MULTIRUN" for cfg in exp.values())


def test_encoder_stays_frozen(tmp_path: Path) -> None:
    """The frozen-encoder invariant: build_encoder refuses frozen=false and assert_frozen catches drift."""
    from hyperbolic_world_model.models.registry import build_encoder

    cfg = OmegaConf.to_container(_compose(tmp_path).models, resolve=True)
    enc = build_encoder(cfg)
    assert all(not p.requires_grad for p in enc.parameters())
    cfg["encoder"]["frozen"] = False
    with pytest.raises(ValueError, match="frozen"):
        build_encoder(cfg)


def test_hyperbolic_head_on_euclidean_manifold_matches_euclidean_head() -> None:
    """With the flat manifold, the generic head must reduce to the baseline exactly."""
    m = Euclidean()
    kw = dict(encoder_dim=16, latent_dim=8, action_dim=4, hidden_dim=32, n_layers=2, seed=3)
    a, b = EuclideanHead(manifold=m, **kw), HyperbolicHead(manifold=m, max_step=1e9, **kw)
    b.load_state_dict(a.state_dict())
    z, act = torch.randn(5, 4, 16), torch.randn(5, 3, 4)
    pa, ta = a(z, act)
    pb, tb = b(z, act)
    assert torch.allclose(pa, pb, atol=1e-6) and torch.allclose(ta, tb)
    assert torch.allclose(a.loss(pa, ta), b.loss(pb, tb))


def test_smoke_runs_all_four_tasks_on_branched_synthetic_data(tmp_path: Path) -> None:
    """``tasks=all`` needs branching rollouts and a held-out combination; both exist on CPU."""
    cfg = _compose(
        tmp_path,
        "tasks=all",
        "data.n_branches=2",
        "data.holdout_combinations=[[arm_b,grasp]]",
        "training.epochs=3",
    )
    out = run(cfg)
    assert out["n_train"] == 48
    names = [r.task for r in out["results"]]
    assert names == [
        "latent_rollout",
        "hierarchy_reconstruction",
        "long_horizon_consistency",
        "compositional_generalization",
    ]
    payload = json.loads((tmp_path / "metrics.json").read_text())
    assert payload["seed"] == 0 and set(payload["tasks"]) == set(names)
    assert (
        payload["tasks"]["long_horizon_consistency"]["metrics"]["n_pairs"] == 32
    )  # 64 / 2 prompts
    for name in names:
        assert (tmp_path / f"{name}_curves.csv").exists()


def test_each_run_saves_its_own_head_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sweep runs share experiment_name; the output_dir leaf keeps their checkpoints apart."""
    monkeypatch.setenv("CKPT_ROOT", str(tmp_path / "ckpt"))
    paths = []
    for seed in (0, 1):
        out_dir = tmp_path / f"run_seed{seed}"  # stands in for geometry=...,K=...,dim=...,seed=...
        cfg = _compose(out_dir, f"seed={seed}", "training.epochs=1", "training.save_head=true")
        run(cfg)
        payload = json.loads((out_dir / "metrics.json").read_text())
        paths.append(Path(payload["head_checkpoint"]))
    assert paths[0] != paths[1] and all(p.exists() for p in paths)
    assert {p.parent.name for p in paths} == {"run_seed0", "run_seed1"}
    assert paths[0].parent.parent.name == "smoke"  # checkpoints/predictors/<experiment>/<run>/
    assert set(torch.load(paths[0])) == set(torch.load(paths[1]))


def test_config_dir_resolves_from_a_checkout_or_the_wheel(tmp_path: Path) -> None:
    from hyperbolic_world_model.training.train_predictor import CONFIG_DIR, resolve_config_dir

    assert (Path(CONFIG_DIR) / "config.yaml").exists()
    # Installed layout: <site-packages>/hyperbolic_world_model/{training/train_predictor.py, configs/}
    pkg = tmp_path / "site" / "hyperbolic_world_model"
    (pkg / "training").mkdir(parents=True)
    (pkg / "configs").mkdir()
    (pkg / "configs" / "config.yaml").write_text("defaults: []\n")
    module = pkg / "training" / "train_predictor.py"
    module.write_text("")
    assert resolve_config_dir(module) == str(pkg / "configs")
    (pkg / "configs" / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="no Hydra config directory"):
        resolve_config_dir(module)


def test_experiment_seed_changes_the_head_initialisation(tmp_path: Path) -> None:
    """A seed sweep must vary the head init, not just the data order (same across geometries)."""
    from hyperbolic_world_model.models.registry import build_model

    def head_state(seed: int, geometry: str) -> dict:
        cfg = _compose(tmp_path / f"{geometry}{seed}", f"seed={seed}", f"geometry={geometry}")
        assert int(cfg.models.head.seed) == seed
        return {
            k: v.clone() for k, v in build_model(cfg, action_dim=3).predictor.state_dict().items()
        }

    s0, s1 = head_state(0, "poincare"), head_state(1, "poincare")
    assert any(not torch.equal(s0[k], s1[k]) for k in s0)
    assert not torch.equal(s0["projection"], s1["projection"])
    # The same seed gives the same projection and initial weights in the other geometries.
    for geometry in ("euclidean", "lorentz"):
        other = head_state(0, geometry)
        assert torch.equal(other["projection"], s0["projection"])
        assert all(torch.equal(other[k], s0[k]) for k in s0 if k != "projection")


def test_tasks_are_checked_against_the_data_before_training(tmp_path: Path) -> None:
    """``long_horizon_consistency`` on unbranched data fails in the constructor path, not after epochs."""
    cfg = _compose(tmp_path, "tasks=long_horizon_consistency", "training.epochs=50")
    with pytest.raises(ValueError, match="no branch pairs"):
        run(cfg)
    assert not (tmp_path / "metrics.json").exists()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["tasks.0.horizon=9"], "latent_rollout: task horizon 9 exceeds the dataset horizon 8"),
        (
            ["tasks=compositional_generalization", "data.holdout_combinations=[[arm_a,fly]]"],
            "not present in the data",
        ),
        (
            [
                "tasks=compositional_generalization",
                "data.holdout_combinations=[[arm_a,reach]]",
                "tasks.0.horizon=9",
            ],
            "compositional_generalization: task horizon 9 exceeds",
        ),
    ],
)
def test_rollout_tasks_fail_before_the_model_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: list[str], match: str
) -> None:
    """A horizon longer than the data, or an invalid hold-out, used to surface only when the
    task ran, after every epoch had been trained."""
    from hyperbolic_world_model.training import train_predictor

    def no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("the model must not be built for a run that cannot be evaluated")

    monkeypatch.setattr(train_predictor, "build_model", no_model)
    cfg = _compose(tmp_path, "training.epochs=50", *overrides)
    with pytest.raises(ValueError, match=match):
        run(cfg)
    assert not (tmp_path / "metrics.json").exists()


def test_a_non_finite_loss_stops_training_and_writes_no_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One NaN action used to turn every weight and every metric into NaN, and the run still
    trained every epoch and saved its metrics.json as if it had succeeded."""
    from hyperbolic_world_model.data.synthetic import SyntheticTrajectoryDataset

    original = SyntheticTrajectoryDataset.__getitem__

    def corrupt(self: SyntheticTrajectoryDataset, idx: int) -> dict:
        item = dict(original(self, idx))
        if idx == 3:
            item["actions"] = item["actions"].clone()
            item["actions"][0, 0] = float("nan")
        return item

    monkeypatch.setattr(SyntheticTrajectoryDataset, "__getitem__", corrupt)
    with pytest.raises(FloatingPointError, match=r"epoch 0.*poincare, K=-1\.0, dim=8.*actions"):
        run(_compose(tmp_path, "training.epochs=50"))
    assert not (tmp_path / "metrics.json").exists()


def test_a_diverged_head_is_reported_as_such(tmp_path: Path) -> None:
    from hyperbolic_world_model.models.registry import build_model
    from hyperbolic_world_model.training.train_predictor import non_finite_loss_error

    bundle = build_model(_compose(tmp_path), action_dim=4)
    z, actions = torch.zeros(2, 3, 16), torch.zeros(2, 2, 4)
    assert "the head diverged" in str(non_finite_loss_error(bundle, 4, 7, z, actions))
    z[0, 0, 0] = float("inf")
    assert "encoder latents" in str(non_finite_loss_error(bundle, 4, 7, z, actions))


def test_a_task_listed_twice_is_refused_before_training(tmp_path: Path) -> None:
    """Results are keyed by task name, so the second latent_rollout used to overwrite the first
    in metrics.json and in latent_rollout_curves.csv without a word."""
    cfg = _compose(tmp_path, "training.epochs=50")
    cfg.tasks = OmegaConf.create(
        [{"name": "latent_rollout", "horizon": 2}, {"name": "latent_rollout", "horizon": 8}]
    )
    with pytest.raises(ValueError, match=r"listed more than once: \['latent_rollout'\]"):
        run(cfg)
    assert not (tmp_path / "metrics.json").exists()


def test_outputs_record_resolved_config_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """config.yaml used to keep ``${seed}`` and ``${oc.env:DATA_ROOT,data}`` unresolved, so it
    did not say which values the run used; HWM_DEVICE overrode a device recorded nowhere."""
    from hyperbolic_world_model.training.train_predictor import provenance

    monkeypatch.setenv("HWM_DEVICE", "cpu")
    cfg = _compose(tmp_path, "seed=2", "device=cuda", "training.epochs=1")
    run(cfg)
    text = (tmp_path / "config.yaml").read_text()
    assert "${" not in text
    assert OmegaConf.load(tmp_path / "config.yaml").models.head.seed == 2
    payload = json.loads((tmp_path / "metrics.json").read_text())
    assert payload["provenance"] == provenance("cpu")
    assert payload["provenance"]["torch"] == torch.__version__
    assert payload["provenance"]["geoopt"] and payload["provenance"]["python"]
    assert not list(tmp_path.glob("*.tmp"))  # written through a temporary file, then renamed
