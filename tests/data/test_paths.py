"""Environment-derived roots: a blank variable (the ``.env`` template) means "use the default"."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from hyperbolic_world_model import paths
from hyperbolic_world_model.data.cosmos3 import default_root
from hyperbolic_world_model.training.train_predictor import CONFIG_DIR


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_blank_variables_read_as_unset(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    for name in paths.ENV_VARS:
        monkeypatch.setenv(name, blank)
    assert all(paths.env_value(name) is None for name in paths.ENV_VARS)
    assert paths.data_root() == Path("data") and paths.ckpt_root() == Path("checkpoints")
    assert paths.device_override() is None
    assert default_root() == Path("data") / "cosmos3_generated"


def test_set_variables_are_used_as_given(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "d"))
    monkeypatch.setenv("CKPT_ROOT", str(tmp_path / "c"))
    monkeypatch.setenv("HWM_DEVICE", "cuda:1")
    assert paths.data_root() == tmp_path / "d" and paths.ckpt_root() == tmp_path / "c"
    assert paths.device_override() == "cuda:1"
    assert default_root() == tmp_path / "d" / "cosmos3_generated"
    assert default_root(tmp_path / "other") == tmp_path / "other" / "cosmos3_generated"
    monkeypatch.delenv("DATA_ROOT")
    assert paths.env_value("DATA_ROOT") is None and paths.data_root() == Path("data")


def test_drop_blank_env_removes_only_blank_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", "")
    monkeypatch.setenv("CKPT_ROOT", "/weights")
    monkeypatch.setenv("HWM_DEVICE", " ")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("UNRELATED_BLANK", "")
    assert paths.drop_blank_env() == ["DATA_ROOT", "HWM_DEVICE"]
    assert paths.env_value("CKPT_ROOT") == "/weights"
    import os

    assert "DATA_ROOT" not in os.environ and "HWM_DEVICE" not in os.environ
    assert os.environ["UNRELATED_BLANK"] == ""  # only the variables this package reads
    assert paths.drop_blank_env() == []  # idempotent


@pytest.mark.parametrize(
    "name, sub", [("droid", "droid"), ("cosmos3_generated", "cosmos3_generated")]
)
def test_data_configs_resolve_a_blank_data_root_to_the_default(
    monkeypatch: pytest.MonkeyPatch, name: str, sub: str
) -> None:
    """``${oc.env:DATA_ROOT,data}`` only falls back for an unset variable: exported blank, the
    DROID root used to resolve to ``/droid`` at the top of the file system."""
    cfg = OmegaConf.load(Path(CONFIG_DIR) / "data" / f"{name}.yaml")
    monkeypatch.setenv("DATA_ROOT", "")
    assert cfg.root == f"/{sub}"  # the behaviour drop_blank_env exists to prevent
    paths.drop_blank_env()
    assert cfg.root == f"data/{sub}"
    monkeypatch.setenv("DATA_ROOT", "/mnt/sets")
    assert cfg.root == f"/mnt/sets/{sub}"
