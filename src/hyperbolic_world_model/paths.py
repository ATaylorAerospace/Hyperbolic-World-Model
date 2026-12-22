"""Environment-derived settings: data and checkpoint roots, and the device override.

``.env.example`` lists ``DATA_ROOT=`` and ``CKPT_ROOT=`` with nothing after the equals sign, and
the run scripts export whatever ``.env`` holds. An exported *empty* variable is still a set
variable: ``${oc.env:DATA_ROOT,data}`` then resolves to the empty string, and the DROID root
becomes ``/droid`` at the top of the file system instead of ``data/droid``. Everything in this
package that reads one of these variables therefore goes through :func:`env_value`, which treats a
blank value as unset, and the trainer calls :func:`drop_blank_env` before any config value is
resolved so the ``oc.env`` defaults in ``configs/data/*.yaml`` apply as documented.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

#: Variables this package reads. A blank value for any of them means "use the default".
ENV_VARS: tuple[str, ...] = ("DATA_ROOT", "CKPT_ROOT", "HWM_DEVICE", "HF_TOKEN")


def env_value(name: str) -> str | None:
    """The value of environment variable ``name``, or ``None`` when it is unset or blank."""
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value


def drop_blank_env(names: Iterable[str] = ENV_VARS) -> list[str]:
    """Remove the variables in ``names`` that are set to a blank value; returns the ones removed.

    After this, ``${oc.env:NAME,default}`` falls back to its default for a blank ``NAME`` exactly
    as it does for an unset one.
    """
    removed = []
    for name in names:
        if name in os.environ and env_value(name) is None:
            del os.environ[name]
            removed.append(name)
    return removed


def data_root() -> Path:
    """``DATA_ROOT`` from the environment, ``data`` when it is unset or blank."""
    return Path(env_value("DATA_ROOT") or "data")


def ckpt_root() -> Path:
    """``CKPT_ROOT`` from the environment, ``checkpoints`` when it is unset or blank."""
    return Path(env_value("CKPT_ROOT") or "checkpoints")


def device_override() -> str | None:
    """``HWM_DEVICE`` from the environment, ``None`` when it is unset or blank."""
    return env_value("HWM_DEVICE")


__all__ = ["ENV_VARS", "ckpt_root", "data_root", "device_override", "drop_blank_env", "env_value"]
