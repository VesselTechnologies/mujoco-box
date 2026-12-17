from __future__ import annotations

import importlib.util
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


class LiveController:
    """Loads, validates, and ticks a user/agent Python controller inside the physics loop.

    Contract inside controller.py:
      - Optional `init(model, data) -> dict` returning controller state.
      - Required `step(model, data, state)` or `step(model, data)` writing `data.ctrl[...]`.
    """

    def __init__(
        self,
        path: Path,
        project_dir: Path,
        function_name: str = "step",
        rate_hz: float = 0.0,
    ):
        self.path = path.resolve()
        self.project_dir = project_dir.resolve()
        self.rel_path = str(self.path.relative_to(self.project_dir))
        self.function_name = function_name
        self.rate_hz = max(0.0, float(rate_hz))

        self.state: Any = {}
        self.step_count = 0
        self.last_error: str | None = None
        self.active = False
        self._last_tick_time = -1e9

        self._init_fn, self._step_fn, self._takes_state = self._load_module()

    def _load_module(self) -> tuple[Any, Any, bool]:
        mod_name = f"_mj_ctrl_{int(time.time() * 1000)}_{id(self)}"
        spec = importlib.util.spec_from_file_location(mod_name, str(self.path))
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not import controller from '{self.rel_path}'.")
        mod = importlib.util.module_from_spec(spec)

        proj_str = str(self.project_dir)
        added = proj_str not in sys.path
        if added:
            sys.path.insert(0, proj_str)
        try:
            spec.loader.exec_module(mod)
        finally:
            if added and proj_str in sys.path:
                sys.path.remove(proj_str)

        fn = getattr(mod, self.function_name, None)
        if not callable(fn):
            raise ValueError(
                f"Controller '{self.rel_path}' must define callable "
                f"'{self.function_name}(model, data, state)' or '(model, data)'."
            )

        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
        return getattr(mod, "init", None), fn, (has_varargs or len(pos_params) >= 3)

    def _invoke(self, model: mujoco.MjModel, data: mujoco.MjData, state: Any) -> None:
        if self._takes_state:
            self._step_fn(model, data, state)
        else:
            self._step_fn(model, data)

    def dry_run(self, model: mujoco.MjModel, data: mujoco.MjData, steps: int = 10) -> None:
        """Run on a scratch MjData to catch syntax/runtime errors and NaN outputs up front."""
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        scratch.qvel[:] = data.qvel
        scratch.ctrl[:] = data.ctrl
        scratch.time = data.time
        mujoco.mj_forward(model, scratch)

        scratch_state: Any = {}
        if callable(self._init_fn):
            res = self._init_fn(model, scratch)
            if res is not None:
                scratch_state = res

        for _ in range(steps):
            self._invoke(model, scratch, scratch_state)
            mujoco.mj_step(model, scratch)
            if not (
                np.all(np.isfinite(scratch.ctrl))
                and np.all(np.isfinite(scratch.qpos))
                and np.all(np.isfinite(scratch.qvel))
            ):
                raise ValueError("Controller produced NaN/Inf values during 10-step dry run.")

    def attach(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.state = {}
        if callable(self._init_fn):
            res = self._init_fn(model, data)
            if res is not None:
                self.state = res
        self.step_count = 0
        self.last_error = None
        self._last_tick_time = -1e9
        self.active = True

    def tick(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if not self.active:
            return
        if self.rate_hz > 0.0 and (float(data.time) - self._last_tick_time) < (1.0 / self.rate_hz) - 1e-9:
            return
        self._invoke(model, data, self.state)
        if not np.all(np.isfinite(data.ctrl)):
            raise ValueError("Controller wrote NaN/Inf to data.ctrl.")
        self._last_tick_time = float(data.time)
        self.step_count += 1

    @property
    def label(self) -> str:
        rate = f" @{self.rate_hz:g}Hz" if self.rate_hz > 0 else ""
        return f"{self.rel_path}:{self.function_name}{rate}"
