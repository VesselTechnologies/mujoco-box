from __future__ import annotations

import types
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


def sanitize_state(state: Any, max_items: int = 12) -> dict[str, Any]:
    """Extract a compact, JSON-safe snapshot of controller state for HUD & telemetry."""
    if not isinstance(state, dict):
        return {"value": repr(state)[:120]}
    out: dict[str, Any] = {}
    for k, v in list(state.items())[:max_items]:
        key = str(k)
        if isinstance(v, bool):
            out[key] = v
        elif isinstance(v, (int, np.integer)):
            out[key] = int(v)
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            out[key] = round(fv, 4) if np.isfinite(fv) else str(fv)
        elif isinstance(v, str):
            out[key] = v[:80]
        elif isinstance(v, (list, tuple)) and len(v) <= 6:
            out[key] = [
                round(float(x), 3) if isinstance(x, (int, float, np.number)) else str(x)[:20]
                for x in v
            ]
        elif isinstance(v, np.ndarray) and v.size <= 6:
            out[key] = [round(float(x), 3) for x in v.ravel()]
        else:
            out[key] = f"<{type(v).__name__}>"
    return out


def _guard_state_tampering(
    data: mujoco.MjData,
    fn: Any,
    *args: Any,
) -> Any:
    """Run a controller callback while enforcing read-only physics state (only data.ctrl may change)."""
    guarded_fields = ("qpos", "qvel", "xfrc_applied", "qfrc_applied")
    snapshots: dict[str, np.ndarray] = {}
    for attr in guarded_fields:
        arr = getattr(data, attr, None)
        if arr is not None:
            snapshots[attr] = np.array(arr, copy=True)

    result = fn(*args)

    tampered: list[str] = []
    for attr, orig in snapshots.items():
        cur = getattr(data, attr)
        if not np.array_equal(cur, orig):
            cur[:] = orig
            tampered.append(f"data.{attr}")

    if tampered:
        raise PermissionError(
            f"Controller attempted to cheat by mutating {', '.join(tampered)} directly. "
            "Only write actuator commands to data.ctrl."
        )
    return result


class LiveController:
    """Loads, validates, and ticks a user/agent Python controller inside the physics loop.

    Contract inside controller.py:
      - Optional `init(model, data) -> dict` returning controller state.
      - Required `step(model, data, state)` or `step(model, data)` writing ONLY `data.ctrl[...]`.
        Mutating `data.qpos`, `data.qvel`, `data.xfrc_applied`, or `data.qfrc_applied` raises
        PermissionError immediately during dry-run, rollout, and live execution.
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
        self._total_step_ms = 0.0
        self.max_step_ms = 0.0

        self._init_fn, self._step_fn, self._takes_state = self._load_module()

    def _load_module(self) -> tuple[Any, Any, bool]:
        # Compile directly from source text so rapid same-size hot-reloads never hit stale .pyc caches
        mod_name = f"_mj_ctrl_{time.time_ns()}_{id(self)}"
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(self.path)
        source = self.path.read_text(encoding="utf-8")
        code = compile(source, str(self.path), "exec")

        proj_str = str(self.project_dir)
        added = proj_str not in sys.path
        if added:
            sys.path.insert(0, proj_str)
        try:
            exec(code, mod.__dict__)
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

    def _invoke_init(self, model: mujoco.MjModel, data: mujoco.MjData) -> Any:
        if not callable(self._init_fn):
            return {}
        res = _guard_state_tampering(data, self._init_fn, model, data)
        return res if res is not None else {}

    def _invoke(self, model: mujoco.MjModel, data: mujoco.MjData, state: Any) -> None:
        if self._takes_state:
            _guard_state_tampering(data, self._step_fn, model, data, state)
        else:
            _guard_state_tampering(data, self._step_fn, model, data)

    def dry_run(self, model: mujoco.MjModel, data: mujoco.MjData, steps: int = 10) -> None:
        """Run on a scratch MjData to catch syntax/runtime errors, state tampering, and NaNs."""
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        scratch.qvel[:] = data.qvel
        scratch.ctrl[:] = data.ctrl
        scratch.time = data.time
        mujoco.mj_forward(model, scratch)

        scratch_state = self._invoke_init(model, scratch)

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
        self.state = self._invoke_init(model, data)
        self.step_count = 0
        self.last_error = None
        self._last_tick_time = -1e9
        self._total_step_ms = 0.0
        self.max_step_ms = 0.0
        self.active = True

    def tick(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if not self.active:
            return
        if self.rate_hz > 0.0 and (float(data.time) - self._last_tick_time) < (1.0 / self.rate_hz) - 1e-9:
            return
        t0 = time.perf_counter()
        self._invoke(model, data, self.state)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not np.all(np.isfinite(data.ctrl)):
            raise ValueError("Controller wrote NaN/Inf to data.ctrl.")
        self._last_tick_time = float(data.time)
        self.step_count += 1
        self._total_step_ms += dt_ms
        if dt_ms > self.max_step_ms:
            self.max_step_ms = dt_ms

    @property
    def avg_step_ms(self) -> float:
        return self._total_step_ms / self.step_count if self.step_count else 0.0

    def state_snapshot(self) -> dict[str, Any]:
        return sanitize_state(self.state)

    @property
    def label(self) -> str:
        rate = f" @{self.rate_hz:g}Hz" if self.rate_hz > 0 else ""
        return f"{self.rel_path}:{self.function_name}{rate}"
