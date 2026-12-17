from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import queue
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import mujoco
import numpy as np
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web, viewer_protocol

from engine.controller import LiveController
from engine.diagnostics import (
    JOINT_TYPES,
    TelemetryRingBuffer,
    inspect_model_physics,
    render_trace_plot,
    reset_with_noise,
    run_headless_rollout,
    summarize_trace,
)
from engine.feed import AgentFeed, AgentHudPlugin
from engine.renderer import OffscreenRenderer
from engine.workspace import DEFAULT_SCENE_XML, ProjectWorkspace, validate_project_name

T = TypeVar("T")

GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "plane": mujoco.mjtGeom.mjGEOM_PLANE,
}


def on_sim_thread(fn: Callable[..., T]) -> Callable[..., T]:
    """Automatically marshal calls onto the authoritative physics thread (re-entrant safe)."""

    @functools.wraps(fn)
    def wrapper(self: SimEngine, *args: Any, **kwargs: Any) -> T:
        if self._sim_thread_id is None or threading.get_ident() == self._sim_thread_id:
            return fn(self, *args, **kwargs)
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        self._cmd_queue.put((lambda: fn(self, *args, **kwargs), fut))
        return fut.result(timeout=30.0)

    return wrapper


def _normalize_geom_size(shape: str, size: list[float]) -> list[float]:
    vals = [float(x) for x in size]
    if shape == "sphere":
        return [vals[0], 0.0, 0.0]
    if shape in ("capsule", "cylinder"):
        if len(vals) < 2:
            raise ValueError(f"{shape} requires [radius, half_length]")
        return [vals[0], vals[1], 0.0]
    if len(vals) < 3:
        raise ValueError(f"{shape} requires [hx, hy, hz]")
    return vals[:3]


def _transfer_sim_state(
    old_model: mujoco.MjModel,
    old_data: mujoco.MjData,
    new_model: mujoco.MjModel,
    new_data: mujoco.MjData,
) -> None:
    """Preserve sim clock and matching joint/actuator states across MjSpec edits."""
    new_data.time = old_data.time
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_type = int(mujoco.mjtJoint.mjJNT_BALL)

    for j in range(new_model.njnt):
        jtype = int(new_model.jnt_type[j])
        jname = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_JOINT, j)
        old_j = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_JOINT, jname) if jname else -1

        if old_j >= 0 and int(old_model.jnt_type[old_j]) == jtype:
            nq = 7 if jtype == free_type else (4 if jtype == ball_type else 1)
            nv = 6 if jtype == free_type else (3 if jtype == ball_type else 1)
            nq0, oq0 = int(new_model.jnt_qposadr[j]), int(old_model.jnt_qposadr[old_j])
            nv0, ov0 = int(new_model.jnt_dofadr[j]), int(old_model.jnt_dofadr[old_j])
            new_data.qpos[nq0 : nq0 + nq] = old_data.qpos[oq0 : oq0 + nq]
            new_data.qvel[nv0 : nv0 + nv] = old_data.qvel[ov0 : ov0 + nv]
            continue

        if jtype == free_type:
            bid = int(new_model.jnt_bodyid[j])
            bname = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not bname:
                continue
            obid = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if obid < 0 or old_model.body_jntnum[obid] != 1:
                continue
            oj = int(old_model.body_jntadr[obid])
            if int(old_model.jnt_type[oj]) != free_type:
                continue
            nq0, oq0 = int(new_model.jnt_qposadr[j]), int(old_model.jnt_qposadr[oj])
            nv0, ov0 = int(new_model.jnt_dofadr[j]), int(old_model.jnt_dofadr[oj])
            new_data.qpos[nq0 : nq0 + 7] = old_data.qpos[oq0 : oq0 + 7]
            new_data.qvel[nv0 : nv0 + 6] = old_data.qvel[ov0 : ov0 + 6]

    for aid in range(new_model.nu):
        aname = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
        if aname:
            oaid = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if oaid >= 0:
                new_data.ctrl[aid] = old_data.ctrl[oaid]

    mujoco.mj_forward(new_model, new_data)


def _stability_check(model: mujoco.MjModel, steps: int = 10) -> None:
    scratch = mujoco.MjData(model)
    mujoco.mj_forward(model, scratch)
    for _ in range(steps):
        mujoco.mj_step(model, scratch)
    if not (np.all(np.isfinite(scratch.qpos)) and np.all(np.isfinite(scratch.qvel))):
        raise ValueError(
            "Scene compiled, but physics produced NaN/Inf within 10 steps "
            "(check overlapping geoms, zero inertia, or conflicting equality constraints)."
        )


def _describe_model(model: mujoco.MjModel) -> str:
    joints = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        for j in range(model.njnt)
    ]
    acts = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"act_{a}"
        for a in range(model.nu)
    ]
    cams = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, c) or f"cam_{c}"
        for c in range(model.ncam)
    ]
    return (
        f"Bodies: {model.nbody - 1}, Geoms: {model.ngeom}, "
        f"Joints ({len(joints)}): {joints}, Actuators ({len(acts)}): {acts}, "
        f"Cameras ({len(cams)}): {cams}, Equality constraints: {model.neq}"
    )


class SimEngine:
    """Authoritative MuJoCo simulation, live telemetry recorder, and WebViewer loop."""

    def __init__(
        self,
        workspace: ProjectWorkspace,
        feed: AgentFeed,
        renderer: OffscreenRenderer | None = None,
    ):
        self.workspace = workspace
        self.feed = feed
        self.renderer = renderer or OffscreenRenderer()

        self.model = mujoco.MjModel.from_xml_path(str(self.workspace.scene_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.paused = False
        self._rng = np.random.default_rng()
        self._active_forces: list[tuple[int, np.ndarray, float]] = []
        self._ctrl_targets: dict[str, float] = {}
        self._controller: LiveController | None = None
        self._last_controller_error: str | None = None
        self._telemetry = TelemetryRingBuffer(maxlen=600)
        self._recent_events: deque[str] = deque(maxlen=12)

        self._batch_spec: mujoco.MjSpec | None = None
        self._batch_dirty = False
        self._batch_events: list[str] = []

        self._cmd_queue: queue.Queue[
            tuple[Callable[[], Any], concurrent.futures.Future[Any] | None]
        ] = queue.Queue()
        self._sim_thread_id: int | None = None
        self._stop_event = threading.Event()
        self.viewer_ready = threading.Event()
        # Optional task world (hackathon mode): on_reset(model, data) after every reset and
        # on_step(model, data) after every physics step, e.g. moving people and doors.
        self.task_world: Any = None

    def stop(self) -> None:
        self._stop_event.set()

    def post(self, fn: Callable[[], Any]) -> None:
        """Enqueue a non-blocking action onto the physics thread (safe to call from ImGui HUD)."""
        self._cmd_queue.put((fn, None))

    def _note_event(self, text: str) -> None:
        self._recent_events.append(f"[t={self.data.time:.2f}s] {text}")

    # --- Internal swap/commit helpers ---
    def _detach_controller(self, reason: str = "") -> None:
        if self._controller is not None:
            self._controller.active = False
            self._controller = None
        self.feed.set_controller(
            f"stopped ({reason})" if reason else "none",
            loaded=False,
            active=False,
        )

    def _swap_model(self, new_model: mujoco.MjModel, preserve_state: bool = False) -> None:
        new_data = mujoco.MjData(new_model)
        if preserve_state:
            _transfer_sim_state(self.model, self.data, new_model, new_data)
            valid_acts = {
                mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                for a in range(new_model.nu)
            }
            self._ctrl_targets = {k: v for k, v in self._ctrl_targets.items() if k in valid_acts}
        else:
            mujoco.mj_forward(new_model, new_data)
            self._ctrl_targets.clear()
            if self._controller is not None:
                self._detach_controller("scene reloaded")
        self.model = new_model
        self.data = new_data
        self._active_forces.clear()
        self._telemetry.clear()

    def _commit_spec(self, spec: mujoco.MjSpec, preserve_state: bool) -> None:
        new_model = spec.compile()
        spec.compiler.savecompiled = False
        xml_out = spec.to_xml()
        self.workspace.backup_scene()
        self.workspace.scene_path.write_text(xml_out, encoding="utf-8")
        self._swap_model(new_model, preserve_state=preserve_state)

    # --- Project switching ---
    @on_sim_thread
    def use_project(self, name: str, scene_xml: str | None = None) -> str:
        clean = validate_project_name(name)
        # Avoid tearing down the controller & reloading the browser when already on this project
        if clean == self.workspace.project_name and scene_xml is None:
            return (
                f"Already on project '{clean}' (no reload needed). "
                f"{_describe_model(self.model)}"
            )

        target_scene = (self.workspace.projects_root / clean) / "scene.xml"
        if scene_xml is not None:
            candidate = mujoco.MjModel.from_xml_string(scene_xml)
            _stability_check(candidate)
        elif target_scene.exists():
            candidate = mujoco.MjModel.from_xml_path(str(target_scene))
        else:
            candidate = mujoco.MjModel.from_xml_string(DEFAULT_SCENE_XML)

        self._detach_controller("project switched")
        self._last_controller_error = None
        existed = self.workspace.activate(clean, initial_xml=scene_xml)

        self.model = candidate
        self.data = mujoco.MjData(candidate)
        mujoco.mj_forward(self.model, self.data)
        self._active_forces.clear()
        self._ctrl_targets.clear()
        self._telemetry.clear()
        self._recent_events.clear()
        self.paused = False

        self.feed.reset_for_project(self.workspace.trace_path, clean)
        verb = "Switched to existing" if existed else "Created and switched to"
        summary = _describe_model(self.model)
        self.feed.log("SIM", f"{verb} project '{clean}' -> {summary}")
        return f"{verb} project '{clean}' at projects/{clean}/. {summary}"

    # --- Scene & object mutations ---
    @on_sim_thread
    def reload_scene(self, xml_content: str) -> str:
        candidate = mujoco.MjModel.from_xml_string(xml_content)
        _stability_check(candidate)
        self.workspace.backup_scene()
        self.workspace.scene_path.write_text(xml_content, encoding="utf-8")
        self._swap_model(candidate, preserve_state=False)
        self._note_event("Scene reloaded (controller detached)")
        summary = _describe_model(candidate)
        self.feed.log("SIM", f"Loaded scene.xml -> {summary}")
        return f"Scene compiled and reloaded live. {summary}"

    @on_sim_thread
    def _begin_batch(self) -> None:
        self._batch_spec = mujoco.MjSpec.from_file(str(self.workspace.scene_path))
        self._batch_dirty = False
        self._batch_events = []

    @on_sim_thread
    def _commit_batch(self) -> None:
        spec, dirty, events = self._batch_spec, self._batch_dirty, self._batch_events
        self._batch_spec = None
        self._batch_dirty = False
        self._batch_events = []
        if spec is not None and dirty:
            self._commit_spec(spec, preserve_state=True)
            self.feed.log("SIM", f"Applied batch ({len(events)} edits): {', '.join(events)}")

    @contextlib.contextmanager
    def batch_edits(self) -> Iterator[None]:
        self._begin_batch()
        try:
            yield
        finally:
            self._commit_batch()

    @on_sim_thread
    def add_object(
        self,
        name: str,
        shape: str,
        size: list[float],
        pos: list[float],
        rgba: list[float] | None = None,
        mass: float = 1.0,
        static: bool = False,
    ) -> str:
        shape = shape.lower()
        if shape not in GEOM_TYPES:
            raise ValueError(f"Unsupported shape '{shape}'. Choose from {list(GEOM_TYPES)}.")

        in_batch = self._batch_spec is not None
        spec = self._batch_spec if in_batch else mujoco.MjSpec.from_file(str(self.workspace.scene_path))
        if spec.body(name) is not None:
            raise ValueError(f"Body '{name}' already exists. Choose a unique name.")

        body = spec.worldbody.add_body(name=name, pos=[float(v) for v in pos[:3]])
        if not static:
            body.add_freejoint(name=f"{name}_free")

        geom = body.add_geom(
            name=f"{name}_geom",
            type=GEOM_TYPES[shape],
            size=_normalize_geom_size(shape, size),
            rgba=[float(v) for v in (rgba or [0.85, 0.3, 0.25, 1.0])][:4],
        )
        if not static:
            geom.mass = float(mass)

        if in_batch:
            self._batch_dirty = True
            self._batch_events.append(f"+{name}")
            return f"Added {shape} '{name}' at {pos} (static={static}, mass={mass}, batched)."

        self._commit_spec(spec, preserve_state=True)
        self.feed.log("SIM", f"Spawned {shape} '{name}' at {pos} (static={static})")
        return f"Added {shape} '{name}' at {pos} (static={static}, mass={mass})."

    @on_sim_thread
    def remove_object(self, name: str) -> str:
        in_batch = self._batch_spec is not None
        spec = self._batch_spec if in_batch else mujoco.MjSpec.from_file(str(self.workspace.scene_path))
        body = spec.body(name)
        if body is None:
            raise ValueError(f"No body named '{name}' exists in scene.xml.")

        spec.delete(body)
        if in_batch:
            self._batch_dirty = True
            self._batch_events.append(f"-{name}")
            return f"Removed body '{name}' (batched)."

        self._commit_spec(spec, preserve_state=True)
        self.feed.log("SIM", f"Removed body '{name}'")
        return f"Removed body '{name}' from the simulation."

    # --- Physics actuation & posing ---
    @on_sim_thread
    def apply_force(
        self,
        body_name: str,
        force: list[float],
        torque: list[float] | None = None,
        duration_sec: float = 0.25,
    ) -> str:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid <= 0:
            raise ValueError(f"Body '{body_name}' not found.")
        wrench = np.zeros(6, dtype=np.float64)
        wrench[:3] = [float(x) for x in force[:3]]
        if torque:
            wrench[3:] = [float(x) for x in torque[:3]]

        end_time = float(self.data.time) + max(0.01, float(duration_sec))
        self._active_forces.append((bid, wrench, end_time))
        self.paused = False
        self.feed.log("SIM", f"Force {force} torque={torque or [0, 0, 0]} on '{body_name}' ({duration_sec:.2f}s)")
        return f"Applied force {force} (torque={torque or [0, 0, 0]}) to '{body_name}' for {duration_sec}s."

    @on_sim_thread
    def set_actuator_ctrl(self, actuator_name: str, value: float) -> str:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if aid < 0:
            avail = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                for i in range(self.model.nu)
            ]
            raise ValueError(f"Actuator '{actuator_name}' not found. Available: {avail}")

        val = float(value)
        if bool(self.model.actuator_ctrllimited[aid]):
            lo, hi = float(self.model.actuator_ctrlrange[aid][0]), float(self.model.actuator_ctrlrange[aid][1])
            val = max(lo, min(hi, val))

        self._ctrl_targets[actuator_name] = val
        self.data.ctrl[aid] = val
        self.paused = False
        self.feed.log("SIM", f"Actuator '{actuator_name}' ctrl -> {val}")
        warn = (
            f" Warning: live controller '{self._controller.label}' is running and may overwrite data.ctrl."
            if self._controller and self._controller.active
            else ""
        )
        return f"Set actuator '{actuator_name}' ctrl={val}.{warn}"

    @on_sim_thread
    def set_joint_state(
        self,
        joint_name: str,
        qpos: float | None = None,
        qvel: float | None = None,
    ) -> str:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            avail = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                for i in range(self.model.njnt)
            ]
            raise ValueError(f"Joint '{joint_name}' not found. Available: {avail}")
        jtype = int(self.model.jnt_type[jid])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(
                f"Joint '{joint_name}' is '{JOINT_TYPES.get(jtype, jtype)}'. Use set_body_pose for freejoints."
            )
        qadr, dadr = int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid])
        if qpos is not None:
            self.data.qpos[qadr] = float(qpos)
        if qvel is not None:
            self.data.qvel[dadr] = float(qvel)
        mujoco.mj_forward(self.model, self.data)
        self.feed.log("SIM", f"Joint '{joint_name}' -> qpos={qpos} qvel={qvel}")
        return f"Updated joint '{joint_name}' (qpos={self.data.qpos[qadr]:.4f}, qvel={self.data.qvel[dadr]:.4f})."

    @on_sim_thread
    def set_body_pose(
        self,
        body_name: str,
        pos: list[float] | None = None,
        vel: list[float] | None = None,
        ang_vel: list[float] | None = None,
    ) -> str:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid <= 0:
            raise ValueError(f"Body '{body_name}' not found.")
        if self.model.body_jntnum[bid] != 1:
            raise ValueError(f"Body '{body_name}' has no single freejoint (use set_joint_state for hinges/slides).")
        j = int(self.model.body_jntadr[bid])
        if int(self.model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"Body '{body_name}' is not a freejoint body (use set_joint_state for hinges/slides).")

        qadr, dadr = int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
        if pos is not None:
            self.data.qpos[qadr : qadr + 3] = [float(x) for x in pos[:3]]
        if vel is not None:
            self.data.qvel[dadr : dadr + 3] = [float(x) for x in vel[:3]]
            if ang_vel is None and all(float(x) == 0.0 for x in vel[:3]):
                ang_vel = [0.0, 0.0, 0.0]
        if ang_vel is not None:
            self.data.qvel[dadr + 3 : dadr + 6] = [float(x) for x in ang_vel[:3]]

        mujoco.mj_forward(self.model, self.data)
        self.feed.log("SIM", f"Updated '{body_name}' pos={pos} vel={vel} ang_vel={ang_vel}")
        return f"Updated '{body_name}' (pos={pos}, vel={vel}, ang_vel={ang_vel})."

    @on_sim_thread
    def control(
        self,
        action: str,
        *,
        reset_noise: float = 0.08,
        seed: int | None = None,
        keyframe: int | None = None,
        source: str = "agent",
    ) -> str:
        action = action.lower()
        detail = ""
        if action == "pause":
            self.paused = True
        elif action == "play":
            self.paused = False
        elif action == "reset":
            rng = np.random.default_rng(int(seed)) if seed is not None else self._rng
            noise = max(0.0, float(reset_noise))
            reset_with_noise(
                self.model,
                self.data,
                rng=rng,
                qpos_noise=noise,
                qvel_noise=0.6 * noise,
                keyframe=keyframe,
            )
            if self.task_world is not None:
                self.task_world.on_reset(self.model, self.data)
            self._active_forces.clear()
            self._ctrl_targets.clear()
            self._telemetry.clear()
            if self._controller is not None:
                was_active = self._controller.active
                try:
                    self._controller.attach(self.model, self.data)
                    self._controller.active = was_active
                    prefix = "RUNNING" if was_active else "PAUSED"
                    self.feed.set_controller(
                        f"{prefix} ({self._controller.label})",
                        loaded=True,
                        active=was_active,
                    )
                except Exception as exc:
                    self._last_controller_error = f"{type(exc).__name__}: {exc}"
                    self._detach_controller("init failed on reset")
                    self.feed.log("ERROR", f"Controller re-init failed on reset: {exc}")
            detail = f" (noise={noise:g})"
        else:
            raise ValueError("Action must be 'play', 'pause', or 'reset'.")
        self._note_event(f"{source} triggered sim {action}{detail}")
        self.feed.log("SIM", f"Simulation control -> {action}{detail} ({source})")
        return f"Simulation state set to '{action}'{detail} (t={self.data.time:.2f}s)."

    @on_sim_thread
    def poke(self, magnitude: float = 1.0, *, source: str = "UI") -> str:
        """Inject a random velocity disturbance to test whether a controller truly recovers."""
        mag = max(0.05, min(float(magnitude), 10.0))
        kicks: list[str] = []
        hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
        slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)
        ball_t = int(mujoco.mjtJoint.mjJNT_BALL)
        free_t = int(mujoco.mjtJoint.mjJNT_FREE)

        for jid in range(self.model.njnt):
            jt = int(self.model.jnt_type[jid])
            dadr = int(self.model.jnt_dofadr[jid])
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
            if jt in (hinge_t, slide_t):
                dv = float(self._rng.uniform(0.5 * mag, mag)) * float(self._rng.choice([-1.0, 1.0]))
                self.data.qvel[dadr] += dv
                kicks.append(f"{jname} {dv:+.2f}")
            elif jt == ball_t:
                dv = self._rng.uniform(-mag, mag, size=3)
                self.data.qvel[dadr : dadr + 3] += dv
                kicks.append(f"{jname} {[round(float(x), 2) for x in dv]}")

        if not kicks:
            for jid in range(self.model.njnt):
                if int(self.model.jnt_type[jid]) == free_t:
                    dadr = int(self.model.jnt_dofadr[jid])
                    jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
                    dv = self._rng.uniform(-mag, mag, size=2)
                    self.data.qvel[dadr : dadr + 2] += dv
                    kicks.append(f"{jname}_xy {[round(float(x), 2) for x in dv]}")

        if not kicks:
            return "No movable joints to poke."

        mujoco.mj_forward(self.model, self.data)
        self.paused = False
        summary = ", ".join(kicks)
        self._note_event(f"{source} poked sim ({summary})")
        self.feed.log("SIM", f"Poked simulation ({source}): {summary}")
        return f"Applied velocity disturbance ({summary}) at t={self.data.time:.2f}s."

    # --- Live controllers ---
    @on_sim_thread
    def start_controller(
        self,
        path: str = "controller.py",
        function_name: str = "step",
        rate_hz: float = 0.0,
        *,
        source: str = "agent",
    ) -> str:
        target = self.workspace.safe_path(path)
        if not target.exists():
            raise FileNotFoundError(
                f"Controller '{path}' not found in projects/{self.workspace.project_name}/."
            )
        ctrl = LiveController(target, self.workspace.project_dir, function_name=function_name, rate_hz=rate_hz)
        ctrl.dry_run(self.model, self.data, steps=10)
        ctrl.attach(self.model, self.data)
        self._controller = ctrl
        self._last_controller_error = None
        self._ctrl_targets.clear()
        self.paused = False
        self.feed.set_controller(f"RUNNING ({ctrl.label})", loaded=True, active=True)
        self._note_event(f"{source} started controller {ctrl.label}")
        self.feed.log("CTRL", f"Attached live controller {ctrl.label} (10-step dry run passed)")
        return f"Controller '{ctrl.label}' passed 10-step dry run and is now running live."

    @on_sim_thread
    def stop_controller(self, *, source: str = "agent") -> str:
        if self._controller is None:
            return "No controller is currently loaded."
        label = self._controller.label
        if not self._controller.active:
            return f"Controller '{label}' is already paused."
        self._controller.active = False
        self.data.ctrl[:] = 0.0
        self.feed.set_controller(f"PAUSED ({label})", loaded=True, active=False)
        self._note_event(f"{source} paused controller {label}")
        self.feed.log("CTRL", f"Paused controller '{label}' ({source})")
        return f"Paused controller '{label}' (you can resume or reload it from the UI)."

    @on_sim_thread
    def toggle_controller(self, *, source: str = "UI") -> str:
        if self._controller is None:
            return self.start_controller("controller.py", source=source)

        if self._controller.active:
            self._controller.active = False
            self.data.ctrl[:] = 0.0
            self.feed.set_controller(
                f"PAUSED ({self._controller.label})", loaded=True, active=False
            )
            self._note_event(f"{source} paused controller {self._controller.label}")
            self.feed.log("CTRL", f"Paused controller '{self._controller.label}' ({source})")
            return f"Paused controller '{self._controller.label}'."

        self._controller.active = True
        self.paused = False
        self.feed.set_controller(
            f"RUNNING ({self._controller.label})", loaded=True, active=True
        )
        self._note_event(f"{source} resumed controller {self._controller.label}")
        self.feed.log("CTRL", f"Resumed controller '{self._controller.label}' ({source})")
        return f"Resumed controller '{self._controller.label}'."

    @on_sim_thread
    def reload_controller(self, *, source: str = "UI") -> str:
        if self._controller is None:
            return self.start_controller("controller.py", source=source)
        return self.start_controller(
            path=self._controller.rel_path,
            function_name=self._controller.function_name,
            rate_hz=self._controller.rate_hz,
            source=source,
        )

    @property
    def active_controller_path(self) -> Path | None:
        return self._controller.path if self._controller is not None else None

    # --- Debugging & X-Ray Inspection ---
    @on_sim_thread
    def inspect_model(self) -> str:
        return inspect_model_physics(self.model, self.data)

    @on_sim_thread
    def inspect_controller(self) -> dict[str, Any]:
        if self._controller is None:
            return {
                "loaded": False,
                "active": False,
                "last_error": self._last_controller_error,
                "recent_events": list(self._recent_events),
            }
        return {
            "loaded": True,
            "active": self._controller.active,
            "file": self._controller.rel_path,
            "function": self._controller.function_name,
            "rate_hz": self._controller.rate_hz,
            "steps_run": self._controller.step_count,
            "avg_step_ms": round(self._controller.avg_step_ms, 3),
            "max_step_ms": round(self._controller.max_step_ms, 3),
            "state": self._controller.state_snapshot(),
            "current_ctrl": [round(float(x), 4) for x in self.data.ctrl],
            "last_error": self._controller.last_error or self._last_controller_error,
            "recent_events": list(self._recent_events),
        }

    @on_sim_thread
    def get_sim_time(self) -> float:
        return float(self.data.time)

    @on_sim_thread
    def get_trace(
        self,
        *,
        last_sec: float | None = 5.0,
        since_time: float | None = None,
        max_rows: int = 15,
        save_plot: bool = False,
    ) -> tuple[str, Path | None]:
        samples = (
            self._telemetry.since(since_time)
            if since_time is not None
            else self._telemetry.recent(last_sec or 5.0)
        )
        events_note = (
            "Recent Events: " + " | ".join(list(self._recent_events)[-4:])
            if self._recent_events
            else ""
        )
        saved_plot: Path | None = None
        if save_plot and len(samples) >= 2:
            out_path = self.workspace.renders_dir / f"trace_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            saved_plot = render_trace_plot(
                self.model,
                samples,
                out_path,
                title=f"Live Trace ({self.workspace.project_name})",
            )
            rel = self.workspace.rel(saved_plot)
            self.feed.set_last_shot(rel)
            self.feed.log("IMG", f"Plotted live trace -> projects/{self.workspace.project_name}/{rel}")
            events_note = (events_note + f"\nSaved plot -> projects/{self.workspace.project_name}/{rel}").strip()

        summary = summarize_trace(
            self.model,
            samples,
            title=f"Live Sim Trace ({self.workspace.project_name})",
            max_rows=max_rows,
            note=events_note,
        )
        return summary, saved_plot

    def run_rollout(
        self,
        *,
        duration_sec: float = 5.0,
        controller_path: str | None = "controller.py",
        function_name: str = "step",
        rate_hz: float = 0.0,
        reset_noise: float = 0.08,
        seed: int | None = None,
        keyframe: int | None = None,
        initial_qpos: dict[str, float] | None = None,
        initial_qvel: dict[str, float] | None = None,
        perturb_time: float | None = None,
        perturb_joint: str | None = None,
        perturb_qvel: float | None = None,
        max_rows: int = 15,
        save_plot: bool = False,
        save_csv: str | None = None,
    ) -> tuple[str, Path | None]:
        """Fast isolated headless rollout on the caller thread (never blocks the live viewer!)."""
        plot_path = (
            self.workspace.renders_dir / f"rollout_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            if save_plot
            else None
        )
        csv_path = self.workspace.safe_path(save_csv) if save_csv else None
        summary, saved_plot = run_headless_rollout(
            self.workspace.scene_path,
            self.workspace.project_dir,
            duration_sec=duration_sec,
            controller_path=controller_path,
            function_name=function_name,
            rate_hz=rate_hz,
            reset_noise=reset_noise,
            seed=seed,
            keyframe=keyframe,
            initial_qpos=initial_qpos,
            initial_qvel=initial_qvel,
            perturb_time=perturb_time,
            perturb_joint=perturb_joint,
            perturb_qvel=perturb_qvel,
            max_rows=max_rows,
            plot_path=plot_path,
            csv_path=csv_path,
        )
        if saved_plot is not None:
            rel = self.workspace.rel(saved_plot)
            self.feed.set_last_shot(rel)
            self.feed.log("IMG", f"Plotted rollout -> projects/{self.workspace.project_name}/{rel}")
        return summary, saved_plot

    # --- State inspection & offscreen rendering ---
    @on_sim_thread
    def get_state(self) -> dict[str, Any]:
        bodies = [
            {
                "name": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}",
                "pos": [round(float(x), 3) for x in self.data.xpos[bid]],
                "lin_vel": [round(float(x), 3) for x in self.data.cvel[bid][3:]],
                "ang_vel": [round(float(x), 3) for x in self.data.cvel[bid][:3]],
            }
            for bid in range(1, self.model.nbody)
        ]

        joints = []
        for jid in range(self.model.njnt):
            jtype = int(self.model.jnt_type[jid])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                joints.append(
                    {
                        "name": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}",
                        "type": JOINT_TYPES[jtype],
                        "qpos": round(float(self.data.qpos[int(self.model.jnt_qposadr[jid])]), 3),
                        "qvel": round(float(self.data.qvel[int(self.model.jnt_dofadr[jid])]), 3),
                    }
                )

        actuators = []
        for aid in range(self.model.nu):
            actuators.append(
                {
                    "name": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}",
                    "ctrl": round(float(self.data.ctrl[aid]), 3),
                    "ctrlrange": (
                        [
                            round(float(self.model.actuator_ctrlrange[aid][0]), 3),
                            round(float(self.model.actuator_ctrlrange[aid][1]), 3),
                        ]
                        if bool(self.model.actuator_ctrllimited[aid])
                        else None
                    ),
                }
            )

        contacts = sorted(
            {
                f"{mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.data.contact[i].geom1) or f'geom_{self.data.contact[i].geom1}'}"
                f" <-> "
                f"{mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.data.contact[i].geom2) or f'geom_{self.data.contact[i].geom2}'}"
                for i in range(min(int(self.data.ncon), 20))
            }
        )

        if self._controller and self._controller.active:
            ctrl_info = f"RUNNING {self._controller.label} ({self._controller.step_count} steps)"
        elif self._controller is not None:
            ctrl_info = f"PAUSED {self._controller.label} ({self._controller.step_count} steps)"
        elif self._last_controller_error:
            ctrl_info = f"stopped (last_error: {self._last_controller_error.splitlines()[-1]})"
        else:
            ctrl_info = "none"

        return {
            "project": self.workspace.project_name,
            "sim_time_sec": round(float(self.data.time), 3),
            "paused": self.paused,
            "controller": ctrl_info,
            "controller_state": self._controller.state_snapshot() if self._controller else {},
            "recent_events": list(self._recent_events)[-4:],
            "bodies": bodies,
            "joints": joints,
            "actuators": actuators,
            "equality_count": int(self.model.neq),
            "contacts": contacts,
        }

    @on_sim_thread
    def _snapshot_for_render(self) -> tuple[Path, Path, dict[str, Any]]:
        self.workspace.renders_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.workspace.renders_dir / f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        payload = {
            "qpos": self.data.qpos.tolist(),
            "qvel": self.data.qvel.tolist(),
            "ctrl": self.data.ctrl.tolist(),
            "time": float(self.data.time),
        }
        return self.workspace.scene_path, out_path, payload

    def capture_image(self, **kwargs: Any) -> tuple[Path, str]:
        scene_path, out_path, payload = self._snapshot_for_render()
        meta = self.renderer.capture(scene_path, out_path, payload, **kwargs)
        rel = self.workspace.rel(out_path)
        self.feed.set_last_shot(rel)
        self.feed.log(
            "IMG",
            f"Captured {meta['width']}x{meta['height']} -> projects/{self.workspace.project_name}/{rel} (backend={meta['backend']})",
        )
        summary = (
            f"Captured {meta['width']}x{meta['height']} image at "
            f"projects/{self.workspace.project_name}/{rel} "
            f"(t={payload['time']:.2f}s, backend={meta['backend']})."
        )
        return out_path, summary

    # --- Physics step & WebViewer loop ---
    def _apply_controls(self) -> None:
        self.data.xfrc_applied[:] = 0.0
        now = float(self.data.time)
        self._active_forces = [
            (bid, wrench, end_t)
            for bid, wrench, end_t in self._active_forces
            if now < end_t and bid < self.model.nbody
        ]
        for bid, wrench, _ in self._active_forces:
            self.data.xfrc_applied[bid] += wrench

        if self._controller and self._controller.active:
            try:
                self._controller.tick(self.model, self.data)
            except Exception:
                err = traceback.format_exc(limit=4).strip()
                label = self._controller.label
                self._controller.last_error = err
                self._last_controller_error = err
                self._detach_controller("ERROR - see log")
                self._note_event(f"Controller {label} crashed")
                self.feed.log("ERROR", f"Controller '{label}' crashed and was stopped:\n{err}")
        else:
            for aname, val in self._ctrl_targets.items():
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid >= 0:
                    self.data.ctrl[aid] = val

    def _drain_commands(self) -> None:
        while True:
            try:
                fn, fut = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                result = fn()
                if fut is not None:
                    fut.set_result(result)
            except Exception as exc:
                if fut is not None:
                    fut.set_exception(exc)
                else:
                    self.feed.log("ERROR", f"UI command failed: {exc}")

    def run_viewer_loop(self, http_port: int = 8080) -> None:
        self._sim_thread_id = threading.get_ident()
        config = viewer_protocol.ViewerConfig(
            title="MuJoCo LLM Playground",
            http_port=http_port,
            private=False,
            open_browser=False,
        )
        hud = AgentHudPlugin(
            self.feed,
            on_toggle_controller=lambda: self.post(lambda: self.toggle_controller(source="UI")),
            on_reload_controller=lambda: self.post(lambda: self.reload_controller(source="UI")),
            on_reset_sim=lambda: self.post(lambda: self.control("reset", source="UI")),
            on_poke_sim=lambda: self.post(lambda: self.poke(source="UI")),
        )
        print(f"\nMuJoCo WebViewer live at http://localhost:{http_port}\n", flush=True)

        with launch_web.launch(config, plugins=[studio_app.App(), hud]) as handle:
            self.viewer_ready.set()
            frame_idx = 0
            while handle.is_running() and not self._stop_event.is_set():
                t0 = time.perf_counter()
                self._drain_commands()
                self.model, self.data = handle.sync(self.model, self.data)

                if not self.paused:
                    dt = float(self.model.opt.timestep)
                    substeps = max(1, int(round((1.0 / 60.0) / dt)))
                    for _ in range(substeps):
                        self._apply_controls()
                        mujoco.mj_step(self.model, self.data)
                        if self.task_world is not None:
                            self.task_world.on_step(self.model, self.data)
                    ctrl_snap = self._controller.state_snapshot() if self._controller else {}
                    self._telemetry.record(self.model, self.data, ctrl_state=ctrl_snap)
                    if frame_idx % 6 == 0 and ctrl_snap:
                        self.feed.set_controller_vars(
                            ", ".join(f"{k}={v}" for k, v in list(ctrl_snap.items())[:4])
                        )
                    target_dt = substeps * dt
                else:
                    target_dt = 1.0 / 60.0

                frame_idx += 1
                remaining = target_dt - (time.perf_counter() - t0)
                if remaining > 0:
                    time.sleep(remaining)
