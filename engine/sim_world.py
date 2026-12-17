from __future__ import annotations

import concurrent.futures
import json
import queue
import shutil
import textwrap
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web, messages, plugin, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui

DEFAULT_SCENE_XML = """\
<mujoco model="playground">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <light name="top_light" pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.82 0.82 0.82 1"/>
    <body name="starter_box" pos="0 0 0.5">
      <freejoint name="starter_box_free"/>
      <geom name="starter_box_geom" type="box" size="0.2 0.2 0.2" rgba="0.2 0.6 0.9 1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
"""

GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "plane": mujoco.mjtGeom.mjGEOM_PLANE,
}


def _normalize_geom_size(shape: str, size: list[float]) -> list[float]:
    """MuJoCo MjSpec geom sizes are 3-float arrays; pad/validate cleanly."""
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


def _transfer_freejoint_states(
    old_model: mujoco.MjModel,
    old_data: mujoco.MjData,
    new_model: mujoco.MjModel,
    new_data: mujoco.MjData,
) -> None:
    """Keep existing dynamic bodies where they are when spawning/removing items."""
    for j in range(new_model.njnt):
        if new_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body_id = int(new_model.jnt_bodyid[j])
        body_name = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if not body_name:
            continue
        old_body_id = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if old_body_id < 0 or old_model.body_jntnum[old_body_id] != 1:
            continue
        old_j = int(old_model.body_jntadr[old_body_id])
        if old_model.jnt_type[old_j] != mujoco.mjtJoint.mjJNT_FREE:
            continue

        new_qpos_adr = int(new_model.jnt_qposadr[j])
        old_qpos_adr = int(old_model.jnt_qposadr[old_j])
        new_dof_adr = int(new_model.jnt_dofadr[j])
        old_dof_adr = int(old_model.jnt_dofadr[old_j])

        new_data.qpos[new_qpos_adr : new_qpos_adr + 7] = old_data.qpos[
            old_qpos_adr : old_qpos_adr + 7
        ]
        new_data.qvel[new_dof_adr : new_dof_adr + 6] = old_data.qvel[
            old_dof_adr : old_dof_adr + 6
        ]

    mujoco.mj_forward(new_model, new_data)


@dataclass
class TraceEntry:
    timestamp: str
    kind: str  # GOAL, THOUGHT, TOOL, RESULT, SIM, FINAL, ERROR
    text: str


class AgentFeed:
    """Thread-safe stream shared between the LLM thread, terminal, file log, and ImGui HUD."""

    ANSI = {
        "GOAL": "\033[1;36m",
        "THOUGHT": "\033[33m",
        "TOOL": "\033[1;34m",
        "RESULT": "\033[32m",
        "SIM": "\033[35m",
        "FINAL": "\033[1;32m",
        "ERROR": "\033[1;31m",
    }
    RESET = "\033[0m"

    def __init__(self, trace_file: Path, max_entries: int = 120):
        self._lock = threading.Lock()
        self._entries: deque[TraceEntry] = deque(maxlen=max_entries)
        self._status = "IDLE (Waiting for a goal)"
        self._goal = "(none)"
        self._trace_file = trace_file
        self._trace_file.parent.mkdir(parents=True, exist_ok=True)

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status

    def set_goal(self, goal: str) -> None:
        with self._lock:
            self._goal = goal
        self.log("GOAL", goal)

    def log(self, kind: str, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        entry = TraceEntry(timestamp=ts, kind=kind, text=text.strip())
        with self._lock:
            self._entries.append(entry)
            with self._trace_file.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"time": ts, "kind": kind, "text": entry.text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        color = self.ANSI.get(kind, "")
        print(f"{color}[{ts}][{kind}]{self.RESET} {entry.text}", flush=True)

    def snapshot(self) -> tuple[str, str, list[TraceEntry]]:
        with self._lock:
            return self._status, self._goal, list(self._entries)


class AgentHudPlugin(plugin.ViewerPlugin):
    """Dockable Dear ImGui panel streamed right inside MuJoCo WebViewer."""

    def __init__(self, feed: AgentFeed):
        super().__init__()
        self._feed = feed

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        status, goal, entries = self._feed.snapshot()
        if imgui.Begin("Agent Brain & Live Feed"):
            imgui.TextUnformatted(f"Status: {status}")
            if self.viewer.data is not None:
                imgui.TextUnformatted(f"Sim Time: {self.viewer.data.time:.2f} s")
            imgui.Separator()
            for line in textwrap.wrap(f"Goal: {goal}", width=58) or ["Goal: (none)"]:
                imgui.TextUnformatted(line)
            imgui.Separator()

            # Show the most recent 25 events wrapped cleanly to avoid C-printf formatting issues
            for entry in entries[-25:]:
                header = f"[{entry.timestamp}] {entry.kind}"
                imgui.TextUnformatted(header)
                for raw_line in entry.text.splitlines()[:8]:
                    wrapped = textwrap.wrap(raw_line, width=56) or [""]
                    for wline in wrapped:
                        imgui.TextUnformatted(f"  {wline}")
                imgui.Separator()
        imgui.End()


class SimWorld:
    """
    Owns the authoritative MuJoCo (model, data) and runs the real-time loop.
    Agent tools enqueue commands onto `_cmd_queue` and await their results safely.
    """

    def __init__(self, workspace_dir: Path, feed: AgentFeed):
        self.workspace_dir = workspace_dir.resolve()
        self.history_dir = self.workspace_dir / "history"
        self.scene_path = self.workspace_dir / "scene.xml"
        self.feed = feed

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        if not self.scene_path.exists():
            self.scene_path.write_text(DEFAULT_SCENE_XML, encoding="utf-8")

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.paused = False
        self._active_forces: list[tuple[int, np.ndarray, float]] = []
        self._cmd_queue: queue.Queue[tuple[Callable[[], Any], concurrent.futures.Future]] = (
            queue.Queue()
        )
        self._stop_event = threading.Event()

    # --- Workspace Jail ---
    def safe_path(self, rel_path: str) -> Path:
        candidate = (self.workspace_dir / rel_path).resolve()
        if not candidate.is_relative_to(self.workspace_dir):
            raise PermissionError(
                f"Access denied: '{rel_path}' escapes workspace '{self.workspace_dir}'."
            )
        return candidate

    def _backup_scene(self) -> None:
        if self.scene_path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            shutil.copy2(self.scene_path, self.history_dir / f"scene_{stamp}.xml")

    # --- Thread-Safe Command Execution ---
    def submit(self, fn: Callable[[], Any], timeout: float = 30.0) -> Any:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._cmd_queue.put((fn, fut))
        return fut.result(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()

    # --- Internal Sim Operations (Always run on the physics thread) ---
    def _swap_model(self, new_model: mujoco.MjModel, preserve_state: bool = False) -> None:
        new_data = mujoco.MjData(new_model)
        if preserve_state:
            _transfer_freejoint_states(self.model, self.data, new_model, new_data)
        else:
            mujoco.mj_forward(new_model, new_data)
        self.model = new_model
        self.data = new_data
        self._active_forces.clear()

    def op_write_scene(self, xml_content: str) -> str:
        # Validate compilation BEFORE modifying disk or live sim
        candidate_model = mujoco.MjModel.from_xml_string(xml_content)
        self._backup_scene()
        self.scene_path.write_text(xml_content, encoding="utf-8")
        self._swap_model(candidate_model, preserve_state=False)
        self.feed.log("SIM", f"Loaded new scene.xml ({candidate_model.nbody - 1} bodies)")
        return (
            f"Scene compiled and reloaded live. Bodies: {candidate_model.nbody - 1}, "
            f"Geoms: {candidate_model.ngeom}."
        )

    def op_add_object(
        self,
        name: str,
        shape: str,
        size: list[float],
        pos: list[float],
        rgba: list[float] | None = None,
        mass: float = 1.0,
        static: bool = False,
        preserve_state: bool = True,
    ) -> str:
        shape = shape.lower()
        if shape not in GEOM_TYPES:
            raise ValueError(f"Unsupported shape '{shape}'. Choose from {list(GEOM_TYPES)}.")

        spec = mujoco.MjSpec.from_file(str(self.scene_path))
        if spec.body(name) is not None:
            raise ValueError(f"A body named '{name}' already exists. Pick a unique name.")

        body = spec.worldbody.add_body(name=name, pos=[float(v) for v in pos[:3]])
        if not static:
            body.add_freejoint(name=f"{name}_free")

        geom_size = _normalize_geom_size(shape, size)
        geom_rgba = [float(v) for v in (rgba or [0.85, 0.3, 0.25, 1.0])][:4]
        geom = body.add_geom(
            name=f"{name}_geom",
            type=GEOM_TYPES[shape],
            size=geom_size,
            rgba=geom_rgba,
        )
        if not static:
            geom.mass = float(mass)

        new_model = spec.compile()
        spec.compiler.savecompiled = False
        xml_out = spec.to_xml()

        self._backup_scene()
        self.scene_path.write_text(xml_out, encoding="utf-8")
        self._swap_model(new_model, preserve_state=preserve_state)
        self.feed.log("SIM", f"Spawned {shape} '{name}' at {pos} (static={static})")
        return f"Added {shape} '{name}' at {pos} (static={static}, mass={mass})."

    def op_remove_object(self, name: str, preserve_state: bool = True) -> str:
        spec = mujoco.MjSpec.from_file(str(self.scene_path))
        body = spec.body(name)
        if body is None:
            raise ValueError(f"No body named '{name}' exists in scene.xml.")

        spec.delete(body)
        new_model = spec.compile()
        spec.compiler.savecompiled = False
        xml_out = spec.to_xml()

        self._backup_scene()
        self.scene_path.write_text(xml_out, encoding="utf-8")
        self._swap_model(new_model, preserve_state=preserve_state)
        self.feed.log("SIM", f"Removed body '{name}'")
        return f"Removed body '{name}' from the simulation."

    def op_apply_force(
        self,
        body_name: str,
        force: list[float],
        torque: list[float] | None = None,
        duration_sec: float = 0.2,
    ) -> str:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id <= 0:
            raise ValueError(f"Body '{body_name}' not found.")

        wrench = np.zeros(6, dtype=np.float64)
        wrench[:3] = [float(x) for x in force[:3]]
        if torque:
            wrench[3:] = [float(x) for x in torque[:3]]

        end_time = float(self.data.time) + max(0.01, float(duration_sec))
        self._active_forces.append((body_id, wrench, end_time))
        self.paused = False
        self.feed.log("SIM", f"Applying force {force} to '{body_name}' for {duration_sec:.2f}s")
        return f"Applied force {force} (torque={torque or [0,0,0]}) to '{body_name}' for {duration_sec}s."

    def op_set_body_pose(
        self,
        body_name: str,
        pos: list[float] | None = None,
        vel: list[float] | None = None,
    ) -> str:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id <= 0:
            raise ValueError(f"Body '{body_name}' not found.")
        if self.model.body_jntnum[body_id] != 1:
            raise ValueError(f"Body '{body_name}' does not have a single freejoint.")
        j = int(self.model.body_jntadr[body_id])
        if self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Body '{body_name}' is not a freejoint body.")

        qpos_adr = int(self.model.jnt_qposadr[j])
        dof_adr = int(self.model.jnt_dofadr[j])
        if pos is not None:
            self.data.qpos[qpos_adr : qpos_adr + 3] = [float(x) for x in pos[:3]]
        if vel is not None:
            self.data.qvel[dof_adr : dof_adr + 3] = [float(x) for x in vel[:3]]

        mujoco.mj_forward(self.model, self.data)
        self.feed.log("SIM", f"Updated '{body_name}' pos={pos} vel={vel}")
        return f"Updated '{body_name}' (pos={pos}, vel={vel})."

    def op_control(self, action: str) -> str:
        action = action.lower()
        if action == "pause":
            self.paused = True
        elif action == "play":
            self.paused = False
        elif action == "reset":
            mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self._active_forces.clear()
        else:
            raise ValueError("Action must be one of: 'play', 'pause', 'reset'.")
        self.feed.log("SIM", f"Simulation control -> {action}")
        return f"Simulation state set to '{action}' (t={self.data.time:.2f}s)."

    def op_get_state(self) -> dict[str, Any]:
        bodies = []
        for bid in range(1, self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            pos = [round(float(x), 3) for x in self.data.xpos[bid]]
            lin_vel = [round(float(x), 3) for x in self.data.cvel[bid][3:]]
            bodies.append({"name": name, "pos": pos, "lin_vel": lin_vel})

        contacts = []
        for i in range(min(int(self.data.ncon), 15)):
            c = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom_{c.geom1}"
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom_{c.geom2}"
            contacts.append(f"{g1} <-> {g2}")

        return {
            "sim_time_sec": round(float(self.data.time), 3),
            "paused": self.paused,
            "bodies": bodies,
            "contacts": sorted(set(contacts)),
        }

    # --- Main Real-Time Physics + WebViewer Loop ---
    def _apply_active_forces(self) -> None:
        self.data.xfrc_applied[:] = 0.0
        now = float(self.data.time)
        still_active = []
        for body_id, wrench, end_time in self._active_forces:
            if now < end_time and body_id < self.model.nbody:
                self.data.xfrc_applied[body_id] += wrench
                still_active.append((body_id, wrench, end_time))
        self._active_forces = still_active

    def run_viewer_loop(self, http_port: int = 8080) -> None:
        config = viewer_protocol.ViewerConfig(
            title="MuJoCo LLM Playground",
            http_port=http_port,
            private=False,
            open_browser=False,
        )
        hud = AgentHudPlugin(self.feed)

        print(f"\nMuJoCo WebViewer live at http://localhost:{http_port}\n", flush=True)

        with launch_web.launch(config, plugins=[studio_app.App(), hud]) as handle:
            while handle.is_running() and not self._stop_event.is_set():
                step_start = time.perf_counter()

                # 1. Execute any queued agent commands atomically
                while True:
                    try:
                        fn, fut = self._cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        fut.set_result(fn())
                    except Exception as exc:
                        fut.set_exception(exc)

                # 2. Push current (or newly swapped) model/data to the browser viewer
                self.model, self.data = handle.sync(self.model, self.data)

                # 3. Advance physics in real time (~60 Hz batching for low CPU overhead)
                if not self.paused:
                    dt = float(self.model.opt.timestep)
                    substeps = max(1, int(round((1.0 / 60.0) / dt)))
                    for _ in range(substeps):
                        self._apply_active_forces()
                        mujoco.mj_step(self.model, self.data)
                    target_dt = substeps * dt
                else:
                    target_dt = 1.0 / 60.0

                elapsed = time.perf_counter() - step_start
                remaining = target_dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)
