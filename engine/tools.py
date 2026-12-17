from __future__ import annotations

import json
import time
from typing import Any, Callable

from engine.sim_world import SimWorld


def _format_state(state: dict[str, Any]) -> str:
    """Compact multi-line summary so logs/HUD show every body, joint, and actuator."""
    lines = [
        f"t={state['sim_time_sec']}s paused={state['paused']} eq={state['equality_count']}"
    ]
    if state["bodies"]:
        lines.append("Bodies:")
        for b in state["bodies"]:
            lines.append(
                f"  - {b['name']}: pos={b['pos']} vel={b['lin_vel']} ang={b['ang_vel']}"
            )
    else:
        lines.append("Bodies: (none)")

    if state["joints"]:
        lines.append("Joints:")
        for j in state["joints"]:
            lines.append(f"  - {j['name']} ({j['type']}): qpos={j['qpos']} qvel={j['qvel']}")

    if state["actuators"]:
        lines.append("Actuators:")
        for a in state["actuators"]:
            rng = f" range={a['ctrlrange']}" if a["ctrlrange"] is not None else ""
            lines.append(f"  - {a['name']}: ctrl={a['ctrl']}{rng}")

    if state["contacts"]:
        lines.append(f"Contacts: {', '.join(state['contacts'])}")
    return "\n".join(lines)


def build_toolset(sim: SimWorld) -> tuple[dict[str, Callable[..., str]], list[dict[str, Any]]]:
    """Create workspace-jailed file tools + live MuJoCo control tools."""

    # --- Tool Implementations ---
    def get_sim_state() -> str:
        state = sim.submit(sim.op_get_state)
        return _format_state(state)

    def read_scene() -> str:
        return sim.scene_path.read_text(encoding="utf-8")

    def write_scene(xml: str) -> str:
        return sim.submit(lambda: sim.op_write_scene(xml))

    def add_object(
        name: str,
        shape: str,
        size: list[float],
        pos: list[float],
        rgba: list[float] | None = None,
        mass: float = 1.0,
        static: bool = False,
    ) -> str:
        return sim.submit(
            lambda: sim.op_add_object(
                name=name,
                shape=shape,
                size=size,
                pos=pos,
                rgba=rgba,
                mass=mass,
                static=static,
            )
        )

    def remove_object(name: str) -> str:
        return sim.submit(lambda: sim.op_remove_object(name))

    def apply_force(
        body_name: str,
        force: list[float],
        torque: list[float] | None = None,
        duration_sec: float = 0.25,
    ) -> str:
        return sim.submit(
            lambda: sim.op_apply_force(
                body_name=body_name,
                force=force,
                torque=torque,
                duration_sec=duration_sec,
            )
        )

    def set_actuator_ctrl(actuator_name: str, value: float) -> str:
        return sim.submit(lambda: sim.op_set_actuator_ctrl(actuator_name, value))

    def set_body_pose(
        body_name: str,
        pos: list[float] | None = None,
        vel: list[float] | None = None,
        ang_vel: list[float] | None = None,
    ) -> str:
        return sim.submit(
            lambda: sim.op_set_body_pose(
                body_name=body_name,
                pos=pos,
                vel=vel,
                ang_vel=ang_vel,
            )
        )

    def control_sim(action: str) -> str:
        return sim.submit(lambda: sim.op_control(action))

    def wait_and_observe(seconds: float = 1.5) -> str:
        clamped = max(0.1, min(float(seconds), 10.0))
        sim.feed.set_status(f"OBSERVING LIVE PHYSICS ({clamped:.1f}s)...")
        time.sleep(clamped)
        state = sim.submit(sim.op_get_state)
        return _format_state(state)

    def list_workspace() -> str:
        files = sorted(
            str(p.relative_to(sim.workspace_dir))
            for p in sim.workspace_dir.rglob("*")
            if p.is_file() and not p.is_relative_to(sim.history_dir)
        )
        return json.dumps(files, indent=2)

    def read_workspace_file(path: str) -> str:
        target = sim.safe_path(path)
        return target.read_text(encoding="utf-8")

    def write_workspace_file(path: str, content: str) -> str:
        target = sim.safe_path(path)
        if target == sim.scene_path:
            return write_scene(content)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to workspace/{path}."

    registry: dict[str, Callable[..., str]] = {
        "get_sim_state": get_sim_state,
        "read_scene": read_scene,
        "write_scene": write_scene,
        "add_object": add_object,
        "remove_object": remove_object,
        "apply_force": apply_force,
        "set_actuator_ctrl": set_actuator_ctrl,
        "set_body_pose": set_body_pose,
        "control_sim": control_sim,
        "wait_and_observe": wait_and_observe,
        "list_workspace": list_workspace,
        "read_workspace_file": read_workspace_file,
        "write_workspace_file": write_workspace_file,
    }

    schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_sim_state",
                "description": "Read sim time, pause status, body poses/velocities/angular velocities, joint positions/velocities, actuator ctrl values, equality count, and contacts.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_scene",
                "description": "Read the current MJCF XML in workspace/scene.xml.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_scene",
                "description": "Replace workspace/scene.xml with new MJCF XML and live-reload the viewer (runs a 10-step NaN stability check before swapping). Use for joints, actuators, equality constraints, ramps, or full redesigns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "xml": {"type": "string", "description": "Complete valid MuJoCo MJCF XML string."}
                    },
                    "required": ["xml"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "add_object",
                "description": "Spawn a new body (box, sphere, capsule, cylinder, plane) into the live simulation while keeping existing bodies and sim time in place.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Unique body name, e.g. 'red_ball'."},
                        "shape": {
                            "type": "string",
                            "enum": ["box", "sphere", "capsule", "cylinder", "plane"],
                        },
                        "size": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "box/plane: [hx,hy,hz]; sphere: [radius]; capsule/cylinder: [radius, half_length].",
                        },
                        "pos": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "[x, y, z] spawn coordinates in meters.",
                        },
                        "rgba": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional [r, g, b, a] color from 0 to 1.",
                        },
                        "mass": {"type": "number", "description": "Mass in kg (ignored if static=true)."},
                        "static": {"type": "boolean", "description": "If true, fixed in world (no freejoint)."},
                    },
                    "required": ["name", "shape", "size", "pos"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "remove_object",
                "description": "Remove a named body from the live simulation while preserving remaining bodies and sim time.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "apply_force",
                "description": "Apply a temporary world-frame force [fx, fy, fz] (and optional torque) to a body for duration_sec.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "body_name": {"type": "string"},
                        "force": {"type": "array", "items": {"type": "number"}},
                        "torque": {"type": "array", "items": {"type": "number"}},
                        "duration_sec": {"type": "number", "description": "How long to push (e.g. 0.25)."},
                    },
                    "required": ["body_name", "force"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_actuator_ctrl",
                "description": "Set a persistent control target (`data.ctrl`) on a named MJCF actuator (e.g. motor torque, velocity servo, or position servo). Persists across steps until changed or reset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "actuator_name": {"type": "string"},
                        "value": {"type": "number"},
                    },
                    "required": ["actuator_name", "value"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_body_pose",
                "description": "Teleport or set linear velocity [vx, vy, vz] and/or angular velocity [wx, wy, wz] on a freejoint body. Setting vel=[0,0,0] without ang_vel also stops spin.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "body_name": {"type": "string"},
                        "pos": {"type": "array", "items": {"type": "number"}},
                        "vel": {"type": "array", "items": {"type": "number"}},
                        "ang_vel": {"type": "array", "items": {"type": "number"}},
                    },
                    "required": ["body_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "control_sim",
                "description": "Play, pause, or reset the live physics simulation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["play", "pause", "reset"]}
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "wait_and_observe",
                "description": "Let live real-time physics run for N seconds (0.1 to 10.0) so you can watch what happens, then return the updated simulation state.",
                "parameters": {
                    "type": "object",
                    "properties": {"seconds": {"type": "number"}},
                    "required": ["seconds"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_workspace",
                "description": "List files inside the sandboxed workspace directory.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_workspace_file",
                "description": "Read a file inside workspace/.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_workspace_file",
                "description": "Write a file inside workspace/ (e.g., notes or alternative XML presets).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
    ]

    return registry, schemas
