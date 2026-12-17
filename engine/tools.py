from __future__ import annotations

import json
import time
from typing import Annotated, Any, Literal

from engine.sim import SimEngine
from engine.tool_registry import ToolRegistry, ToolResult


def format_sim_state(state: dict[str, Any]) -> str:
    """Compact line-per-entity readout optimized for both LLM context and ImGui HUD."""
    lines = [
        f"project={state['project']} t={state['sim_time_sec']}s paused={state['paused']} "
        f"eq={state['equality_count']} controller={state['controller']}"
    ]
    if state.get("controller_state"):
        lines.append(f"Controller State: {state['controller_state']}")
    if state.get("recent_events"):
        lines.append("Recent Events: " + " | ".join(state["recent_events"]))

    if state["bodies"]:
        lines.append("Bodies:")
        for b in state["bodies"]:
            lines.append(f"  - {b['name']}: pos={b['pos']} vel={b['lin_vel']} ang={b['ang_vel']}")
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


def build_tools(sim: SimEngine) -> ToolRegistry:
    """Register all workspace, project, debugging, controller, vision, and live MuJoCo tools."""
    ws = sim.workspace
    reg = ToolRegistry()

    # --- Projects ---
    @reg.register()
    def list_projects() -> str:
        """List all isolated project subdirectories under projects/ and show the active project."""
        return json.dumps({"active_project": ws.project_name, "projects": ws.list_projects()}, indent=2)

    @reg.register()
    def use_project(
        name: Annotated[str, "Project name (1-64 chars: letters, digits, '_' or '-')."],
        scene_xml: Annotated[str | None, "Optional initial MJCF XML when creating a new project."] = None,
    ) -> str:
        """Switch to an existing project or create a new isolated project under projects/<name>/."""
        return sim.use_project(name, scene_xml=scene_xml)

    # --- Standard Agent Harness Tools (jailed to active project) ---
    @reg.register()
    def list_files(
        subdir: Annotated[str, "Optional subdirectory relative to active project."] = "",
        include_history: Annotated[bool, "Include scene backup history files."] = False,
    ) -> str:
        """List files inside the active project directory."""
        return json.dumps({"project": ws.project_name, "files": ws.list_files(subdir, include_history)}, indent=2)

    @reg.register()
    def read_file(
        path: Annotated[str, "Relative file path inside active project (e.g. 'scene.xml', 'controller.py')."],
        start_line: Annotated[int | None, "Optional 1-indexed first line to read."] = None,
        end_line: Annotated[int | None, "Optional 1-indexed last line to read."] = None,
    ) -> str:
        """Read a text file inside the active project directory."""
        return ws.read_file(path, start_line=start_line, end_line=end_line)

    @reg.register()
    def write_file(
        path: Annotated[str, "Relative file path inside active project."],
        content: Annotated[str, "Complete file contents."],
    ) -> str:
        """Create or overwrite a file in the active project. Writing 'scene.xml' validates and live-reloads the viewer."""
        target = ws.safe_path(path)
        if target == ws.scene_path:
            return sim.reload_scene(content)
        ws.write_text(path, content)
        note = (
            " Note: active controller updated — call start_controller to hot-reload."
            if sim.active_controller_path == target
            else ""
        )
        return f"Wrote {len(content)} chars to projects/{ws.project_name}/{ws.rel(target)}.{note}"

    @reg.register()
    def edit_file(
        path: Annotated[str, "Relative file path inside active project."],
        old_text: Annotated[str, "Exact unique snippet to replace."],
        new_text: Annotated[str, "Replacement text."],
    ) -> str:
        """Apply a targeted search-and-replace edit. Editing 'scene.xml' validates and live-reloads the viewer."""
        target, updated = ws.patch_text(path, old_text, new_text)
        if target == ws.scene_path:
            return sim.reload_scene(updated)
        target.write_text(updated, encoding="utf-8")
        note = (
            " Note: active controller updated — call start_controller to hot-reload."
            if sim.active_controller_path == target
            else ""
        )
        return f"Edited projects/{ws.project_name}/{ws.rel(target)}.{note}"

    @reg.register()
    def delete_file(path: Annotated[str, "Non-core file path inside active project to remove."]) -> str:
        """Delete a file inside the active project directory."""
        rel = ws.delete_file(path)
        return f"Deleted projects/{ws.project_name}/{rel}."

    @reg.register()
    def grep_files(
        pattern: Annotated[str, "Regular expression to search for."],
        glob: Annotated[str, "Optional filename glob filter, e.g. '*.py' or '*.xml'."] = "*",
    ) -> str:
        """Search files inside the active project with a regex pattern."""
        matches = ws.grep(pattern, glob=glob)
        return "\n".join(matches) if matches else "No matches found."

    @reg.register()
    def run_shell(
        command: Annotated[str, "Shell command to execute inside the active project directory."],
        timeout_sec: Annotated[float, "Timeout in seconds (1 to 60)."] = 15.0,
    ) -> str:
        """Run a shell command inside the active project directory (python scripts, tests, checks)."""
        extra_env = {"MUJOCO_GL": sim.renderer.working_backend} if sim.renderer.working_backend else None
        return ws.run_shell(command, timeout_sec=timeout_sec, extra_env=extra_env)

    # --- Physics & Controller Debugging X-Ray Tools ---
    @reg.register()
    def inspect_model() -> str:
        """Inspect compiled masses, COMs, inertias, joint indices/axes/limits, actuator gears, max forces, and +1 ctrl sign/gain probes."""
        return sim.inspect_model()

    @reg.register()
    def inspect_controller() -> str:
        """Inspect active/paused controller status, step count, execution time (ms), internal `state` dict, current `ctrl`, and last error."""
        return json.dumps(sim.inspect_controller(), indent=2)

    @reg.register()
    def get_trace(
        last_sec: Annotated[float, "Seconds of recent live telemetry to summarize (up to ~10s)."] = 5.0,
        max_rows: Annotated[int, "Number of timeline rows in the summary table."] = 15,
        save_plot: Annotated[bool, "If True, render a PNG telemetry plot (qpos/qvel/ctrl) to renders/ and attach it."] = False,
    ) -> ToolResult:
        """Summarize what JUST happened in the live sim: joint min/max/limit-hits, actuator saturation %, contacts, controller state transitions, and timeline."""
        summary, plot_path = sim.get_trace(last_sec=last_sec, max_rows=max_rows, save_plot=save_plot)
        return ToolResult(text=summary, images=[plot_path] if plot_path else [])

    @reg.register()
    def run_rollout(
        duration_sec: Annotated[float, "Simulated seconds to run headlessly (0.1 to 30.0)."] = 5.0,
        controller_path: Annotated[str | None, "Controller script path in active project (null for open-loop)."] = "controller.py",
        function_name: Annotated[str, "Controller step callback name."] = "step",
        rate_hz: Annotated[float, "Controller rate in Hz (0 = every physics step)."] = 0.0,
        reset_noise: Annotated[float, "Symmetry-breaking initial joint noise (0.0 for exact zero reset; default 0.08)."] = 0.08,
        seed: Annotated[int | None, "Optional RNG seed for reproducible noisy resets."] = None,
        keyframe: Annotated[int | None, "Optional MJCF keyframe index to reset from."] = None,
        initial_qpos: Annotated[dict[str, float] | None, "Optional {joint_name: value} starting positions (e.g. {'pole_hinge': 3.14})."] = None,
        initial_qvel: Annotated[dict[str, float] | None, "Optional {joint_name: value} starting velocities."] = None,
        perturb_time: Annotated[float | None, "Optional sim time (s) to inject a velocity impulse."] = None,
        perturb_joint: Annotated[str | None, "Joint name to perturb at perturb_time."] = None,
        perturb_qvel: Annotated[float | None, "Velocity impulse added to perturb_joint.qvel."] = None,
        max_rows: Annotated[int, "Number of timeline rows to print."] = 15,
        save_plot: Annotated[bool, "If True, save a PNG telemetry chart to renders/ and attach it."] = False,
        save_csv: Annotated[str | None, "Optional relative CSV filename (e.g. 'rollout.csv')."] = None,
    ) -> ToolResult:
        """Run a fast isolated headless simulation (~100x real-time) with noisy resets to test & tune controllers without disturbing the live viewer."""
        summary, plot_path = sim.run_rollout(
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
            save_plot=save_plot,
            save_csv=save_csv,
        )
        return ToolResult(text=summary, images=[plot_path] if plot_path else [])

    # --- Live Controllers ---
    @reg.register()
    def start_controller(
        path: Annotated[str, "Python script path inside active project."] = "controller.py",
        function_name: Annotated[str, "Step callback name (`step(model, data, state)` or `step(model, data)`)."] = "step",
        rate_hz: Annotated[float, "Control loop rate in Hz (0 = run every physics step)."] = 0.0,
    ) -> str:
        """Dry-run (10 steps) and attach a live Python controller to drive actuators in real time."""
        return sim.start_controller(path=path, function_name=function_name, rate_hz=rate_hz)

    @reg.register()
    def stop_controller() -> str:
        """Pause the currently active live Python controller and zero actuators."""
        return sim.stop_controller()

    # --- Vision ---
    @reg.register()
    def capture_image(
        camera: Annotated[str | None, "Optional named MJCF camera."] = None,
        azimuth: Annotated[float, "Free-camera yaw in degrees."] = 135.0,
        elevation: Annotated[float, "Free-camera pitch in degrees."] = -25.0,
        distance: Annotated[float, "Free-camera distance in meters (0 = auto-frame scene)."] = 0.0,
        lookat: Annotated[list[float] | None, "Optional [x, y, z] camera target."] = None,
        width: Annotated[int, "Image width in pixels."] = 640,
        height: Annotated[int, "Image height in pixels."] = 480,
    ) -> ToolResult:
        """Render a PNG screenshot of the live simulation to renders/ and inspect it visually."""
        out_path, summary = sim.capture_image(
            camera=camera,
            azimuth=azimuth,
            elevation=elevation,
            distance=distance,
            lookat=lookat,
            width=width,
            height=height,
        )
        return ToolResult(text=summary, images=[out_path])

    # --- Live MuJoCo Simulation ---
    @reg.register()
    def get_sim_state() -> str:
        """Read project, sim time, controller status/state, recent UI events, body poses/velocities, joints, actuators, and contacts."""
        return format_sim_state(sim.get_state())

    @reg.register(batchable=True)
    def add_object(
        name: Annotated[str, "Unique body name, e.g. 'red_ball'."],
        shape: Annotated[Literal["box", "sphere", "capsule", "cylinder", "plane"], "Primitive geom shape."],
        size: Annotated[list[float], "box/plane:[hx,hy,hz]; sphere:[r]; capsule/cylinder:[r,half_len]."],
        pos: Annotated[list[float], "Spawn [x, y, z] position in meters."],
        rgba: Annotated[list[float] | None, "Optional [r, g, b, a] color in 0..1."] = None,
        mass: Annotated[float, "Mass in kg (ignored when static=True)."] = 1.0,
        static: Annotated[bool, "If True, fixed in world (no freejoint)."] = False,
    ) -> str:
        """Spawn a primitive body while keeping existing bodies and sim time intact (auto-batched per turn)."""
        return sim.add_object(name=name, shape=shape, size=size, pos=pos, rgba=rgba, mass=mass, static=static)

    @reg.register(batchable=True)
    def remove_object(name: Annotated[str, "Name of the body to remove."]) -> str:
        """Remove a named body while preserving remaining bodies and sim time (auto-batched per turn)."""
        return sim.remove_object(name)

    @reg.register()
    def apply_force(
        body_name: Annotated[str, "Target body name."],
        force: Annotated[list[float], "World-frame force [fx, fy, fz] in Newtons."],
        torque: Annotated[list[float] | None, "Optional world-frame torque [tx, ty, tz] in N*m."] = None,
        duration_sec: Annotated[float, "Duration in seconds."] = 0.25,
    ) -> str:
        """Apply a temporary world-frame force/torque wrench to a body."""
        return sim.apply_force(body_name=body_name, force=force, torque=torque, duration_sec=duration_sec)

    @reg.register()
    def set_actuator_ctrl(
        actuator_name: Annotated[str, "Named MJCF actuator."],
        value: Annotated[float, "Persistent control target written to data.ctrl."],
    ) -> str:
        """Set a persistent control value on a named MJCF actuator."""
        return sim.set_actuator_ctrl(actuator_name=actuator_name, value=value)

    @reg.register()
    def set_joint_state(
        joint_name: Annotated[str, "Named hinge or slide joint."],
        qpos: Annotated[float | None, "Joint position (rad or m)."] = None,
        qvel: Annotated[float | None, "Joint velocity (rad/s or m/s)."] = None,
    ) -> str:
        """Set position and/or velocity directly on a hinge or slide joint."""
        return sim.set_joint_state(joint_name=joint_name, qpos=qpos, qvel=qvel)

    @reg.register()
    def set_body_pose(
        body_name: Annotated[str, "Freejoint body name."],
        pos: Annotated[list[float] | None, "Optional [x, y, z] position."] = None,
        vel: Annotated[list[float] | None, "Optional [vx, vy, vz] linear velocity ([0,0,0] also zeros spin)."] = None,
        ang_vel: Annotated[list[float] | None, "Optional [wx, wy, wz] angular velocity."] = None,
    ) -> str:
        """Teleport or set linear/angular velocity on a freejoint body."""
        return sim.set_body_pose(body_name=body_name, pos=pos, vel=vel, ang_vel=ang_vel)

    @reg.register()
    def control_sim(
        action: Annotated[Literal["play", "pause", "reset"], "Playback command."],
        reset_noise: Annotated[float, "Symmetry-breaking noise applied on 'reset' (default 0.08; 0.0 for exact reset)."] = 0.08,
        seed: Annotated[int | None, "Optional RNG seed for reproducible noisy resets."] = None,
        keyframe: Annotated[int | None, "Optional MJCF keyframe index for 'reset'."] = None,
    ) -> str:
        """Play, pause, or noisy-reset the live physics simulation."""
        return sim.control(action, reset_noise=reset_noise, seed=seed, keyframe=keyframe)

    @reg.register()
    def poke_sim(
        magnitude: Annotated[float, "Velocity disturbance magnitude (0.05 to 10.0, default 1.0)."] = 1.0,
    ) -> str:
        """Inject a random velocity kick into movable joints to test controller disturbance recovery live."""
        return sim.poke(magnitude=magnitude, source="agent")

    @reg.register()
    def wait_and_observe(
        seconds: Annotated[float, "Real-time seconds to observe (0.1 to 10.0)."] = 1.5,
    ) -> str:
        """Let live physics run for N seconds and return both the trajectory summary during the wait AND the final state."""
        clamped = max(0.1, min(float(seconds), 10.0))
        t_start = sim.get_sim_time()
        sim.feed.set_status(f"OBSERVING LIVE PHYSICS ({clamped:.1f}s)...")
        time.sleep(clamped)
        trace_summary, _ = sim.get_trace(since_time=t_start, max_rows=10, save_plot=False)
        final_state = format_sim_state(sim.get_state())
        return f"{trace_summary}\n\n--- Final Snapshot ---\n{final_state}"

    return reg
