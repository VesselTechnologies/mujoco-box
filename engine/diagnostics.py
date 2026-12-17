from __future__ import annotations

import csv
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from engine.controller import LiveController, sanitize_state
from engine.renderer import write_png_rgb

JOINT_TYPES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}

def reset_with_noise(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    rng: np.random.Generator,
    qpos_noise: float = 0.08,
    min_hinge_tilt: float = 0.03,
    qvel_noise: float = 0.05,
    keyframe: int | None = None,
) -> None:
    """Reset to keyframe (if present) or qpos0, then add joint-safe symmetry-breaking noise."""
    nkey = int(getattr(model, "nkey", 0))
    if keyframe is not None and 0 <= keyframe < nkey:
        mujoco.mj_resetDataKeyframe(model, data, keyframe)
    elif nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)

    qpos_noise = max(0.0, float(qpos_noise))
    qvel_noise = max(0.0, float(qvel_noise))
    if qpos_noise <= 0.0 and qvel_noise <= 0.0:
        mujoco.mj_forward(model, data)
        return

    hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
    slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)
    free_t = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_t = int(mujoco.mjtJoint.mjJNT_BALL)

    for jid in range(model.njnt):
        jtype = int(model.jnt_type[jid])
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])

        if jtype == hinge_t:
            if qpos_noise > 0.0:
                lo_mag = min(float(min_hinge_tilt), qpos_noise)
                mag = float(rng.uniform(lo_mag, qpos_noise))
                delta = mag * float(rng.choice([-1.0, 1.0]))
                q = float(data.qpos[qadr]) + delta
                if bool(model.jnt_limited[jid]):
                    jlo, jhi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
                    q = max(jlo, min(jhi, q))
                data.qpos[qadr] = q
            if qvel_noise > 0.0:
                data.qvel[dadr] += float(rng.uniform(-qvel_noise, qvel_noise))

        elif jtype == slide_t:
            if qpos_noise > 0.0:
                scale = qpos_noise
                if bool(model.jnt_limited[jid]):
                    jlo, jhi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
                    scale = min(scale, 0.1 * (jhi - jlo))
                    q = float(data.qpos[qadr]) + float(rng.uniform(-scale, scale))
                    data.qpos[qadr] = max(jlo, min(jhi, q))
                else:
                    data.qpos[qadr] += float(rng.uniform(-scale, scale))
            if qvel_noise > 0.0:
                data.qvel[dadr] += float(rng.uniform(-qvel_noise, qvel_noise))

        elif jtype == free_t:
            # Perturb XY only so bodies resting on a floor don't spawn intersecting the plane
            if qpos_noise > 0.0:
                data.qpos[qadr : qadr + 2] += rng.uniform(-qpos_noise, qpos_noise, size=2)
            if qvel_noise > 0.0:
                data.qvel[dadr : dadr + 6] += rng.uniform(-qvel_noise, qvel_noise, size=6)

        elif jtype == ball_t:
            if qpos_noise > 0.0:
                w = rng.uniform(-qpos_noise, qpos_noise, size=3)
                mujoco.mj_quatIntegrate(data.qpos[qadr : qadr + 4], w, 1.0)
            if qvel_noise > 0.0:
                data.qvel[dadr : dadr + 3] += rng.uniform(-qvel_noise, qvel_noise, size=3)

    mujoco.mj_forward(model, data)



@dataclass(frozen=True)
class TelemetrySample:
    t: float
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    contacts: tuple[str, ...] = ()
    ctrl_state: dict[str, Any] = field(default_factory=dict)


class TelemetryRingBuffer:
    """Rolling ~10-second live telemetry buffer sampled at ~60 Hz on the physics thread."""

    def __init__(self, maxlen: int = 600):
        self._buf: deque[TelemetrySample] = deque(maxlen=maxlen)

    def clear(self) -> None:
        self._buf.clear()

    def record(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ctrl_state: dict[str, Any] | None = None,
    ) -> None:
        contacts = tuple(
            sorted(
                {
                    f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom1) or f'g{data.contact[i].geom1}'}"
                    f"<->"
                    f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom2) or f'g{data.contact[i].geom2}'}"
                    for i in range(min(int(data.ncon), 12))
                }
            )
        )
        self._buf.append(
            TelemetrySample(
                t=float(data.time),
                qpos=np.array(data.qpos, dtype=np.float64, copy=True),
                qvel=np.array(data.qvel, dtype=np.float64, copy=True),
                ctrl=np.array(data.ctrl, dtype=np.float64, copy=True),
                contacts=contacts,
                ctrl_state=dict(ctrl_state) if ctrl_state else {},
            )
        )

    def recent(self, last_sec: float = 5.0) -> list[TelemetrySample]:
        if not self._buf:
            return []
        cutoff = self._buf[-1].t - max(0.05, float(last_sec))
        return [s for s in self._buf if s.t >= cutoff - 1e-9]

    def since(self, start_time: float) -> list[TelemetrySample]:
        return [s for s in self._buf if s.t >= start_time - 1e-9]


def _scalar_joints(model: mujoco.MjModel) -> list[tuple[int, str, str, int, int]]:
    """Return (jid, name, type_str, qpos_adr, dof_adr) for all 1-DOF hinge/slide joints."""
    out = []
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
    for jid in range(model.njnt):
        jt = int(model.jnt_type[jid])
        if jt in (hinge, slide):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
            out.append((jid, name, JOINT_TYPES[jt], int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])))
    return out


def _actuator_names(model: mujoco.MjModel) -> list[str]:
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"a{a}"
        for a in range(model.nu)
    ]


def summarize_trace(
    model: mujoco.MjModel,
    samples: list[TelemetrySample],
    *,
    title: str = "Trace",
    max_rows: int = 15,
    note: str = "",
) -> str:
    """Turn a list of TelemetrySamples into a compact diagnostic report for an LLM."""
    if not samples:
        return f"{title}: (no telemetry samples recorded yet)"

    t0, t1 = samples[0].t, samples[-1].t
    lines = [f"=== {title}: t={t0:.3f}s -> {t1:.3f}s ({len(samples)} samples) ==="]
    if note:
        lines.append(note)

    joints = _scalar_joints(model)
    act_names = _actuator_names(model)

    # 1. Per-joint range, peak velocity, and limit-hit detection
    if joints:
        lines.append("Joint Stats:")
        for jid, jname, jtype, qadr, dadr in joints:
            qs = np.array([s.qpos[qadr] for s in samples])
            qds = np.array([s.qvel[dadr] for s in samples])
            limit_flag = ""
            if bool(model.jnt_limited[jid]):
                lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
                tol = max(1e-2, 0.01 * (hi - lo))
                hit_idx = [i for i, q in enumerate(qs) if q <= lo + tol or q >= hi - tol]
                if hit_idx:
                    limit_flag = f"  [LIMIT HIT {len(hit_idx)}/{len(qs)} samples, first at t={samples[hit_idx[0]].t:.2f}s, range=[{lo:g},{hi:g}]]"
            lines.append(
                f"  - {jname} ({jtype}): start={qs[0]:.3f} min={qs.min():.3f} max={qs.max():.3f} "
                f"end={qs[-1]:.3f} | peak|qd|={np.max(np.abs(qds)):.3f}{limit_flag}"
            )

    # 2. Per-actuator range, saturation %, and estimated force
    if act_names:
        lines.append("Actuator Stats:")
        for aid, aname in enumerate(act_names):
            cs = np.array([s.ctrl[aid] for s in samples])
            gear = float(model.actuator_gear[aid][0])
            sat_flag = ""
            if bool(model.actuator_ctrllimited[aid]):
                lo, hi = float(model.actuator_ctrlrange[aid][0]), float(model.actuator_ctrlrange[aid][1])
                tol = max(1e-3, 0.01 * (hi - lo))
                sat = int(np.sum((cs <= lo + tol) | (cs >= hi - tol)))
                if sat > 0:
                    sat_flag = f"  [SATURATED {100.0 * sat / len(cs):.0f}% of samples]"
            peak_force = abs(gear) * float(np.max(np.abs(cs)))
            lines.append(
                f"  - {aname}: min={cs.min():.2f} max={cs.max():.2f} end={cs[-1]:.2f} "
                f"(gear={gear:g}, peak_force={peak_force:.1f}N){sat_flag}"
            )

    # 3. Contact timeline
    contact_times: dict[str, list[float]] = {}
    for s in samples:
        for pair in s.contacts:
            contact_times.setdefault(pair, []).append(s.t)
    if contact_times:
        c_parts = [
            f"{pair} (first t={ts[0]:.2f}s, {len(ts)}/{len(samples)} samples)"
            for pair, ts in sorted(contact_times.items())
        ]
        lines.append("Contacts: " + "; ".join(c_parts))

    # 4. Controller internal state transitions
    state_transitions: list[str] = []
    prev_state: dict[str, Any] | None = None
    for s in samples:
        if not s.ctrl_state:
            continue
        if prev_state is None:
            state_transitions.append(f"t={s.t:.2f}s init={s.ctrl_state}")
            prev_state = s.ctrl_state
        else:
            changed = {k: v for k, v in s.ctrl_state.items() if prev_state.get(k) != v}
            # Only log discrete/meaningful changes (e.g. strings/bools) to avoid numeric spam
            discrete = {k: v for k, v in changed.items() if isinstance(v, (str, bool))}
            if discrete:
                state_transitions.append(f"t={s.t:.2f}s {discrete}")
            prev_state = s.ctrl_state
    if state_transitions:
        lines.append("Controller State Transitions: " + " | ".join(state_transitions[:8]))
    if samples[-1].ctrl_state:
        lines.append(f"Final Controller State: {samples[-1].ctrl_state}")

    # 5. Evenly spaced time-series table
    n = len(samples)
    k = max(2, min(int(max_rows), n))
    idxs = sorted(set(np.linspace(0, n - 1, k, dtype=int).tolist()))
    header_cols = ["t"]
    for _, jname, _, _, _ in joints:
        header_cols.append(f"{jname}(q,qd)")
    for aname in act_names:
        header_cols.append(aname)
    has_state = any(bool(s.ctrl_state) for s in samples)
    if has_state:
        header_cols.append("state")
    lines.append("Timeline: " + " | ".join(header_cols))

    for idx in idxs:
        s = samples[idx]
        row = [f"{s.t:5.2f}s"]
        for _, _, _, qadr, dadr in joints:
            row.append(f"({s.qpos[qadr]:+.3f},{s.qvel[dadr]:+.2f})")
        for aid in range(len(act_names)):
            row.append(f"{s.ctrl[aid]:+.2f}")
        if has_state:
            compact = ",".join(f"{k}={v}" for k, v in list(s.ctrl_state.items())[:3])
            row.append(compact or "-")
        lines.append("  " + " | ".join(row))

    return "\n".join(lines)


def inspect_model_physics(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Return compiled masses, COMs, joint axes/limits, actuator gears, and sign-effect probes."""
    lines = [
        "=== Compiled Model X-Ray ===",
        f"dt={model.opt.timestep}s  gravity={[round(float(x), 3) for x in model.opt.gravity]}  "
        f"nq={model.nq} nv={model.nv} nu={model.nu} neq={model.neq}",
    ]

    # Bodies
    lines.append("Bodies:")
    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        mass = round(float(model.body_mass[bid]), 4)
        inertia = [round(float(x), 5) for x in model.body_inertia[bid]]
        ipos = [round(float(x), 3) for x in model.body_ipos[bid]]
        xpos = [round(float(x), 3) for x in data.xpos[bid]]
        lines.append(f"  - {bname}: mass={mass}kg inertia={inertia} local_com={ipos} world_pos={xpos}")

    # Joints + positive-angle COM direction probe
    lines.append("Joints (qpos / qvel indices & conventions):")
    scratch = mujoco.MjData(model)
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        jt = int(model.jnt_type[jid])
        jtype = JOINT_TYPES.get(jt, str(jt))
        qadr, dadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
        axis = [round(float(x), 2) for x in model.jnt_axis[jid]]
        rng = (
            f"[{model.jnt_range[jid][0]:g}, {model.jnt_range[jid][1]:g}]"
            if bool(model.jnt_limited[jid])
            else "unlimited"
        )
        damp = round(float(model.dof_damping[dadr]), 5) if dadr < model.nv else 0.0
        stiff_arr = getattr(model, "jnt_stiffness", None)
        stiff = round(float(stiff_arr[jid]), 5) if stiff_arr is not None else 0.0
        stiff_flag = f" stiffness={stiff} [PASSIVE SPRING]" if stiff > 0.0 else " stiffness=0"

        dir_hint = ""
        if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            bid = int(model.jnt_bodyid[jid])
            scratch.qpos[:] = data.qpos
            scratch.qvel[:] = 0.0
            mujoco.mj_forward(model, scratch)
            p0 = scratch.xipos[bid].copy()
            scratch.qpos[qadr] = float(data.qpos[qadr]) + 0.1
            mujoco.mj_forward(model, scratch)
            dp = scratch.xipos[bid] - p0
            dir_hint = f" | +0.1 moves COM by {[round(float(x), 4) for x in dp]}"
        lines.append(
            f"  - {jname} ({jtype}): qpos[{qadr}] qvel[{dadr}] axis={axis} range={rng} damping={damp}{stiff_flag}{dir_hint}"
        )

    # Actuators + unit-ctrl finite-difference sign & gain probe
    if model.nu > 0:
        lines.append("Actuators (gear, max force, and +1.0 ctrl acceleration probe at current pose):")
        joints = _scalar_joints(model)
        scratch.qpos[:] = data.qpos
        scratch.qvel[:] = 0.0
        scratch.ctrl[:] = 0.0
        mujoco.mj_forward(model, scratch)
        qacc0 = scratch.qacc.copy()

        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}"
            gear = float(model.actuator_gear[aid][0])
            limited = bool(model.actuator_ctrllimited[aid])
            lo, hi = (
                (float(model.actuator_ctrlrange[aid][0]), float(model.actuator_ctrlrange[aid][1]))
                if limited
                else (-float("inf"), float("inf"))
            )
            rng_str = f"[{lo:g}, {hi:g}]" if limited else "unlimited"
            max_f = (
                f"max_force=+/-{abs(gear) * max(abs(lo), abs(hi)):.1f}N"
                if limited
                else "unlimited"
            )

            probe_val = 1.0
            if limited:
                probe_val = min(1.0, hi) if hi > 0 else max(-1.0, lo)
            scratch.qpos[:] = data.qpos
            scratch.qvel[:] = 0.0
            scratch.ctrl[:] = 0.0
            scratch.ctrl[aid] = probe_val
            mujoco.mj_forward(model, scratch)
            dqacc = (scratch.qacc - qacc0) / (probe_val if abs(probe_val) > 1e-9 else 1.0)
            eff = ", ".join(
                f"{jname}:{dqacc[dadr]:+.2f}" for _, jname, _, _, dadr in joints
            )
            lines.append(
                f"  - ctrl[{aid}] '{aname}': gear={gear:g} range={rng_str} ({max_f}) | +1 ctrl -> qacc({eff})"
            )

    return "\n".join(lines)


def _render_numpy_plot(
    times: np.ndarray,
    panels: list[tuple[str, list[tuple[str, np.ndarray]]]],
    out_path: Path,
    width: int = 800,
    height: int = 540,
) -> None:
    """Zero-dependency fallback multi-panel line plot using numpy + write_png_rgb."""
    img = np.full((height, width, 3), 248, dtype=np.uint8)
    palette = [
        (31, 119, 180),
        (214, 39, 40),
        (44, 160, 44),
        (148, 103, 189),
        (255, 127, 14),
    ]
    n_panels = max(1, len(panels))
    pad_x, pad_y = 48, 22
    panel_h = (height - pad_y * (n_panels + 1)) // n_panels
    t_min, t_max = float(times[0]), float(times[-1])
    t_span = max(1e-6, t_max - t_min)

    for p_idx, (_, series_list) in enumerate(panels):
        y0 = pad_y + p_idx * (panel_h + pad_y)
        y1 = y0 + panel_h
        x0, x1 = pad_x, width - 20
        img[y0:y1, x0:x1] = 255
        # Border
        img[y0, x0:x1] = 180
        img[y1 - 1, x0:x1] = 180
        img[y0:y1, x0] = 180
        img[y0:y1, x1 - 1] = 180

        all_vals = np.concatenate([vals for _, vals in series_list]) if series_list else np.array([0.0])
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        if abs(vmax - vmin) < 1e-6:
            vmin -= 1.0
            vmax += 1.0
        margin = 0.08 * (vmax - vmin)
        vmin -= margin
        vmax += margin

        # Zero line
        if vmin < 0.0 < vmax:
            zy = int(round(y1 - 1 - ((0.0 - vmin) / (vmax - vmin)) * (panel_h - 2)))
            img[max(y0, min(y1 - 1, zy)), x0:x1] = 220

        for s_idx, (_, vals) in enumerate(series_list):
            color = palette[s_idx % len(palette)]
            xs = np.round(x0 + ((times - t_min) / t_span) * (x1 - x0 - 1)).astype(int)
            ys = np.round(y1 - 1 - ((vals - vmin) / (vmax - vmin)) * (panel_h - 2)).astype(int)
            ys = np.clip(ys, y0 + 1, y1 - 2)
            for i in range(len(xs) - 1):
                steps = max(abs(xs[i + 1] - xs[i]), abs(ys[i + 1] - ys[i]), 1)
                lx = np.round(np.linspace(xs[i], xs[i + 1], steps + 1)).astype(int)
                ly = np.round(np.linspace(ys[i], ys[i + 1], steps + 1)).astype(int)
                img[ly, lx] = color
                img[np.clip(ly + 1, y0 + 1, y1 - 2), lx] = color

    write_png_rgb(out_path, img)


def render_trace_plot(
    model: mujoco.MjModel,
    samples: list[TelemetrySample],
    out_path: Path,
    title: str = "Simulation Telemetry",
) -> Path:
    """Plot qpos, qvel, and actuator ctrl over time to a PNG (matplotlib with numpy fallback)."""
    if len(samples) < 2:
        raise ValueError("Need at least 2 telemetry samples to plot.")

    times = np.array([s.t for s in samples])
    joints = _scalar_joints(model)
    act_names = _actuator_names(model)

    panels: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    if joints:
        panels.append(("Joint Positions (qpos)", [(n, np.array([s.qpos[q] for s in samples])) for _, n, _, q, _ in joints]))
        panels.append(("Joint Velocities (qvel)", [(n, np.array([s.qvel[d] for s in samples])) for _, n, _, _, d in joints]))
    if act_names:
        panels.append(("Actuator Control (ctrl)", [(n, np.array([s.ctrl[i] for s in samples])) for i, n in enumerate(act_names)]))
    if not panels:
        raise ValueError("Model has no 1-DOF joints or actuators to plot.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.4 * len(panels)), sharex=True)
        if len(panels) == 1:
            axes = [axes]
        for ax, (ylabel, series_list) in zip(axes, panels):
            for label, vals in series_list:
                ax.plot(times, vals, label=label, linewidth=1.6)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.35)
            ax.legend(loc="upper right", fontsize=8)
        axes[0].set_title(title)
        axes[-1].set_xlabel("Simulation Time (s)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=110)
        plt.close(fig)
    except Exception:
        _render_numpy_plot(times, panels, out_path)

    return out_path


def run_headless_rollout(
    scene_path: Path,
    project_dir: Path,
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
    sample_hz: float = 25.0,
    max_rows: int = 15,
    plot_path: Path | None = None,
    csv_path: Path | None = None,
) -> tuple[str, Path | None]:
    """Run a fast headless closed-loop rollout on a fresh MjModel without disturbing the live viewer."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    used_seed = int(seed) if seed is not None else int(np.random.SeedSequence().entropy % 1_000_000)
    rng = np.random.default_rng(used_seed)
    reset_with_noise(
        model,
        data,
        rng=rng,
        qpos_noise=float(reset_noise),
        qvel_noise=0.6 * float(reset_noise),
        keyframe=keyframe,
    )

    def _set_by_joint(mapping: dict[str, float] | None, is_vel: bool) -> None:
        if not mapping:
            return
        for jname, val in mapping.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Unknown joint '{jname}' in initial_{'qvel' if is_vel else 'qpos'}.")
            adr = int(model.jnt_dofadr[jid] if is_vel else model.jnt_qposadr[jid])
            if is_vel:
                data.qvel[adr] = float(val)
            else:
                data.qpos[adr] = float(val)

    _set_by_joint(initial_qpos, is_vel=False)
    _set_by_joint(initial_qvel, is_vel=True)
    mujoco.mj_forward(model, data)

    ctrl: LiveController | None = None
    if controller_path:
        cpath = (project_dir / controller_path).resolve()
        if not cpath.is_relative_to(project_dir.resolve()):
            raise PermissionError(f"Controller path '{controller_path}' escapes active project.")
        if not cpath.exists():
            raise FileNotFoundError(f"Controller '{controller_path}' not found.")
        ctrl = LiveController(cpath, project_dir, function_name=function_name, rate_hz=rate_hz)
        ctrl.attach(model, data)

    perturb_dof = -1
    if perturb_joint is not None:
        pjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, perturb_joint)
        if pjid < 0:
            raise ValueError(f"Unknown perturb_joint '{perturb_joint}'.")
        perturb_dof = int(model.jnt_dofadr[pjid])
    perturbed = False

    dur = max(0.1, min(float(duration_sec), 30.0))
    dt = float(model.opt.timestep)
    total_steps = max(1, int(round(dur / dt)))
    sample_stride = max(1, int(round((1.0 / max(1.0, float(sample_hz))) / dt)))

    samples: list[TelemetrySample] = []
    crash_note = ""

    def _snap() -> TelemetrySample:
        contacts = tuple(
            sorted(
                {
                    f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom1) or f'g{data.contact[i].geom1}'}"
                    f"<->"
                    f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom2) or f'g{data.contact[i].geom2}'}"
                    for i in range(min(int(data.ncon), 12))
                }
            )
        )
        return TelemetrySample(
            t=float(data.time),
            qpos=np.array(data.qpos, dtype=np.float64, copy=True),
            qvel=np.array(data.qvel, dtype=np.float64, copy=True),
            ctrl=np.array(data.ctrl, dtype=np.float64, copy=True),
            contacts=contacts,
            ctrl_state=ctrl.state_snapshot() if ctrl else {},
        )

    samples.append(_snap())

    for step_idx in range(1, total_steps + 1):
        if (
            not perturbed
            and perturb_time is not None
            and perturb_dof >= 0
            and perturb_qvel is not None
            and float(data.time) >= float(perturb_time)
        ):
            data.qvel[perturb_dof] += float(perturb_qvel)
            perturbed = True

        if ctrl is not None:
            try:
                ctrl.tick(model, data)
            except Exception:
                crash_note = (
                    f"CRASH at t={data.time:.3f}s (step {step_idx}):\n"
                    + traceback.format_exc(limit=4).strip()
                )
                samples.append(_snap())
                break

        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            crash_note = f"PHYSICS DIVERGED (NaN/Inf) at t={data.time:.3f}s (step {step_idx})."
            samples.append(_snap())
            break

        if step_idx % sample_stride == 0 or step_idx == total_steps:
            samples.append(_snap())

    saved_plot: Path | None = None
    extra_notes: list[str] = [f"Init: reset_noise={reset_noise:g} seed={used_seed}"]
    if crash_note:
        extra_notes.append(crash_note)
    if perturbed:
        extra_notes.append(f"Applied perturbation: {perturb_joint}.qvel += {perturb_qvel} at t={perturb_time}s")

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        joints = _scalar_joints(model)
        acts = _actuator_names(model)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            hdr = ["t"]
            for _, jn, _, _, _ in joints:
                hdr.extend([f"{jn}_qpos", f"{jn}_qvel"])
            hdr.extend([f"{an}_ctrl" for an in acts])
            writer.writerow(hdr)
            for s in samples:
                row = [f"{s.t:.4f}"]
                for _, _, _, qadr, dadr in joints:
                    row.extend([f"{s.qpos[qadr]:.6f}", f"{s.qvel[dadr]:.6f}"])
                for aid in range(len(acts)):
                    row.append(f"{s.ctrl[aid]:.6f}")
                writer.writerow(row)
        extra_notes.append(f"Saved CSV -> {csv_path.relative_to(project_dir)}")

    if plot_path is not None and len(samples) >= 2:
        saved_plot = render_trace_plot(
            model,
            samples,
            plot_path,
            title=f"Headless Rollout ({ctrl.label if ctrl else 'open-loop'})",
        )
        extra_notes.append(f"Saved telemetry plot -> {saved_plot.relative_to(project_dir)}")

    summary = summarize_trace(
        model,
        samples,
        title=f"Headless Rollout ({ctrl.label if ctrl else 'open-loop'})",
        max_rows=max_rows,
        note="\n".join(extra_notes),
    )
    return summary, saved_plot
