"""Physical AI Hackathon mode: task kits, scored candidates, the local Pareto frontier.

A task kit (from `piart kit`) is a folder holding task.json, scene.xml, metrics.py, examples/
and evaluator/hackathon_eval: the exact code organizers verify with. Loading one:

  * keeps a pristine copy under kits/<taskId>/ (harness root, OUTSIDE the agent's project jail,
    so neither the evaluator nor the official scene can be edited by the agent);
  * creates projects/<taskId>/ with the scene (and any mesh assets), TASK.md, a stub controller.

Every `evaluate()` snapshots projects/<taskId>/controller.py into candidates/cNNN/, scores it on
the public seeds with the kit's evaluator, and appends a row to projects/<taskId>/candidates.json:
the points the frontier page (frontier_server.py) plots. Each candidate folder is a ready
submission: result.json + controller.py + agent_trace.jsonl.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parents[1]
KITS_ROOT = HARNESS_ROOT / "kits"
PROJECTS_ROOT = HARNESS_ROOT / "projects"
USAGE_ROOT = HARNESS_ROOT / "usage"
EVAL_TIMEOUT_SEC = 900
_LOCK = threading.Lock()

STUB_CONTROLLER = '''"""Hackathon controller. Sensor-only: read data.sensor('name').data / data.sensordata / data.time,
write data.ctrl. Anything else (qpos, xpos, model.body_mass, ...) is privileged and rejected."""

import numpy as np


def init(model, data):
    return {}


def step(model, data, state):
    data.ctrl[:] = 0.0
'''


def find_task_dir(path: Path) -> Path:
    """The folder holding task.json inside a downloaded kit (vamscli may nest it)."""
    path = path.expanduser().resolve()
    if (path / "task.json").exists():
        return path
    hits = sorted(path.rglob("task.json"), key=lambda p: len(p.parts))
    hits = [h for h in hits if "evaluator" not in h.parts]
    if not hits:
        raise FileNotFoundError(f"no task.json under {path}; run `piart kit` first")
    return hits[0].parent


def task_spec(kit_dir: Path) -> dict[str, Any]:
    return json.loads((kit_dir / "task.json").read_text(encoding="utf-8"))


def directions(spec: dict[str, Any]) -> dict[str, str]:
    """metric_1 is maximised and metric_2 minimised on every event task unless task.json says
    otherwise via {"directions": {"metric_1": "max", "metric_2": "min"}}."""
    d = {"metric_1": "max", "metric_2": "min"}
    d.update(spec.get("directions", {}))
    return d


def kit_for(project: str) -> Path:
    kit = KITS_ROOT / project
    if not (kit / "task.json").exists():
        raise FileNotFoundError(
            f"project '{project}' has no task kit (kits/{project}/). "
            f"Load one: uv run hackathon.py load <kit-folder>"
        )
    return kit


def task_brief(kit_dir: Path) -> str:
    spec = task_spec(kit_dir)
    d = directions(spec)
    m = spec.get("metrics", {})
    lines = [
        f"# Task: {spec.get('name', spec['taskId'])} (`{spec['taskId']}`)",
        "",
        spec.get("description") or spec.get("note") or "",
        "",
        "## Score (two metrics; the leaderboard is a Pareto frontier over both)",
        f"- metric_1 ({d['metric_1']}imise): {m.get('metric_1', '')}",
        f"- metric_2 ({d['metric_2']}imise): {m.get('metric_2', '')}",
        f"- Episode: {spec.get('durationSec')} s at {spec.get('controlHz')} Hz control, "
        f"{len(spec.get('publicSeeds', []))} public seeds locally; organizers re-score on hidden seeds.",
        "",
        "## Rules",
        "- Edit only `controller.py` (contract: optional `init(model, data) -> state`, "
        "`step(model, data, state)` writing `data.ctrl`).",
        "- SENSOR-ONLY: read `data.sensor('name').data` / `data.sensordata` / `data.time`; "
        "write `data.ctrl` / `data.actuator('name').ctrl`. Reading qpos, xpos, body masses or any "
        "other simulator state is privileged: the evaluator flags it and organizers reject it.",
        "- `scene.xml` here is a copy for the live viewer; scoring always uses the official kit "
        "scene (kits/<taskId>/scene.xml), so editing it changes nothing on the leaderboard.",
        "- Score every serious attempt: `uv run hackathon.py eval --note \"what changed\"` "
        "(or the `evaluate_candidate` tool). Each one becomes a point on http://localhost:8090.",
        "- Aim for several candidates that trade metric_1 against metric_2, not one.",
    ]
    sensors = _sensor_list(kit_dir)
    if sensors:
        lines += ["", "## Sensors and actuators in the official scene", *sensors]
    return "\n".join(lines) + "\n"


def _sensor_list(kit_dir: Path) -> list[str]:
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(kit_dir / task_spec(kit_dir).get("scene", "scene.xml")))
    except Exception:
        return []
    out = []
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or f"sensor{i}"
        out.append(f"- sensor `{name}`: dim {int(model.sensor_dim[i])}, sensordata[{int(model.sensor_adr[i])}:]")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator{i}"
        lo, hi = model.actuator_ctrlrange[i]
        out.append(f"- actuator `{name}` (ctrl[{i}]): range [{lo:g}, {hi:g}]")
    return out


def load_kit(kit_path: Path, project: str | None = None) -> str:
    """Install a kit; returns the project name (the task id unless overridden)."""
    src = find_task_dir(kit_path)
    spec = task_spec(src)
    name = project or spec["taskId"]
    kit = KITS_ROOT / name
    if kit.exists():
        shutil.rmtree(kit)
    shutil.copytree(src, kit, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if not (kit / "evaluator" / "hackathon_eval").exists():
        raise FileNotFoundError(f"kit {src} has no evaluator/hackathon_eval; re-download it with `piart kit`")

    proj = PROJECTS_ROOT / name
    proj.mkdir(parents=True, exist_ok=True)
    for item in kit.iterdir():
        if item.name in {"evaluator", "task.json", "result.schema.json"}:
            continue
        dest = proj / item.name
        if item.is_dir():
            if not dest.exists():
                shutil.copytree(item, dest)
        elif item.name != "controller.py":
            shutil.copy2(item, dest)
    scene = spec.get("scene", "scene.xml")
    if scene != "scene.xml":
        shutil.copy2(kit / scene, proj / "scene.xml")
    (proj / "TASK.md").write_text(task_brief(kit), encoding="utf-8")
    if not (proj / "controller.py").exists():
        (proj / "controller.py").write_text(STUB_CONTROLLER, encoding="utf-8")
    for sub in ("history", "renders", "candidates"):
        (proj / sub).mkdir(exist_ok=True)
    return name


def load_candidates(project: str) -> list[dict[str, Any]]:
    path = PROJECTS_ROOT / project / "candidates.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save_candidates(project: str, rows: list[dict[str, Any]]) -> None:
    path = PROJECTS_ROOT / project / "candidates.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def pareto_ids(rows: list[dict[str, Any]], dirs: dict[str, str]) -> set[str]:
    """Ids of non-dominated, valid candidates."""
    def better_eq(a: float, b: float, d: str) -> bool:
        return a >= b if d == "max" else a <= b

    def strictly(a: float, b: float, d: str) -> bool:
        return a > b if d == "max" else a < b

    ok = [r for r in rows if r.get("valid") and r.get("metric_1") is not None]
    front = set()
    for r in ok:
        dominated = False
        for o in ok:
            if o is r:
                continue
            if (better_eq(o["metric_1"], r["metric_1"], dirs["metric_1"])
                    and better_eq(o["metric_2"], r["metric_2"], dirs["metric_2"])
                    and (strictly(o["metric_1"], r["metric_1"], dirs["metric_1"])
                         or strictly(o["metric_2"], r["metric_2"], dirs["metric_2"]))):
                dominated = True
                break
        if not dominated:
            front.add(r["id"])
    return front


def _trace(project: str, kind: str, text: str) -> None:
    path = PROJECTS_ROOT / project / "agent_trace.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "kind": kind, "text": text}) + "\n")


def evaluate(project: str, note: str = "", tokens: int | None = None,
             controller: str = "controller.py") -> dict[str, Any]:
    """Score the project's controller on the kit's public seeds; record and return the row."""
    kit = kit_for(project)
    proj = PROJECTS_ROOT / project
    src = (proj / controller).resolve()
    if not src.is_relative_to(proj.resolve()) or not src.exists():
        raise FileNotFoundError(f"{controller} not found in projects/{project}/")

    with _LOCK:
        rows = load_candidates(project)
        cid = f"c{len(rows) + 1:03d}"
        cdir = proj / "candidates" / cid
        cdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, cdir / "controller.py")

    usage = USAGE_ROOT / f"{project}.json"
    cmd = [sys.executable, "-m", "hackathon_eval", "run", "--task", str(kit),
           "--controller", str(cdir / "controller.py"), "--harness-dir", str(HARNESS_ROOT),
           "--out", str(cdir / "result.json")]
    if usage.exists():
        cmd += ["--usage", str(usage)]
    if tokens is not None:
        cmd += ["--tokens", str(int(tokens))]
    env = dict(os.environ, PYTHONPATH=str(kit / "evaluator") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=EVAL_TIMEOUT_SEC)
        log, code = (p.stderr or "") + (p.stdout or ""), p.returncode
    except subprocess.TimeoutExpired:
        log, code = f"evaluation exceeded {EVAL_TIMEOUT_SEC}s", -1
    (cdir / "eval.log").write_text(log, encoding="utf-8")

    result: dict[str, Any] = {}
    if (cdir / "result.json").exists():
        result = json.loads((cdir / "result.json").read_text(encoding="utf-8"))
        if note:  # the note becomes the leaderboard hover tagline when this candidate is submitted
            result["approach"] = " ".join(note.split())[:200]
            (cdir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    privileged = code == 2
    summary = _summary_from_log(log)
    row = {
        "id": cid,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "metric_1": result.get("metric_1"),
        "metric_2": result.get("metric_2"),
        "tokens_used": result.get("tokens_used", 0),
        "model": result.get("model", ""),
        "privileged": privileged,
        "failed_episodes": summary.get("failed_episodes"),
        "episodes": summary.get("episodes"),
        "valid": bool(result) and not privileged,
        "error": "" if result else log.strip().splitlines()[-1:] or ["evaluation failed"],
        "dir": str(cdir.relative_to(HARNESS_ROOT)),
    }
    if isinstance(row["error"], list):
        row["error"] = row["error"][0] if row["error"] else ""
    _trace(project, "EVAL", f"{cid} m1={row['metric_1']} m2={row['metric_2']} "
                            f"tokens={row['tokens_used']} privileged={privileged} note={note}")
    trace = proj / "agent_trace.jsonl"
    if trace.exists():
        shutil.copy2(trace, cdir / "agent_trace.jsonl")
    with _LOCK:
        rows = load_candidates(project)
        rows.append(row)
        _save_candidates(project, rows)
    return row


def _summary_from_log(log: str) -> dict[str, Any]:
    """hackathon_eval prints its summary JSON to stderr before the 'wrote' line."""
    start = log.find("{")
    if start < 0:
        return {}
    depth = 0
    for i, ch in enumerate(log[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            try:
                return json.loads(log[start:i + 1])
            except json.JSONDecodeError:
                return {}
    return {}


def describe(row: dict[str, Any]) -> str:
    if not row.get("valid"):
        why = "PRIVILEGED STATE READ (would be rejected)" if row.get("privileged") else row.get("error")
        return f"{row['id']}: invalid: {why}"
    return (f"{row['id']}: metric_1={row['metric_1']} metric_2={row['metric_2']} "
            f"tokens={row['tokens_used']} failed={row.get('failed_episodes')}/{row.get('episodes')}")


def submit_command(project: str, cid: str, team: str = "") -> str:
    """`piart submit` detects your team when you belong to exactly one; --team only if given."""
    cdir = PROJECTS_ROOT / project / "candidates" / cid
    if not (cdir / "result.json").exists():
        raise FileNotFoundError(f"no scored candidate {cid} in projects/{project}/candidates/")
    rel = cdir.relative_to(HARNESS_ROOT)
    team_opt = f"--team {team} " if team and not team.startswith("<") else ""
    return (f"piart submit {team_opt}--result {rel}/result.json "
            f"--file {rel}/controller.py --file {rel}/agent_trace.jsonl")


def status(project: str) -> str:
    kit = kit_for(project)
    rows = load_candidates(project)
    front = pareto_ids(rows, directions(task_spec(kit)))
    out = [f"projects/{project}: {len(rows)} candidates, frontier = {sorted(front) or 'none yet'}"]
    out += [("* " if r["id"] in front else "  ") + describe(r) for r in rows[-15:]]
    return "\n".join(out)


class TaskWorld:
    """Runs a task kit's world script in the live viewer: metrics.reset/begin on every reset (a new
    seed each episode), metrics.observe every physics step (moving people, doors, safety stops),
    and announces the episode result. The evaluator does the same, so the viewer shows what scores."""

    def __init__(self, kit_dir: Path, log=print):
        import importlib.util

        spec = importlib.util.spec_from_file_location(f"task_metrics_{kit_dir.name}", kit_dir / "metrics.py")
        self.metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.metrics)
        self.seed, self.ctx, self.done_at, self.log = 0, None, None, log

    def on_reset(self, model, data) -> None:
        import mujoco
        import numpy as np

        self.seed += 1
        mujoco.mj_resetData(model, data)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        self.metrics.reset(model, data, np.random.default_rng(self.seed))
        mujoco.mj_forward(model, data)
        self.ctx, self.done_at = self.metrics.begin(model, data), None

    def on_step(self, model, data) -> None:
        if self.ctx is None or self.done_at is not None:
            return
        self.metrics.observe(model, data, self.ctx)
        done = getattr(self.metrics, "done", None)
        if done is not None and done(self.ctx):
            self.done_at = float(data.time)
            m = self.metrics.finish(model, data, self.ctx)
            why = self.ctx.get("stopped") if isinstance(self.ctx, dict) else None
            self.log(f"[hackathon] episode seed {self.seed}: metric_1={m['metric_1']:.1f} "
                     f"metric_2={m['metric_2']:.2f}" + (f"  ({why})" if why else ""))
