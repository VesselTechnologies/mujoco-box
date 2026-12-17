from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Annotated

from engine import hackathon as hk
from engine.agent import SimAgent
from engine.config import PlaygroundConfig
from engine.feed import AgentFeed
from engine.sim import SimEngine
from engine.tools import build_tools
from engine.usage import UsageMeter
from engine.workspace import ProjectWorkspace

HELP_TEXT = """\
Slash commands:
  /projects          List isolated projects
  /project <name>    Switch to or create project <name>
  /inspect           Print compiled model X-ray (masses, joints, actuator gears & sign probes)
  /trace [sec]       Print live telemetry trace of the last N seconds (default 5s)
  /plot [sec]        Save a telemetry PNG plot of the last N seconds into renders/
  /shot              Capture a 3D PNG frame into projects/<active>/renders/
  /ctrl toggle       Toggle the live Python controller ON/OFF
  /ctrl reload       Hot-reload the live Python controller from disk
  /ctrl stop         Pause the active live Python controller
  /reset [noise]     Noisy-reset the sim (default noise=0.08; use `/reset 0` for exact)
  /poke [mag]        Kick movable joints with a random velocity impulse (default 1.0)
  /usage             Show this project's cumulative token use (hackathon tokens_used)
  /eval [note]       Hackathon: score controller.py on the public seeds -> a frontier point
  /status            Hackathon: candidates and the current Pareto frontier
  /submit <cNNN>     Hackathon: print the piart submit command for a candidate
  /help              Show this help
  quit               Exit the playground
"""


def _handle_slash(cmd: str, sim: SimEngine, usage: UsageMeter | None = None) -> bool:
    parts = cmd.split(maxsplit=1)
    head = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if head == "/help":
        print(HELP_TEXT, flush=True)
        return True
    if head == "/usage":
        if usage is not None:
            if usage.project_name != sim.workspace.project_name:
                usage.switch_project(sim.workspace.project_name)
            print(usage.summary(), flush=True)
        return True
    if head in {"/eval", "/status", "/submit"}:
        project = sim.workspace.project_name
        try:
            if head == "/eval":
                print("Scoring controller.py on the public seeds...", flush=True)
                print(hk.describe(hk.evaluate(project, note=arg)), flush=True)
                print(hk.status(project), flush=True)
            elif head == "/status":
                print(hk.status(project), flush=True)
            else:
                print(hk.submit_command(project, arg) if arg else "Usage: /submit <cNNN>", flush=True)
        except Exception as exc:
            print(f"{head} failed: {exc}", flush=True)
        return True
    if head == "/projects":
        print(
            f"Active: {sim.workspace.project_name} | All: {sim.workspace.list_projects()}",
            flush=True,
        )
        return True
    if head == "/project":
        print(sim.use_project(arg) if arg else "Usage: /project <name>", flush=True)
        return True
    if head == "/inspect":
        print(sim.inspect_model(), flush=True)
        return True
    if head in {"/trace", "/plot"}:
        sec = float(arg) if arg else 5.0
        summary, _ = sim.get_trace(last_sec=sec, save_plot=(head == "/plot"))
        print(summary, flush=True)
        return True
    if head == "/shot":
        try:
            _, summary = sim.capture_image()
            print(summary, flush=True)
        except Exception as exc:
            print(f"Screenshot failed: {exc}", flush=True)
        return True
    if head == "/ctrl":
        sub = arg.lower()
        try:
            if sub == "stop":
                print(sim.stop_controller(source="CLI"), flush=True)
            elif sub == "toggle":
                print(sim.toggle_controller(source="CLI"), flush=True)
            elif sub == "reload":
                print(sim.reload_controller(source="CLI"), flush=True)
            else:
                print("Usage: /ctrl <toggle|reload|stop>", flush=True)
        except Exception as exc:
            print(f"Controller command failed: {exc}", flush=True)
        return True
    if head == "/reset":
        noise = float(arg) if arg else 0.08
        print(sim.control("reset", reset_noise=noise, source="CLI"), flush=True)
        return True
    if head == "/poke":
        mag = float(arg) if arg else 1.0
        print(sim.poke(magnitude=mag, source="CLI"), flush=True)
        return True
    return False


def _repl(agent: SimAgent, sim: SimEngine) -> None:
    sim.viewer_ready.wait(timeout=10.0)
    time.sleep(0.4)  # Let MuJoCo WebViewer finish printing its startup banner first
    print(f"\nActive project: projects/{sim.workspace.project_name}/", flush=True)
    print("Type a goal for the agent, /help for commands, or 'quit' to exit.", flush=True)
    while True:
        try:
            goal = input(f"\n[{sim.workspace.project_name}] Goal > ").strip()
        except (EOFError, KeyboardInterrupt):
            sim.stop()
            break

        if not goal:
            continue
        if goal.lower() in {"quit", "exit"}:
            sim.stop()
            break
        if goal.startswith("/") and _handle_slash(goal, sim, agent.usage):
            continue

        agent.run_goal(goal)


def _register_hackathon_tools(tools, sim: SimEngine) -> None:
    @tools.register()
    def evaluate_candidate(
        note: Annotated[str, "One line: what changed in controller.py since the last candidate."] = "",
    ) -> str:
        """Hackathon: score the active project's controller.py on the task's public seeds with the
        official sensor-only evaluator. Records a candidate (a point on the Pareto frontier page)
        and returns metric_1, metric_2 and the current frontier. Call after every real improvement."""
        project = sim.workspace.project_name
        row = hk.evaluate(project, note=note)
        return hk.describe(row) + "\n" + hk.status(project)

    @tools.register()
    def hackathon_status() -> str:
        """Hackathon: list scored candidates and which ones are on the Pareto frontier."""
        return hk.status(sim.workspace.project_name)


def _watch_controller(sim: SimEngine, project: str, episode_sec: float, rate_hz: float = 0.0) -> None:
    """Hackathon live view: restart the episode with the new controller whenever controller.py
    changes on disk (your coding agent saved it), and loop episodes of the task's length."""
    path = hk.PROJECTS_ROOT / project / "controller.py"
    last = None
    sim.viewer_ready.wait(timeout=30.0)
    while True:
        time.sleep(1.0)
        if sim.workspace.project_name != project:
            continue
        try:
            mtime = path.stat().st_mtime
            if mtime != last:
                last = mtime
                sim.control("reset", reset_noise=0.02, source="hackathon")
                # the task's control rate, as in the evaluator (not every physics step)
                print(sim.start_controller("controller.py", rate_hz=rate_hz, source="file-watch"), flush=True)
            elif episode_sec and sim.data.time >= episode_sec:
                sim.control("reset", reset_noise=0.02, source="hackathon")
            elif getattr(sim.task_world, "done_at", None) is not None and sim.data.time - sim.task_world.done_at > 3.0:
                sim.control("reset", reset_noise=0.0, source="hackathon")   # lap done or safety stop: next seed
        except Exception as exc:  # a half-written file: try again on the next save
            print(f"[hackathon] controller not started: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo LLM Agent Playground")
    parser.add_argument("--project", default="default", help="Initial project subdirectory")
    parser.add_argument("--port", type=int, default=8080, help="WebViewer HTTP port")
    parser.add_argument("--model", default="qwen/qwen4-35b-a3b", help="LM Studio model ID")
    parser.add_argument("--url", default="http://host.containers.internal:1234/v1", help="LM Studio API base URL")
    parser.add_argument("--no-vision", action="store_true", help="Save PNGs without attaching to LLM messages")
    parser.add_argument("--api-key", default="lm-studio", help="API key for the OpenAI-compatible endpoint")
    parser.add_argument("--hackathon", metavar="TASK_OR_KIT",
                        help="Hackathon mode: a loaded task id (kits/<id>) or a kit folder from `piart kit`")
    parser.add_argument("--frontier-port", type=int, default=8090, help="Hackathon Pareto page port")
    parser.add_argument("--team", default="", help="Your team name, for submit commands")
    args = parser.parse_args()

    brief = ""
    episode_sec = 0.0
    if args.hackathon:
        kit_arg = Path(args.hackathon)
        project = args.hackathon if (hk.KITS_ROOT / args.hackathon / "task.json").exists() \
            else hk.load_kit(kit_arg)
        args.project = project
        kit = hk.kit_for(project)
        brief = (
            "HACKATHON MODE. You are working on a scored competition task in project "
            f"'{project}' (already active: do not call use_project or rewrite scene.xml).\n"
            + hk.task_brief(kit)
            + "Workflow: inspect_model() -> write controller.py (sensor-only) -> run_rollout to debug "
            "-> evaluate_candidate(note) for an official local score -> iterate toward candidates "
            "that trade metric_1 against metric_2. The human picks which frontier point to submit."
        )
        episode_sec = float(hk.task_spec(kit).get("durationSec") or 0)

    config = PlaygroundConfig(
        projects_root=Path(__file__).parent / "projects",
        default_project=args.project,
        http_port=args.port,
        lm_studio_url=args.url,
        model_id=args.model,
        vision_enabled=not args.no_vision,
        api_key=args.api_key,
    )

    workspace = ProjectWorkspace(config.projects_root, config.default_project)
    feed = AgentFeed(workspace.trace_path, project_name=workspace.project_name)
    sim = SimEngine(workspace=workspace, feed=feed)
    tools = build_tools(sim)
    usage = UsageMeter(Path(__file__).parent / "usage", workspace.project_name, config.model_id)
    if args.hackathon:
        _register_hackathon_tools(tools, sim)
    agent = SimAgent(sim=sim, tools=tools, feed=feed, config=config, usage=usage, system_suffix=brief)

    if args.hackathon:
        from engine.frontier_server import serve

        serve(args.frontier_port, args.team, background=True)
        print(f"[hackathon] task '{args.project}': viewer http://localhost:{args.port}  "
              f"frontier http://localhost:{args.frontier_port}", flush=True)
        if (kit / "metrics.py").exists():
            sim.task_world = hk.TaskWorld(kit, log=lambda msg: print(msg, flush=True))
        threading.Thread(target=_watch_controller,
                         args=(sim, args.project, episode_sec, float(hk.task_spec(kit).get("controlHz") or 0)),
                         daemon=True, name="ctrl-watch").start()

    threading.Thread(target=_repl, args=(agent, sim), daemon=True).start()
    try:
        sim.run_viewer_loop(http_port=config.http_port)
    except KeyboardInterrupt:
        sim.stop()


if __name__ == "__main__":
    main()
