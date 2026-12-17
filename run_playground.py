from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo LLM Agent Playground")
    parser.add_argument("--project", default="default", help="Initial project subdirectory")
    parser.add_argument("--port", type=int, default=8080, help="WebViewer HTTP port")
    parser.add_argument("--model", default="qwen/qwen4-35b-a3b", help="LM Studio model ID")
    parser.add_argument("--url", default="http://host.containers.internal:1234/v1", help="LM Studio API base URL")
    parser.add_argument("--no-vision", action="store_true", help="Save PNGs without attaching to LLM messages")
    args = parser.parse_args()

    config = PlaygroundConfig(
        projects_root=Path(__file__).parent / "projects",
        default_project=args.project,
        http_port=args.port,
        lm_studio_url=args.url,
        model_id=args.model,
        vision_enabled=not args.no_vision,
    )

    workspace = ProjectWorkspace(config.projects_root, config.default_project)
    feed = AgentFeed(workspace.trace_path, project_name=workspace.project_name)
    sim = SimEngine(workspace=workspace, feed=feed)
    tools = build_tools(sim)
    usage = UsageMeter(Path(__file__).parent / "usage", workspace.project_name, config.model_id)
    agent = SimAgent(sim=sim, tools=tools, feed=feed, config=config, usage=usage)

    threading.Thread(target=_repl, args=(agent, sim), daemon=True).start()
    try:
        sim.run_viewer_loop(http_port=config.http_port)
    except KeyboardInterrupt:
        sim.stop()


if __name__ == "__main__":
    main()
