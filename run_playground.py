from __future__ import annotations

import threading
from pathlib import Path

from engine.agent import SimAgent
from engine.sim_world import AgentFeed, SimWorld

WORKSPACE_DIR = Path(__file__).parent / "workspace"
HTTP_PORT = 8080
LM_STUDIO_URL = "http://host.containers.internal:1234/v1"
MODEL_ID = "qwen/qwen4-35b-a3b"


def interactive_agent_loop(agent: SimAgent, sim: SimWorld) -> None:
    print("Type a goal for the agent (or 'quit' to exit).")
    while True:
        try:
            goal = input("\nGoal > ").strip()
        except (EOFError, KeyboardInterrupt):
            sim.stop()
            break

        if not goal:
            continue
        if goal.lower() in {"quit", "exit"}:
            sim.stop()
            break

        agent.run_goal(goal)


if __name__ == "__main__":
    feed = AgentFeed(WORKSPACE_DIR / "agent_trace.jsonl")
    sim = SimWorld(WORKSPACE_DIR, feed)
    agent = SimAgent(
        sim=sim,
        feed=feed,
        base_url=LM_STUDIO_URL,
        model_id=MODEL_ID,
    )

    worker = threading.Thread(
        target=interactive_agent_loop,
        args=(agent, sim),
        daemon=True,
    )
    worker.start()

    try:
        sim.run_viewer_loop(http_port=HTTP_PORT)
    except KeyboardInterrupt:
        sim.stop()
