"""Physical AI Hackathon commands for mujoco-box (usable by you or by your coding agent).

  uv run hackathon.py load <kit-folder> [--project NAME]   install a task kit from `piart kit`
  uv run hackathon.py eval [--project NAME] [--note TEXT] [--tokens N]
                                                           score projects/<NAME>/controller.py
  uv run hackathon.py status [--project NAME]              candidates and the current frontier
  uv run hackathon.py submit-cmd <cNNN> [--team T]         the exact `piart submit` command
  uv run hackathon.py frontier [--port 8090]               serve the live Pareto page only
  uv run hackathon.py brief [--project NAME]               print the task brief (TASK.md)

With one task loaded, --project can be omitted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from engine import hackathon as hk


def _project(arg: str | None) -> str:
    if arg:
        return arg
    loaded = sorted(p.name for p in hk.KITS_ROOT.iterdir() if (p / "task.json").exists()) \
        if hk.KITS_ROOT.exists() else []
    if len(loaded) == 1:
        return loaded[0]
    if not loaded:
        sys.exit("no task loaded yet: uv run piart kit && uv run hackathon.py load starter-kit")
    sys.exit(f"several tasks loaded ({', '.join(loaded)}); pass --project")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("load"); s.add_argument("kit"); s.add_argument("--project")
    s = sub.add_parser("eval"); s.add_argument("--project"); s.add_argument("--note", default="")
    s.add_argument("--tokens", type=int, help="tokens your coding agent used so far (if not metered here)")
    s.add_argument("--controller", default="controller.py")
    s = sub.add_parser("status"); s.add_argument("--project")
    s = sub.add_parser("submit-cmd"); s.add_argument("candidate"); s.add_argument("--project")
    s.add_argument("--team", default="")
    s = sub.add_parser("frontier"); s.add_argument("--port", type=int, default=8090)
    s.add_argument("--team", default="")
    s = sub.add_parser("brief"); s.add_argument("--project")
    a = p.parse_args()

    if a.cmd == "load":
        root = Path(a.kit).expanduser().resolve()
        dirs = [root] if (root / "task.json").exists() else sorted(
            {t.parent for t in root.rglob("task.json") if "evaluator" not in t.parts})
        if not dirs:
            sys.exit(f"no task.json under {root}: download kits first with `uv run piart kit`")
        if a.project and len(dirs) > 1:
            sys.exit("--project needs a single task folder")
        for d in dirs:
            name = hk.load_kit(d, a.project)
            print(f"loaded {name}: projects/{name}/ (official copy kits/{name}/)")
        print("next: uv run run_playground.py --hackathon <task-id>   (viewer :8080, frontier :8090)")
        return 0
    if a.cmd == "eval":
        row = hk.evaluate(_project(a.project), note=a.note, tokens=a.tokens, controller=a.controller)
        print(hk.describe(row))
        print(hk.status(_project(a.project)))
        return 0 if row["valid"] else 1
    if a.cmd == "status":
        print(hk.status(_project(a.project)))
        return 0
    if a.cmd == "submit-cmd":
        print(hk.submit_command(_project(a.project), a.candidate, a.team))
        return 0
    if a.cmd == "frontier":
        from engine.frontier_server import serve
        serve(a.port, a.team)
        return 0
    if a.cmd == "brief":
        print((hk.PROJECTS_ROOT / _project(a.project) / "TASK.md").read_text(encoding="utf-8"))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
