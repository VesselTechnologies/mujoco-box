# Physical AI Hackathon with mujoco-box

From zero to a scored submission. Event site: https://d27t2uy3cz642x.cloudfront.net

## Fastest path: let your coding agent do it

1. Clone: `git clone https://github.com/VesselTechnologies/mujoco-box && cd mujoco-box && git checkout hackathon/token-usage`
2. Open your coding agent in the folder (Claude Code: `claude`; Codex: `codex`; Antigravity: open the folder).
3. Say: **"Set this up for the hackathon."** It follows `AGENTS.md` / `CLAUDE.md`: installs uv and the
   PiArt CLI, downloads the tasks, and starts the live view. It will ask you to sign in yourself
   (`uv run piart login`); it never handles your API key or password.
4. Watch two tabs while it works:
   - http://localhost:8080: the robot running the latest `controller.py` (restarts on every save)
   - http://localhost:8090: your Pareto frontier, one point per scored attempt
5. When you like a red (frontier) point, click it, copy the `piart submit` command, run it
   (or tell the agent "submit c004"). Check it with `uv run piart leaderboard`.

## Doing it by hand

| Step | macOS / Linux / WSL2 | Windows PowerShell |
|---|---|---|
| uv | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| deps | `uv sync` | `uv sync` |
| PiArt CLI | `bash scripts/install_piart.sh` | `powershell -ExecutionPolicy Bypass -File scripts\install_piart.ps1` |

Or open the repo in VS Code and choose **Dev Containers: Reopen in Container** (Docker Desktop
needed); the container installs everything and forwards ports 8080 and 8090.

Then:

```bash
uv run piart login                         # your email + a personal API key from the site's "API keys" page
                                           # (stays signed in until the key expires; --password to use your password)
uv run piart whoami                        # your team
uv run piart kit                           # all task kits -> ./starter-kit/
uv run hackathon.py load starter-kit       # -> projects/<task-id>/ (TASK.md, controller.py)
uv run run_playground.py --hackathon <task-id>      # viewer :8080, frontier :8090
uv run hackathon.py eval --project <task-id> --note "PID wall-follow, 0.8 m/s"   # score -> frontier point; the note is your leaderboard hover tagline
uv run hackathon.py submit-cmd c001 --project <task-id>           # exact submit command
uv run piart submit --result ... --file ... --file ...
uv run piart leaderboard --task <task-id>
```

Rules that matter: controllers read sensors only (`data.sensor('name').data`), write `data.ctrl`.
Reading simulator state is flagged locally (`invalid: PRIVILEGED STATE READ`) and rejected by the
judges, who re-score every submission on hidden seeds.
