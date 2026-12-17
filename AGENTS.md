# AGENTS.md: setting up and running the Physical AI Hackathon

You are a coding agent (Claude Code, Codex, Antigravity, ...) in the mujoco-box repo. When the
person asks you to "set this up for the hackathon" (or similar), follow this file top to bottom.
The human-facing version is HACKATHON.md; keep the two consistent if you change either.

Event site: https://d27t2uy3cz642x.cloudfront.net (leaderboard: `/#/custom/hackathon/leaderboard`).

## Ground rules

- Never type, read back or store the person's password or API key. `piart login` is interactive:
  ask the person to run it themselves in a terminal (in Claude Code they can type `! uv run piart login`).
- Never submit to the leaderboard without the person's explicit go-ahead for that candidate.
- Only edit `projects/<task-id>/controller.py` (and helper files beside it). Do not edit `engine/`,
  `kits/` (official task copies + evaluator) or `usage/`.
- Controllers are SENSOR-ONLY: read `data.sensor('name').data`, `data.sensordata`, `data.time`;
  write `data.ctrl` / `data.actuator('name').ctrl`. Reading `data.qpos`, `data.xpos`,
  `model.body_mass` or any other simulator state is rejected by the evaluator and the judges.

## 1. Pick the setup path

Ask the person which they prefer if it is not obvious; default to local on macOS/Linux and to the
Dev Container on Windows.

**A. Local (macOS, Linux, Windows via WSL2):**
1. Install uv if `uv --version` fails:
   - macOS / Linux / WSL2: `curl -LsSf https://astral.sh/uv/install.sh | sh` (then open a new shell)
   - Windows PowerShell (native): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. `git` must work (`xcode-select --install` on macOS; `sudo apt install git` on Ubuntu/WSL2;
   https://git-scm.com on Windows).
3. In the repo: `uv sync` (uv brings Python 3.12 itself).
4. `bash scripts/install_piart.sh` (Windows native: `powershell -ExecutionPolicy Bypass -File scripts\install_piart.ps1`).
   Check: `uv run piart --version`.

**B. VS Code Dev Container (any OS with Docker Desktop or Podman):**
1. Docker Desktop running (Windows: WSL2 backend), VS Code + "Dev Containers" extension.
2. Command Palette: "Dev Containers: Reopen in Container". The container runs `uv sync` and
   `scripts/install_piart.sh` itself and forwards ports 8080 (viewer) and 8090 (frontier).
3. Work in the container's terminal from here on (paths are `/app/...`).

## 2. Sign in and get the tasks

1. Ask the person to create a personal API key on the site's "API keys" page (expiration: end of the
   event) and run `uv run piart login` themselves: it asks for their email and the key, and stays
   signed in until the key expires. (`uv run piart login --password` uses their site password instead.)
2. `uv run piart whoami` shows the user and team. No team: they should ask an organizer.
3. `uv run piart kit` downloads every task kit into `./starter-kit/`
   (one task: `uv run piart kit --task task-<id>`).
4. `uv run hackathon.py load starter-kit` installs each kit: `kits/<id>/` (official, read-only for
   you) and `projects/<id>/` (your workspace with `TASK.md`, `scene.xml`, a stub `controller.py`).
5. Read `projects/<id>/TASK.md` (or `uv run hackathon.py brief --project <id>`): objective, both
   metrics and their directions, sensors and actuators.

## 3. Start the live view (the person watches this)

Ask the person to run, in their own terminal (it is long-running):

    uv run run_playground.py --hackathon <task-id>

- http://localhost:8080 is the 3D viewer. Every time `projects/<id>/controller.py` changes on disk
  the episode restarts with the new controller, so the person sees each attempt live.
- http://localhost:8090 is the Pareto frontier of every candidate you score.
- That terminal also hosts mujoco-box's own agent (needs an OpenAI-compatible endpoint via
  `--url/--model/--api-key`); with a CLI subscription, YOU are the agent and it is not needed.
  Its slash commands still work: `/eval note`, `/status`, `/submit c003`.

If you cannot ask, run it yourself in the background and tell the person the two URLs.

## 4. Iterate: code, test, score

Loop:
1. Edit `projects/<id>/controller.py` (`init(model, data) -> state` optional, `step(model, data, state)`).
2. Debug quickly however you like (e.g. a short script with `mujoco` that loads
   `kits/<id>/scene.xml` and steps your controller); the live viewer shows the saved version.
3. Score it: `uv run hackathon.py eval --project <id> --note "what changed"`. Write the note as a one-line tagline of the approach (e.g. "pure pursuit + lidar gap-following, 1.2 m/s"): it is shown when anyone hovers this point on the leaderboard.
   This runs the official sensor-only evaluator on the public seeds, snapshots the controller into
   `projects/<id>/candidates/cNNN/` (result.json, controller.py, agent_trace.jsonl, eval.log) and
   adds a point to the frontier page. `invalid: PRIVILEGED STATE READ` means you read simulator
   state: fix it, that candidate can never be submitted.
4. `uv run hackathon.py status --project <id>` lists candidates; `*` marks the frontier.
5. Aim for several frontier points that trade metric_1 against metric_2 (e.g. aggressive vs gentle
   gains), not one. Report progress to the person in one line per candidate.

Tokens: the leaderboard records `tokens_used`. mujoco-box's own agent meters itself
(`usage/<id>.json`). If you can see your own token count, pass it: `--tokens N`; otherwise skip it.

## 5. Submit (only when the person says which candidate)

1. `uv run hackathon.py submit-cmd cNNN --project <id>` prints the exact command, e.g.
   `piart submit --result projects/<id>/candidates/c004/result.json --file projects/<id>/candidates/c004/controller.py --file projects/<id>/candidates/c004/agent_trace.jsonl`
   (the frontier page shows the same command when a point is clicked).
2. Run it as `uv run piart submit ...`. The team is detected; add `--team NAME` if asked.
3. Verify: `uv run piart leaderboard --task <id>` lists the submission; on the site,
   Leaderboard > the task shows it as a point. It shows "verified · measured" after organizers
   re-score it on hidden seeds (a few minutes); measured metrics replace the claimed ones.
