# MuJoCo Box

> **Physical AI Hackathon:** start with [HACKATHON.md](HACKATHON.md), or open your coding agent here and say "set this up for the hackathon" (it follows [AGENTS.md](AGENTS.md)).

A live, sandboxed simulation playground where local LLMs build, debug, and control MuJoCo physics environments in real time while you watch both the 3D scene and the agent's reasoning in a browser.

[![MuJoCo Box Demo](https://img.youtube.com/vi/tvx1PjWNvjA/maxresdefault.jpg)](https://youtu.be/tvx1PjWNvjA)

## Key Features

- **Live 3D Viewer & Agent HUD:** Runs MuJoCo Studio WebViewer (`http://localhost:8080`) with a dockable Dear ImGui panel streaming the agent's thoughts, tool calls, and controller state, plus one-click **Controller ON/OFF**, **Reload**, **Reset Sim**, and **Poke** controls.
- **Isolated Project Sandboxes:** Every experiment lives in its own `projects/<name>/` directory (`scene.xml`, controllers, renders, versioned backups, and JSONL traces) with path-jailed file and shell tools that protect the harness code.
- **Live Python Controllers:** Write and hot-reload Python controllers (`controller.py`) with 10-step dry-run validation, optional control-rate decimation (`rate_hz`), and anti-cheat guards ensuring controllers only act through `data.ctrl`.
- **Physics Debugging & Vision:** Includes compiled model inspection (`inspect_model`), fast headless rollouts with symmetry-breaking noisy resets (`run_rollout`), live telemetry traces/plots (`get_trace`), and subprocess offscreen PNG captures (`capture_image`).

## Project Structure

```text
mujoco_agent_playground/
├── engine/                 # Protected simulation & agent harness
│   ├── agent.py            # LLM tool loop, per-project memory, vision handling
│   ├── sim.py              # Thread-safe MuJoCo physics & WebViewer loop
│   ├── controller.py       # Live Python controller loader & anti-cheat guard
│   ├── diagnostics.py      # Model X-ray, noisy resets, headless rollouts, plots
│   ├── renderer.py         # Subprocess offscreen PNG renderer
│   ├── workspace.py        # Per-project isolation, jailed file & shell ops
│   ├── feed.py             # Terminal logs, JSONL traces, and ImGui HUD
│   ├── tool_registry.py    # Type-driven OpenAI tool schema generator
│   ├── tools.py            # Agent tool definitions
│   └── config.py           # Runtime configuration
├── projects/               # Auto-created per-project workspaces
└── run_playground.py       # CLI entry point & interactive REPL
```

# Docker & Podman

## Dev Container

To develop inside a container, open this repository in VS Code with the **Dev Containers** extension installed. Choose **Dev Containers: Reopen in Container** from the Command Palette. VS Code uses `.devcontainer/devcontainer.json` to configure the development container, including its build or image, forwarded ports, and setup steps.

When the container is ready, start the playground in the integrated terminal:

```bash
uv run run_playground.py
```

Open `http://localhost:8080` to view the simulation. After changing `devcontainer.json`, run **Dev Containers: Rebuild Container** to apply the updates.

## Quick Start

```
uv run run_playground.py
```

## Viewing in Your Browser

Once the terminal logs show that the WebViewer server is listening on port `8080`, open:

```text
http://localhost:8080
```

You should see the MuJoCo Studio web interface with a blue cube dropping onto a gray plane.

## Cross-Engine Compatibility Notes

* **`compose.yaml` Naming:** Uses the modern Compose Specification filename recognized automatically by both `docker compose` and `podman compose`.
* **SELinux Volume Flag (`:z`):** The bind mount `.:/app:z` prevents `Permission Denied` errors on SELinux-enabled hosts (Fedora, RHEL, rootless Podman) while being safely handled by Docker Desktop and Ubuntu.
* **Isolated `.venv` (`/app/.venv`):** An anonymous volume keeps the Linux virtual environment inside the container so your host bind mount does not overwrite it.
* **Headless Rendering (`MUJOCO_GL=osmesa`):** Uses CPU software offscreen rendering so MuJoCo runs identically without requiring host GPU passthrough or an X11/Wayland display server.
