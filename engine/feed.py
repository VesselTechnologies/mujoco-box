from __future__ import annotations

import json
import textwrap
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mujoco.studio import messages, plugin
from mujoco.studio.dear_imgui import dear_imgui as imgui


@dataclass(frozen=True)
class TraceEntry:
    timestamp: str
    kind: str  # GOAL, THOUGHT, TOOL, RESULT, SIM, CTRL, IMG, FINAL, WARN, ERROR
    text: str


class AgentFeed:
    """Thread-safe event stream shared by the terminal, JSONL audit log, and ImGui HUD."""

    ANSI = {
        "GOAL": "\033[1;36m",
        "THOUGHT": "\033[33m",
        "TOOL": "\033[1;34m",
        "RESULT": "\033[32m",
        "SIM": "\033[35m",
        "CTRL": "\033[36m",
        "IMG": "\033[1;35m",
        "FINAL": "\033[1;32m",
        "WARN": "\033[1;33m",
        "ERROR": "\033[1;31m",
        "USAGE": "\033[90m",
    }
    RESET = "\033[0m"

    def __init__(self, trace_file: Path, project_name: str = "default", max_entries: int = 160):
        self._lock = threading.Lock()
        self._entries: deque[TraceEntry] = deque(maxlen=max_entries)
        self._project = project_name
        self._status = "IDLE (Waiting for a goal)"
        self._goal = "(none)"
        self._controller = "none"
        self._controller_loaded = False
        self._controller_active = False
        self._controller_vars = ""
        self._last_shot = ""
        self._trace_file = trace_file
        self._trace_file.parent.mkdir(parents=True, exist_ok=True)

    def reset_for_project(self, trace_file: Path, project_name: str) -> None:
        with self._lock:
            self._trace_file = trace_file
            self._trace_file.parent.mkdir(parents=True, exist_ok=True)
            self._project = project_name
            self._entries.clear()
            self._goal = "(none)"
            self._controller = "none"
            self._controller_loaded = False
            self._controller_active = False
            self._controller_vars = ""
            self._last_shot = ""
            self._status = "IDLE (Waiting for a goal)"

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status

    def set_controller(
        self,
        status: str,
        *,
        loaded: bool = False,
        active: bool = False,
    ) -> None:
        with self._lock:
            self._controller = status
            self._controller_loaded = loaded
            self._controller_active = active
            if not loaded:
                self._controller_vars = ""

    def set_controller_vars(self, summary: str) -> None:
        with self._lock:
            self._controller_vars = summary

    def set_last_shot(self, rel_path: str) -> None:
        with self._lock:
            self._last_shot = rel_path

    def set_goal(self, goal: str) -> None:
        with self._lock:
            self._goal = goal
        self.log("GOAL", goal)

    def log(self, kind: str, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        entry = TraceEntry(timestamp=ts, kind=kind, text=text.strip())
        with self._lock:
            self._entries.append(entry)
            self._trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self._trace_file.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"time": ts, "kind": kind, "text": entry.text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        color = self.ANSI.get(kind, "")
        print(f"{color}[{ts}][{kind}]{self.RESET} {entry.text}", flush=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "project": self._project,
                "status": self._status,
                "goal": self._goal,
                "controller": self._controller,
                "controller_loaded": self._controller_loaded,
                "controller_active": self._controller_active,
                "controller_vars": self._controller_vars,
                "last_shot": self._last_shot,
                "entries": list(self._entries),
            }


class AgentHudPlugin(plugin.ViewerPlugin):
    """Dockable Dear ImGui panel streamed directly inside MuJoCo WebViewer."""

    def __init__(
        self,
        feed: AgentFeed,
        on_toggle_controller: Callable[[], None] | None = None,
        on_reload_controller: Callable[[], None] | None = None,
        on_reset_sim: Callable[[], None] | None = None,
        on_poke_sim: Callable[[], None] | None = None,
    ):
        super().__init__()
        self._feed = feed
        self._on_toggle_controller = on_toggle_controller
        self._on_reload_controller = on_reload_controller
        self._on_reset_sim = on_reset_sim
        self._on_poke_sim = on_poke_sim

    def _safe_invoke(self, cb: Callable[[], None] | None) -> None:
        if cb is None:
            return
        try:
            cb()
        except Exception as exc:
            self._feed.log("ERROR", f"HUD action failed: {exc}")

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        snap = self._feed.snapshot()
        if imgui.Begin("Agent Brain & Live Feed"):
            imgui.TextUnformatted(f"Project: {snap['project']}")
            imgui.TextUnformatted(f"Status: {snap['status']}")
            imgui.TextUnformatted(f"Controller: {snap['controller']}")
            if snap["controller_vars"]:
                imgui.TextUnformatted(f"Ctrl State: {snap['controller_vars']}")

            if self._on_toggle_controller is not None:
                if snap["controller_loaded"]:
                    btn_label = (
                        "Controller: ON  (Pause)###ToggleCtrlBtn"
                        if snap["controller_active"]
                        else "Controller: OFF (Resume)###ToggleCtrlBtn"
                    )
                else:
                    btn_label = "Load controller.py###ToggleCtrlBtn"

                if imgui.Button(btn_label):
                    self._safe_invoke(self._on_toggle_controller)

                if snap["controller_loaded"] and self._on_reload_controller is not None:
                    imgui.SameLine()
                    if imgui.Button("Reload###ReloadCtrlBtn"):
                        self._safe_invoke(self._on_reload_controller)

                if self._on_reset_sim is not None:
                    imgui.SameLine()
                    if imgui.Button("Reset Sim###ResetSimBtn"):
                        self._safe_invoke(self._on_reset_sim)

                if self._on_poke_sim is not None:
                    imgui.SameLine()
                    if imgui.Button("Poke###PokeSimBtn"):
                        self._safe_invoke(self._on_poke_sim)

            if snap["last_shot"]:
                imgui.TextUnformatted(f"Last Shot: {snap['last_shot']}")
            if self.viewer.data is not None:
                imgui.TextUnformatted(f"Sim Time: {self.viewer.data.time:.2f} s")
            imgui.Separator()
            for line in textwrap.wrap(f"Goal: {snap['goal']}", width=64) or ["Goal: (none)"]:
                imgui.TextUnformatted(line)
            imgui.Separator()

            for entry in snap["entries"][-30:]:
                imgui.TextUnformatted(f"[{entry.timestamp}] {entry.kind}")
                for raw_line in entry.text.splitlines()[:10]:
                    for wline in textwrap.wrap(raw_line, width=62) or [""]:
                        imgui.TextUnformatted(f"  {wline}")
                imgui.Separator()
        imgui.End()
