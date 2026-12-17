from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_SCENE_XML = """\
<mujoco model="playground">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <default>
    <geom condim="6" friction="1.0 0.02 0.01"/>
  </default>
  <worldbody>
    <light name="top_light" pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="10 10 0.1" rgba="0.82 0.82 0.82 1"/>
    <body name="starter_box" pos="0 0 0.5">
      <freejoint name="starter_box_free"/>
      <geom name="starter_box_geom" type="box" size="0.2 0.2 0.2" rgba="0.2 0.6 0.9 1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
"""

PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_PARENT_ESCAPE_RE = re.compile(r"(?:^|[\s/'\"=])\.\.(?:$|[\s/'\"])")
_PROTECTED_NAMES_RE = re.compile(r"(?:^|[\s/'\"=])(?:engine(?:/|$)|run_playground\.py\b)")

MAX_READ_CHARS = 12_000
MAX_SHELL_CHARS = 4_000


def validate_project_name(name: str) -> str:
    cleaned = name.strip()
    if not PROJECT_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid project name '{name}'. Use 1-64 chars: letters, digits, '_' or '-'."
        )
    return cleaned


class ProjectWorkspace:
    """Manages isolated projects/<name>/ folders, path jailing, file ops, and sandboxed shell."""

    def __init__(self, projects_root: Path, initial_project: str = "default"):
        self.projects_root = projects_root.resolve()
        self.harness_root = self.projects_root.parent.resolve()
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.project_name = validate_project_name(initial_project)
        self.ensure_layout()

    @property
    def project_dir(self) -> Path:
        return (self.projects_root / self.project_name).resolve()

    @property
    def scene_path(self) -> Path:
        return self.project_dir / "scene.xml"

    @property
    def history_dir(self) -> Path:
        return self.project_dir / "history"

    @property
    def renders_dir(self) -> Path:
        return self.project_dir / "renders"

    @property
    def trace_path(self) -> Path:
        return self.project_dir / "agent_trace.jsonl"

    def ensure_layout(self, initial_xml: str | None = None) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        if not self.scene_path.exists():
            self.scene_path.write_text(initial_xml or DEFAULT_SCENE_XML, encoding="utf-8")

    def list_projects(self) -> list[str]:
        return sorted(
            p.name
            for p in self.projects_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    def activate(self, name: str, initial_xml: str | None = None) -> bool:
        """Switch active project directory (creates layout if new). Returns True if pre-existing."""
        clean = validate_project_name(name)
        existed = (self.projects_root / clean).exists()
        self.project_name = clean
        self.ensure_layout(initial_xml=initial_xml)
        if initial_xml is not None and not existed:
            self.scene_path.write_text(initial_xml, encoding="utf-8")
        return existed

    def safe_path(self, rel_path: str) -> Path:
        raw = Path(rel_path)
        candidate = raw.resolve() if raw.is_absolute() else (self.project_dir / raw).resolve()
        if not candidate.is_relative_to(self.project_dir):
            raise PermissionError(
                f"Access denied: '{rel_path}' escapes active project '{self.project_name}'."
            )
        return candidate

    def rel(self, path: Path) -> str:
        return str(path.resolve().relative_to(self.project_dir))

    def backup_scene(self) -> None:
        if self.scene_path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            shutil.copy2(self.scene_path, self.history_dir / f"scene_{stamp}.xml")

    # --- File operations ---
    def list_files(self, subdir: str = "", include_history: bool = False) -> list[str]:
        base = self.safe_path(subdir) if subdir else self.project_dir
        if not base.exists():
            raise FileNotFoundError(f"Directory '{subdir}' does not exist in projects/{self.project_name}/.")
        out: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.name.startswith(".state_"):
                continue
            if not include_history and p.is_relative_to(self.history_dir):
                continue
            out.append(self.rel(p))
        return out

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        text = self.safe_path(path).read_text(encoding="utf-8")
        if start_line is not None or end_line is not None:
            lines = text.splitlines()
            s = max(1, int(start_line or 1)) - 1
            e = min(len(lines), int(end_line or len(lines)))
            text = "\n".join(f"{i + 1}: {lines[i]}" for i in range(s, e))
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + f"\n... [truncated at {MAX_READ_CHARS} chars]"
        return text

    def write_text(self, path: str, content: str) -> Path:
        target = self.safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def patch_text(self, path: str, old_text: str, new_text: str) -> tuple[Path, str]:
        target = self.safe_path(path)
        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in '{path}'. Read the file first.")
        if count > 1:
            raise ValueError(
                f"old_text matched {count} times in '{path}'. Include more context lines."
            )
        return target, original.replace(old_text, new_text, 1)

    def delete_file(self, path: str) -> str:
        target = self.safe_path(path)
        if target in (self.scene_path, self.trace_path):
            raise PermissionError(f"Refusing to delete core project file '{target.name}'.")
        if not target.exists():
            raise FileNotFoundError(f"File '{path}' does not exist.")
        target.unlink()
        return self.rel(target)

    def grep(self, pattern: str, glob: str = "*", max_matches: int = 80) -> list[str]:
        regex = re.compile(pattern)
        matches: list[str] = []
        for p in sorted(self.project_dir.rglob("*")):
            if not p.is_file() or p.is_relative_to(self.history_dir) or p.is_relative_to(self.renders_dir):
                continue
            rel = self.rel(p)
            if not (fnmatch.fnmatch(p.name, glob) or fnmatch.fnmatch(rel, glob)):
                continue
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(content.splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line}")
                    if len(matches) >= max_matches:
                        matches.append(f"... [stopped at {max_matches} matches]")
                        return matches
        return matches

    # --- Sandboxed shell execution ---
    def check_shell_command(self, command: str) -> str | None:
        """Best-effort guardrail keeping accidental shell commands inside the active project."""
        if _PARENT_ESCAPE_RE.search(command):
            return f"Blocked: command references '..' (stay inside projects/{self.project_name}/)."
        if _PROTECTED_NAMES_RE.search(command):
            return "Blocked: command references protected harness files (engine/ or run_playground.py)."
        proj_str = str(self.project_dir)
        for token in re.findall(r"(/[^\s'\";|&]+)", command):
            try:
                resolved = Path(token).resolve()
            except Exception:
                continue
            if resolved.is_relative_to(self.harness_root) and not resolved.is_relative_to(proj_str):
                return f"Blocked: path '{token}' targets outside projects/{self.project_name}/."
        return None

    def run_shell(
        self,
        command: str,
        timeout_sec: float = 15.0,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        blocked = self.check_shell_command(command)
        if blocked:
            return blocked

        timeout = max(1.0, min(float(timeout_sec), 60.0))
        env = os.environ.copy()
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        env["MUJOCO_PROJECT_DIR"] = str(self.project_dir)
        env["PYTHONUNBUFFERED"] = "1"
        if extra_env:
            env.update(extra_env)

        try:
            res = subprocess.run(
                command,
                shell=True,
                cwd=str(self.project_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s."
        except Exception as exc:
            return f"Command failed: {exc}"

        out = f"Exit code: {res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        if len(out) > MAX_SHELL_CHARS:
            out = out[:MAX_SHELL_CHARS] + f"\n... [truncated at {MAX_SHELL_CHARS} chars]"
        return out
