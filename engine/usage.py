"""Token accounting for the hackathon's efficiency leaderboard.

Every LLM response's `usage` is added to `usage/<project>.json` under the harness root,
outside the agent's `projects/<name>/` jail, so the agent's file tools cannot edit it.
The total is cumulative across sessions: it is the `tokens_used` a team reports.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class UsageMeter:
    def __init__(self, usage_dir: Path, project_name: str, model_id: str):
        self.usage_dir = usage_dir
        self.model_id = model_id
        self._lock = threading.Lock()
        self.switch_project(project_name)

    @property
    def path(self) -> Path:
        return self.usage_dir / f"{self.project_name}.json"

    def switch_project(self, project_name: str) -> None:
        self.project_name = project_name
        self.totals = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return {
            "project": self.project_name,
            "model": self.model_id,
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "unmetered_calls": 0,
        }

    def record(self, response: Any) -> dict[str, int]:
        """Add one chat-completion response's usage; returns this call's counts."""
        usage = getattr(response, "usage", None)
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", 0) or 0) or prompt + completion
        with self._lock:
            t = self.totals
            t["calls"] += 1
            if usage is None:
                # The server sent no usage; counted so a reviewer can see the gap.
                t["unmetered_calls"] = t.get("unmetered_calls", 0) + 1
            t["prompt_tokens"] += prompt
            t["completion_tokens"] += completion
            t["total_tokens"] += total
            t["model"] = self.model_id
            t["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.usage_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(t, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
        return {"prompt": prompt, "completion": completion, "total": total}

    def summary(self) -> str:
        t = self.totals
        return (
            f"[{self.project_name}] {t['total_tokens']:,} tokens over {t['calls']} calls "
            f"(prompt {t['prompt_tokens']:,}, completion {t['completion_tokens']:,}"
            + (f", {t['unmetered_calls']} unmetered" if t.get("unmetered_calls") else "")
            + f") -> {self.path}"
        )
