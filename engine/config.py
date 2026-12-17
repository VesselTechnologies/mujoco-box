from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlaygroundConfig:
    projects_root: Path
    default_project: str = "default"
    http_port: int = 8080
    lm_studio_url: str = "http://host.containers.internal:1234/v1"
    api_key: str = "lm-studio"
    model_id: str = "qwen/qwen4-35b-a3b"
    temperature: float = 0.2
    max_turns: int = 20
    max_tokens: int = 8192
    vision_enabled: bool = True
    max_images_in_context: int = 2
