from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from engine.config import PlaygroundConfig
from engine.feed import AgentFeed
from engine.sim import SimEngine
from engine.tool_registry import ToolRegistry

SYSTEM_PROMPT = """\
You are a live MuJoCo physics & robotics simulation engineer. A human is watching
your thoughts, tool calls, controllers, and the 3D WebViewer in real time.

Guidelines:
1. Keep internal reasoning concise and action-oriented. Write 1-2 short sentences
   before calling tools so the viewer can follow your plan.
2. Each project lives in its own isolated directory (`projects/<name>/`). Use
   `use_project` when starting a distinct new experiment.
3. Standard workspace tools (`list_files`, `read_file`, `write_file`, `edit_file`,
   `delete_file`, `grep_files`, `run_shell`) operate inside the active project.
   Writing or editing `scene.xml` automatically validates and reloads the live viewer.
4. For continuous control (PD tracking, sine waves, balancing, state machines),
   write `controller.py` and call `start_controller`:
   ```python
   import math
   def init(model, data):
       return {"target": 0.0}
   def step(model, data, state):
       q, qd = data.qpos[0], data.qvel[0]
       data.ctrl[0] = 15.0 * (math.sin(data.time) - q) - 2.0 * qd
   ```
5. Use `capture_image` to save PNG frames to `renders/` and visually inspect the scene.
6. Use `set_joint_state` for hinge/slide joints and `set_body_pose` for freejoint bodies.
   Multiple `add_object`/`remove_object` calls in one turn are batched automatically.
7. After modifying a scene or controller, call `wait_and_observe` (e.g. 1.5s) to verify
   behavior before finishing.

MuJoCo MJCF Cheat Sheet:
- Include `<visual><global offwidth="1280" offheight="720"/></visual>` for crisp captures.
- Closed loops (4-bar linkages): close with `<equality><connect body1="..." body2="..." anchor="x y z"/></equality>`.
- Prevent unintended self-collision on linked arms with `<contact><exclude body1="base" body2="link1"/></contact>`
  or `contype="0" conaffinity="0"` on overlapping link geoms.
- Use `<default><geom condim="6" friction="1.0 0.02 0.01"/></default>` for realistic rolling friction.
"""

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
MAX_RESULT_LOG_CHARS = 900
MAX_TRUNCATION_RETRIES = 2


def extract_thought_and_reply(msg: Any) -> tuple[str, str]:
    thoughts: list[str] = []
    extra = getattr(msg, "model_extra", None) or {}
    for key in ("reasoning_content", "reasoning"):
        val = getattr(msg, key, None) or extra.get(key)
        if isinstance(val, str) and val.strip():
            thoughts.append(val.strip())

    raw = msg.content or ""
    for block in THINK_RE.findall(raw):
        if block.strip():
            thoughts.append(block.strip())
    return "\n".join(thoughts).strip(), THINK_RE.sub("", raw).strip()


def prune_images(messages: list[dict[str, Any]], keep: int) -> None:
    """Keep only the newest `keep` multimodal image messages to cap context size."""
    img_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        and any(part.get("type") == "image_url" for part in m["content"])
    ]
    while len(img_indices) > keep:
        idx = img_indices.pop(0)
        text = " ".join(
            p.get("text", "") for p in messages[idx]["content"] if p.get("type") == "text"
        ).strip()
        messages[idx] = {
            "role": messages[idx]["role"],
            "content": f"{text} [older image omitted to save context]".strip(),
        }


def _build_image_message(paths: list[Path]) -> dict[str, Any] | None:
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "Here is the rendered image(s) captured from the live simulation:"}
    ]
    for path in paths:
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return {"role": "user", "content": blocks} if len(blocks) > 1 else None


class SimAgent:
    """Stateless-wiring agent loop with isolated per-project conversation histories."""

    def __init__(
        self,
        sim: SimEngine,
        tools: ToolRegistry,
        feed: AgentFeed,
        config: PlaygroundConfig,
    ):
        self.sim = sim
        self.tools = tools
        self.feed = feed
        self.config = config
        self.vision_enabled = config.vision_enabled
        self.client = OpenAI(base_url=config.lm_studio_url, api_key=config.api_key)
        self._histories: dict[str, list[dict[str, Any]]] = {}

    def _history_for(self, project_name: str) -> list[dict[str, Any]]:
        if project_name not in self._histories:
            self._histories[project_name] = [{"role": "system", "content": SYSTEM_PROMPT}]
        return self._histories[project_name]

    def _call_llm(self, messages: list[dict[str, Any]]) -> Any:
        try:
            return self.client.chat.completions.create(
                model=self.config.model_id,
                messages=messages,
                tools=self.tools.schemas,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
        except Exception as exc:
            err = str(exc).lower()
            has_images = any(isinstance(m.get("content"), list) for m in messages)
            if has_images and any(k in err for k in ("image", "vision", "multimodal", "unsupported")):
                self.feed.log(
                    "WARN",
                    "Model rejected image_url (text-only). Disabling inline vision for this session "
                    "(PNGs still save to renders/).",
                )
                self.vision_enabled = False
                prune_images(messages, keep=0)
                return self.client.chat.completions.create(
                    model=self.config.model_id,
                    messages=messages,
                    tools=self.tools.schemas,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
            raise

    def _run_tool_call(self, tc: Any, messages: list[dict[str, Any]]) -> list[Path]:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        self.feed.set_status(f"RUNNING TOOL: {fn_name}")
        self.feed.log("TOOL", f"{fn_name}({raw_args})")

        result, is_error = self.tools.invoke(fn_name, raw_args)
        if is_error:
            self.feed.log("ERROR", result.text)
        else:
            preview = (
                result.text
                if len(result.text) <= MAX_RESULT_LOG_CHARS
                else result.text[:MAX_RESULT_LOG_CHARS] + "..."
            )
            self.feed.log("RESULT", preview)

        messages.append({"role": "tool", "tool_call_id": tc.id, "content": result.text})
        return result.images

    def _execute_tool_batch(self, calls: list[Any], messages: list[dict[str, Any]]) -> list[Path]:
        captured: list[Path] = []
        i = 0
        while i < len(calls):
            if self.tools.is_batchable(calls[i].function.name):
                j = i
                while j < len(calls) and self.tools.is_batchable(calls[j].function.name):
                    j += 1
                group = calls[i:j]
                if len(group) > 1:
                    try:
                        with self.sim.batch_edits():
                            for tc in group:
                                captured.extend(self._run_tool_call(tc, messages))
                    except Exception as exc:
                        err = f"Batch compile/reload failed: {exc}"
                        self.feed.log("ERROR", err)
                        if messages and messages[-1].get("role") == "tool":
                            messages[-1]["content"] += f"\n[ERROR] {err}"
                    i = j
                    continue

            captured.extend(self._run_tool_call(calls[i], messages))
            i += 1
        return captured

    def run_goal(self, user_prompt: str) -> str:
        # Pin one history list per goal so mid-goal project switches keep tool_call_id paired
        messages = self._history_for(self.sim.workspace.project_name)
        self.feed.set_goal(user_prompt)
        messages.append({"role": "user", "content": user_prompt})
        truncation_retries = 0

        for turn in range(1, self.config.max_turns + 1):
            self.feed.set_status(f"THINKING (Turn {turn}/{self.config.max_turns})...")
            try:
                response = self._call_llm(messages)
            except Exception as exc:
                self.feed.log("ERROR", f"LLM API call failed: {exc}")
                self.feed.set_status("ERROR")
                return f"LLM call failed: {exc}"

            choice = response.choices[0]
            msg = choice.message
            reasoning, visible = extract_thought_and_reply(msg)

            if reasoning:
                self.feed.log("THOUGHT", reasoning)
            if visible and msg.tool_calls:
                self.feed.log("THOUGHT", visible)

            if choice.finish_reason == "length" and not msg.tool_calls:
                self.feed.log("WARN", f"Hit max_tokens={self.config.max_tokens} before finishing a tool call.")
                if truncation_retries < MAX_TRUNCATION_RETRIES:
                    truncation_retries += 1
                    messages.append({"role": "assistant", "content": "(Truncated before tool call.)"})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply hit the token limit mid-thought before calling a tool. "
                                "Skip long derivations and emit the tool call concisely now."
                            ),
                        }
                    )
                    continue
                self.feed.set_status("IDLE (Truncated)")
                return "Model repeatedly hit max_tokens before emitting a tool call."

            truncation_retries = 0
            messages.append(msg.model_dump(exclude_none=True))

            if not msg.tool_calls:
                final = visible or "(Completed with no final message)"
                self.feed.log("FINAL", final)
                self.feed.set_status("IDLE (Goal complete)")
                return final

            images = self._execute_tool_batch(list(msg.tool_calls), messages)
            if images and self.vision_enabled:
                img_msg = _build_image_message(images)
                if img_msg is not None:
                    messages.append(img_msg)
                    prune_images(messages, keep=self.config.max_images_in_context)

        self.feed.log("ERROR", f"Stopped after reaching max_turns={self.config.max_turns}.")
        self.feed.set_status("IDLE (Max turns reached)")
        return "Reached max turn limit."
