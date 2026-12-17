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
from engine.usage import UsageMeter

SYSTEM_PROMPT = """\
You are a live MuJoCo physics & robotics simulation engineer. A human is watching
your thoughts, tool calls, controllers, and the 3D WebViewer in real time.

Recommended Engineering Workflow (build -> verify -> go live):
1. Keep reasoning concise and action-oriented. Write 1-2 short sentences before tool calls.
2. Each experiment lives in `projects/<name>/`. Call `use_project` ONCE when starting a
   new project (do not re-call it once already active).
3. After writing `scene.xml`, call `inspect_model()` BEFORE writing a controller! It gives
   exact masses, COMs, joint qpos/qvel indices, limits, actuator gears/max-forces, and
   `+1 ctrl -> qacc` sign probes so you never guess sign conventions or gain scaling.
4. Write `controller.py` with `init(model, data) -> dict` and `step(model, data, state)`.
   Controllers may ONLY write actuator commands to `data.ctrl` (mutating `qpos`, `qvel`,
   `xfrc_applied`, or `qfrc_applied` is blocked). Do NOT cheat with artificial joint springs
   (`stiffness`) on passive joints. Store key diagnostic variables in `state` (e.g. `phase`, `err`).
5. Test and tune controllers FIRST with `run_rollout(...)` (fast ~100x headless rollout;
   resets include symmetry-breaking noise by default so upright equilibria don't falsely pass).
   Verify recovery across multiple random seeds and/or `perturb_time` kicks before going live.
6. Once verified in `run_rollout`, deploy live via `control_sim("reset")` + `start_controller(...)`,
   then verify live with `wait_and_observe(...)` or `get_trace(save_plot=True)`.
7. When debugging a live issue, check `get_trace(last_sec=5.0)` and `inspect_controller()` to see
   what happened over time (saturation, rail hits, phase switches, or human UI pauses/resets).

Hackathon submissions: the controller you ship is scored in a separate process that sees ONLY
the robot's sensors. In controller.py read `data.sensor('name').data` (or `data.sensordata`),
`data.time`, and write `data.ctrl` (or `data.actuator('name').ctrl`); reading `data.qpos`, `data.xpos`, `model.body_mass` or any other
simulator state is privileged and gets the submission rejected. Add `<sensor>`s to scene.xml
only for exploration; the organizer's task scene defines the sensors you get.

MuJoCo MJCF Cheat Sheet:
- Include `<visual><global offwidth="1280" offheight="720"/></visual>` for crisp captures.
- Keep motor `gear="1"` (or match controller scaling carefully against `gear * ctrlrange`).
- Closed loops (4-bar linkages): close with `<equality><connect body1="..." body2="..." anchor="x y z"/></equality>`.
- Prevent unintended self-collision on linked arms with `<contact><exclude body1="..." body2="..."/></contact>`.
- Use `<default><geom condim="6" friction="1.0 0.02 0.01"/></default>` for realistic rolling friction.
"""

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
MAX_RESULT_LOG_CHARS = 1400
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
        {"type": "text", "text": "Here is the rendered image(s) / telemetry plot(s) from the simulation:"}
    ]
    for path in paths:
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return {"role": "user", "content": blocks} if len(blocks) > 1 else None


class SimAgent:
    """Agent loop with per-project memory, vision handling, truncation retries, and loop guard."""

    def __init__(
        self,
        sim: SimEngine,
        tools: ToolRegistry,
        feed: AgentFeed,
        config: PlaygroundConfig,
        usage: UsageMeter | None = None,
        system_suffix: str = "",
    ):
        self.usage = usage
        self.system_suffix = system_suffix
        self.sim = sim
        self.tools = tools
        self.feed = feed
        self.config = config
        self.vision_enabled = config.vision_enabled
        self.client = OpenAI(base_url=config.lm_studio_url, api_key=config.api_key)
        self._histories: dict[str, list[dict[str, Any]]] = {}

    def _history_for(self, project_name: str) -> list[dict[str, Any]]:
        if project_name not in self._histories:
            self._histories[project_name] = [
                {"role": "system", "content": SYSTEM_PROMPT + ("\n\n" + self.system_suffix if self.system_suffix else "")}
            ]
        return self._histories[project_name]

    def _call_llm(self, messages: list[dict[str, Any]]) -> Any:
        response = self._call_llm_raw(messages)
        if self.usage is not None:
            if self.usage.project_name != self.sim.workspace.project_name:
                self.usage.switch_project(self.sim.workspace.project_name)
            call = self.usage.record(response)
            self.feed.log(
                "USAGE",
                f"+{call['total']} tokens (prompt {call['prompt']}, completion {call['completion']}); "
                f"project total {self.usage.totals['total_tokens']:,}",
            )
        return response

    def _call_llm_raw(self, messages: list[dict[str, Any]]) -> Any:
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
                    "(PNGs/plots still save to renders/).",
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
        messages = self._history_for(self.sim.workspace.project_name)
        self.feed.set_goal(user_prompt)
        messages.append({"role": "user", "content": user_prompt})
        truncation_retries = 0
        last_call_sig: tuple[tuple[str, str], ...] | None = None
        repeat_count = 0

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

            # Detect stuck identical tool-call loops (e.g. calling use_project repeatedly)
            calls = list(msg.tool_calls)
            sig = tuple((tc.function.name, (tc.function.arguments or "").strip()) for tc in calls)
            if sig == last_call_sig:
                repeat_count += 1
            else:
                last_call_sig = sig
                repeat_count = 0

            images = self._execute_tool_batch(calls, messages)

            if repeat_count >= 1 and messages and messages[-1].get("role") == "tool":
                self.feed.log("WARN", f"Detected repeated identical tool call ({sig[0][0]}); nudging agent.")
                messages[-1]["content"] += (
                    "\n[LOOP WARNING] You just repeated the exact same tool call as the previous turn. "
                    "Do NOT repeat it again — either move to the next step (e.g. inspect_model / run_rollout / edit_file) "
                    "or summarize your result for the user."
                )

            if images and self.vision_enabled:
                img_msg = _build_image_message(images)
                if img_msg is not None:
                    messages.append(img_msg)
                    prune_images(messages, keep=self.config.max_images_in_context)

        self.feed.log("ERROR", f"Stopped after reaching max_turns={self.config.max_turns}.")
        self.feed.set_status("IDLE (Max turns reached)")
        return "Reached max turn limit."
