from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from engine.sim_world import AgentFeed, SimWorld
from engine.tools import build_toolset

SYSTEM_PROMPT = """\
You are a live MuJoCo physics simulation experimenter. A human is watching your
actions and thoughts live in the 3D WebViewer.

Guidelines:
1. Before calling any tool, write 1–2 concise sentences explaining what you observe
   and what you are about to try next so the viewer can follow your train of thought.
2. Prefer `add_object` / `remove_object` for adding or removing items without resetting
   the scene; use `write_scene` when building joints, ramps, tendons, or complex MJCFs.
3. After applying forces or spawning dynamic objects, call `wait_and_observe` (e.g., 1.5s)
   to watch the physics settle and inspect the result before deciding your next move.
4. Keep all file work inside the workspace tools. Never assume a pose without checking `get_sim_state`.
"""

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _extract_thought_and_reply(msg: Any) -> tuple[str, str]:
    """Extract reasoning from LM Studio's reasoning_content, <think> tags, or plain text."""
    thoughts: list[str] = []

    # 1. Check dedicated reasoning fields (LM Studio / Qwen / DeepSeek style)
    extra = getattr(msg, "model_extra", None) or {}
    for key in ("reasoning_content", "reasoning"):
        val = getattr(msg, key, None) or extra.get(key)
        if isinstance(val, str) and val.strip():
            thoughts.append(val.strip())

    # 2. Check inline <think>...</think> blocks inside msg.content
    raw_content = msg.content or ""
    inline_thinks = THINK_RE.findall(raw_content)
    for block in inline_thinks:
        if block.strip():
            thoughts.append(block.strip())

    clean_content = THINK_RE.sub("", raw_content).strip()
    return "\n".join(thoughts).strip(), clean_content


class SimAgent:
    def __init__(
        self,
        sim: SimWorld,
        feed: AgentFeed,
        base_url: str = "http://host.containers.internal:1234/v1",
        api_key: str = "lm-studio",
        model_id: str = "qwen/qwen4-35b-a3b",
        max_turns: int = 15,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_id = model_id
        self.max_turns = max_turns
        self.feed = feed
        self.registry, self.tools = build_toolset(sim)
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def run_goal(self, user_prompt: str) -> str:
        self.feed.set_goal(user_prompt)
        self.messages.append({"role": "user", "content": user_prompt})

        for turn in range(1, self.max_turns + 1):
            self.feed.set_status(f"THINKING (Turn {turn}/{self.max_turns})...")
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=self.messages,
                    tools=self.tools,
                    temperature=0.2,
                    max_tokens=2048,
                )
            except Exception as exc:
                self.feed.log("ERROR", f"LLM API call failed: {exc}")
                self.feed.set_status("ERROR")
                return f"LLM call failed: {exc}"

            msg = response.choices[0].message
            self.messages.append(msg.model_dump(exclude_none=True))

            reasoning, visible_text = _extract_thought_and_reply(msg)
            if reasoning:
                self.feed.log("THOUGHT", reasoning)
            if visible_text and msg.tool_calls:
                self.feed.log("THOUGHT", visible_text)

            # Final answer if no tools requested
            if not msg.tool_calls:
                final_text = visible_text or "(Completed with no final message)"
                self.feed.log("FINAL", final_text)
                self.feed.set_status("IDLE (Goal complete)")
                return final_text

            # Execute requested tools one by one so you can watch them happen live
            for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"

                try:
                    fn_args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    observation = f"JSON parse error in arguments for {fn_name}: {exc}"
                    self.feed.log("ERROR", observation)
                else:
                    self.feed.set_status(f"RUNNING TOOL: {fn_name}")
                    self.feed.log("TOOL", f"{fn_name}({json.dumps(fn_args)})")
                    if fn_name in self.registry:
                        try:
                            observation = self.registry[fn_name](**fn_args)
                        except Exception as exc:
                            observation = f"Tool error in {fn_name}: {exc}"
                            self.feed.log("ERROR", observation)
                        else:
                            preview = (
                                observation
                                if len(observation) <= 280
                                else observation[:280] + "..."
                            )
                            self.feed.log("RESULT", preview)
                    else:
                        observation = f"Unknown tool: {fn_name}"
                        self.feed.log("ERROR", observation)

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(observation),
                    }
                )

        self.feed.log("ERROR", f"Stopped after reaching max_turns={self.max_turns}.")
        self.feed.set_status("IDLE (Max turns reached)")
        return "Reached max turn limit."
