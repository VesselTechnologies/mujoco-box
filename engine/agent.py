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
1. Keep your internal reasoning concise and action-oriented. Before calling any tool,
   write 1-2 short sentences explaining what you observe and what you are about to do.
2. Prefer `add_object` / `remove_object` for spawning/deleting simple bodies (multiple
   calls in the same turn are automatically batched into one reload).
3. Use `write_scene` for joints, actuators, equality constraints, ramps, or full redesigns.
4. For continuous rotation (like driving a crank or wheel), define a `<motor>` or
   `<velocity>` actuator in MJCF and call `set_actuator_ctrl(actuator_name, value)`.
5. After editing or driving the simulation, call `wait_and_observe` (e.g., 1.5s) to
   verify movement via `get_sim_state` before finishing.
6. Keep all file work inside the workspace tools.

MuJoCo MJCF Cheat Sheet:
- Closed-loop mechanisms (e.g., 4-bar linkages): MJCF bodies form a single tree, so
  close the loop with an equality constraint instead of attaching two parent joints:
    `<equality><connect body1="rocker" body2="coupler" anchor="x y z"/></equality>`
  (where `anchor` is in `body1`'s local frame and matches `body2`'s target point at qpos=0).
- Prevent self-collision explosions on linked parts using `contype="0" conaffinity="0"` on
  overlapping link geoms (or `<contact><exclude body1="..." body2="..."/></contact>`).
- Use `<default><geom condim="6" friction="1.0 0.02 0.01"/></default>` when replacing
  `scene.xml` so rolling spheres decelerate and settle naturally.
"""

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
BATCHABLE_TOOLS = {"add_object", "remove_object"}
MAX_RESULT_LOG_CHARS = 900
MAX_TRUNCATION_RETRIES = 2


def _extract_thought_and_reply(msg: Any) -> tuple[str, str]:
    """Extract reasoning from LM Studio's reasoning_content, <think> tags, or plain text."""
    thoughts: list[str] = []

    extra = getattr(msg, "model_extra", None) or {}
    for key in ("reasoning_content", "reasoning"):
        val = getattr(msg, key, None) or extra.get(key)
        if isinstance(val, str) and val.strip():
            thoughts.append(val.strip())

    raw_content = msg.content or ""
    for block in THINK_RE.findall(raw_content):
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
        max_tokens: int = 8192,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_id = model_id
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.sim = sim
        self.feed = feed
        self.registry, self.tools = build_toolset(sim)
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _execute_tool_call(self, tool_call: Any) -> str:
        fn_name = tool_call.function.name
        raw_args = tool_call.function.arguments or "{}"
        try:
            fn_args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            observation = f"JSON parse error in arguments for {fn_name}: {exc}"
            self.feed.log("ERROR", observation)
            return observation

        self.feed.set_status(f"RUNNING TOOL: {fn_name}")
        self.feed.log("TOOL", f"{fn_name}({json.dumps(fn_args)})")
        if fn_name not in self.registry:
            observation = f"Unknown tool: {fn_name}"
            self.feed.log("ERROR", observation)
            return observation

        try:
            observation = self.registry[fn_name](**fn_args)
        except Exception as exc:
            observation = f"Tool error in {fn_name}: {exc}"
            self.feed.log("ERROR", observation)
        else:
            preview = (
                observation
                if len(observation) <= MAX_RESULT_LOG_CHARS
                else observation[:MAX_RESULT_LOG_CHARS] + "..."
            )
            self.feed.log("RESULT", preview)
        return observation

    def run_goal(self, user_prompt: str) -> str:
        self.feed.set_goal(user_prompt)
        self.messages.append({"role": "user", "content": user_prompt})
        truncation_retries = 0

        for turn in range(1, self.max_turns + 1):
            self.feed.set_status(f"THINKING (Turn {turn}/{self.max_turns})...")
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=self.messages,
                    tools=self.tools,
                    temperature=0.2,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:
                self.feed.log("ERROR", f"LLM API call failed: {exc}")
                self.feed.set_status("ERROR")
                return f"LLM call failed: {exc}"

            choice = response.choices[0]
            msg = choice.message
            reasoning, visible_text = _extract_thought_and_reply(msg)

            if reasoning:
                self.feed.log("THOUGHT", reasoning)
            if visible_text and msg.tool_calls:
                self.feed.log("THOUGHT", visible_text)

            # Detect output cutoff (e.g., long <think> burned max_tokens before calling a tool)
            if choice.finish_reason == "length" and not msg.tool_calls:
                self.feed.log(
                    "WARN",
                    f"Response hit max_tokens={self.max_tokens} before finishing a tool call.",
                )
                if truncation_retries < MAX_TRUNCATION_RETRIES:
                    truncation_retries += 1
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": "(Truncated before completing tool call.)",
                        }
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply hit the token limit mid-thought before calling "
                                "a tool. Skip long derivations and emit the tool call concisely right now."
                            ),
                        }
                    )
                    continue
                self.feed.set_status("IDLE (Truncated)")
                return "Model repeatedly hit max_tokens before emitting a tool call."

            truncation_retries = 0
            self.messages.append(msg.model_dump(exclude_none=True))

            # Final answer if no tools requested
            if not msg.tool_calls:
                final_text = visible_text or "(Completed with no final message)"
                self.feed.log("FINAL", final_text)
                self.feed.set_status("IDLE (Goal complete)")
                return final_text

            # Batch consecutive add_object / remove_object calls into a single compile + reload
            calls = list(msg.tool_calls)
            i = 0
            while i < len(calls):
                if calls[i].function.name in BATCHABLE_TOOLS:
                    j = i
                    while j < len(calls) and calls[j].function.name in BATCHABLE_TOOLS:
                        j += 1
                    group = calls[i:j]
                    if len(group) > 1:
                        self.sim.submit(self.sim.op_begin_batch)
                        try:
                            for tc in group:
                                obs = self._execute_tool_call(tc)
                                self.messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc.id,
                                        "content": str(obs),
                                    }
                                )
                        finally:
                            try:
                                self.sim.submit(self.sim.op_commit_batch)
                            except Exception as exc:
                                err_msg = f"Batch compile/reload failed: {exc}"
                                self.feed.log("ERROR", err_msg)
                                if self.messages and self.messages[-1].get("role") == "tool":
                                    self.messages[-1]["content"] += f"\n[ERROR] {err_msg}"
                        i = j
                        continue

                tc = calls[i]
                obs = self._execute_tool_call(tc)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(obs),
                    }
                )
                i += 1

        self.feed.log("ERROR", f"Stopped after reaching max_turns={self.max_turns}.")
        self.feed.set_status("IDLE (Max turns reached)")
        return "Reached max turn limit."
