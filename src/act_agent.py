from collections.abc import Callable
from typing import Any

import regex as re

from src.retriever import BM25Retriever


ACT_SYSTEM_PROMPT = (
    "You are an action-only agent for HotPotQA-style question answering. "
    "Do not output thoughts, explanations, or Markdown. "
    "Output exactly one action line per step. "
    "Allowed actions: Search[entity], Lookup[string], Finish[answer]. "
    "Finish action must always include the final answer inside brackets, e.g. Finish[yes]. "
    "Never output plain Finish. "
    "Stop immediately after the Action line."
)

ACT_FEW_SHOT_EXAMPLES = """Example 1:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Action 1: Search[Scott Derrickson]
Observation 1: Scott Derrickson is an American director, screenwriter and producer.
Action 2: Search[Ed Wood]
Observation 2: Ed Wood was an American filmmaker, actor, writer, producer, and director.
Action 3: Finish[yes]

Example 2:
Question: Which magazine was started first Arthur's Magazine or First for Women?
Action 1: Search[Arthur's Magazine]
Observation 1: Arthur's Magazine was an American literary periodical published from 1844 to 1846.
Action 2: Search[First for Women]
Observation 2: First for Women is a woman's magazine. The magazine was started in 1989.
Action 3: Finish[Arthur's Magazine]

Example 3:
Question: What profession do Nicholas Ray and Elia Kazan have in common?
Action 1: Search[Nicholas Ray]
Observation 1: Nicholas Ray was an American film director, screenwriter, and actor.
Action 2: Search[Elia Kazan]
Observation 2: Elia Kazan was an American film and theatre director, producer, screenwriter and actor.
Action 3: Finish[director, screenwriter, actor]

Example 4:
Question: Aside from the Apple Remote, what other device can control the program Apple Remote was originally designed to interact with?
Action 1: Search[Apple Remote]
Observation 1: The Apple Remote is a remote control introduced by Apple. It was originally designed to control the Front Row media center program.
Action 2: Search[Front Row]
Observation 2: Could not find Front Row. Similar results include Front Row (software).
Action 3: Search[Front Row (software)]
Observation 3: Front Row is a discontinued media center software application. It can be controlled by an Apple Remote or the keyboard function keys.
Action 4: Finish[keyboard function keys]"""


class ActAgent:
    def __init__(
        self,
        llm_client: Callable[..., str],
        max_steps: int = 7,
        topk: int = 3,
        save_prompt: bool = False,
    ):
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.topk = topk
        self.save_prompt = save_prompt

    def run(self, question: str, context) -> dict[str, Any]:
        retriever = BM25Retriever(context)
        trajectory: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            prompt = self._build_prompt(question, trajectory, step)
            raw_output = self.llm_client(
                prompt,
                temperature=0.0,
                max_tokens=256,
                system_prompt=ACT_SYSTEM_PROMPT,
            )

            parsed = self._parse_or_repair(prompt, raw_output, step)
            if parsed is None:
                step_record = self._make_step_record(step, raw_output, "", "", prompt)
                trajectory.append(step_record)
                return {
                    "prediction": None,
                    "trajectory": trajectory,
                    "failed_reason": "invalid_action",
                }

            action_type, action_arg, final_raw_output = parsed
            action_repr = f"{action_type}[{action_arg}]" if action_arg else action_type

            if action_type == "Finish":
                step_record = self._make_step_record(step, final_raw_output, action_repr, "", prompt)
                trajectory.append(step_record)
                prediction = action_arg.strip()
                return {
                    "prediction": prediction or None,
                    "trajectory": trajectory,
                    "failed_reason": None if prediction else "invalid_action",
                }

            if action_type == "Search":
                results = retriever.search(action_arg, topk=self.topk)
                observation = self._format_search_observation(action_arg, results)
            elif action_type == "Lookup":
                observation = retriever.lookup(action_arg)
            else:
                observation = ""

            step_record = self._make_step_record(step, final_raw_output, action_repr, observation, prompt)
            trajectory.append(step_record)

        return {
            "prediction": None,
            "trajectory": trajectory,
            "failed_reason": "max_steps_exceeded",
        }

    def _make_step_record(
        self,
        step: int,
        raw_output: str,
        action: str,
        observation: str,
        prompt: str,
    ) -> dict[str, Any]:
        record = {
            "step": step,
            "raw_output": raw_output,
            "action": action,
            "observation": observation,
        }
        if self.save_prompt:
            record["prompt"] = prompt
        return record

    def _build_prompt(self, question: str, trajectory: list[dict[str, Any]], step: int) -> str:
        parts = [
            "Follow the format exactly. Do not use Markdown.",
            "Do not output Thought lines.",
            "Output exactly one action line per step.",
            "Allowed actions: Search[entity], Lookup[string], Finish[answer].",
            "Finish action must always include the final answer inside brackets, e.g. Finish[yes].",
            "Never output plain Finish.",
            f"Only produce Action {step}.",
            "Stop immediately after the Action line.",
            ACT_FEW_SHOT_EXAMPLES,
            f"Question: {question}",
        ]

        for item in trajectory:
            parts.append(f"Action {item['step']}: {item['action']}")
            parts.append(f"Observation {item['step']}: {item['observation']}")

        parts.append(f"Action {step}:")
        return "\n\n".join(parts)

    def _parse_or_repair(
        self,
        prompt: str,
        raw_output: str,
        step: int,
    ) -> tuple[str, str, str] | None:
        parsed = self._parse_action_output(raw_output)
        if parsed is not None:
            return (*parsed, raw_output)

        repair_prompt = self._build_repair_prompt(prompt, raw_output, step)
        repaired_output = self.llm_client(
            repair_prompt,
            temperature=0.0,
            max_tokens=96,
            system_prompt=ACT_SYSTEM_PROMPT,
        )
        repaired = self._parse_action_output(repaired_output)
        if repaired is None:
            return None

        combined_output = raw_output + "\n[REPAIRED]\n" + repaired_output
        return (*repaired, combined_output)

    def _build_repair_prompt(self, prompt: str, raw_output: str, step: int) -> str:
        return (
            "Rewrite the invalid output into a valid action-only step.\n"
            f"Output only one line: Action {step}: Search[...] or Lookup[...] or Finish[...]\n"
            "Finish action must include the answer inside brackets.\n"
            "Do not output anything else.\n\n"
            "Original prompt:\n"
            f"{prompt}\n\n"
            "Invalid output:\n"
            f"{raw_output}"
        )

    def _parse_action_output(self, text: str) -> tuple[str, str] | None:
        cleaned = text.strip()
        if not cleaned:
            return None

        bracket_action = re.search(
            r"(?is)(?:Action(?:\s+\d+)?:\s*)?(Search|Lookup|Finish)\[(.*?)\]",
            cleaned,
        )
        if bracket_action is not None:
            action_type = bracket_action.group(1).title()
            action_arg = bracket_action.group(2).strip()
            if action_arg:
                return action_type, action_arg

        plain_finish = re.search(r"(?is)(?:Action(?:\s+\d+)?:\s*)?Finish\b", cleaned)
        if plain_finish is not None:
            return "Finish", ""

        return None

    def _format_search_observation(self, query: str, results: list[dict[str, Any]]) -> str:
        if not results:
            return f"Could not find {query}."

        lines = []
        for index, item in enumerate(results, start=1):
            lines.append(f"[{index}] {item['title']}: {item['text']}")
        return "\n".join(lines)
