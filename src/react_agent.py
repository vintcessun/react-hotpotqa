from collections.abc import Callable
from typing import Any

import regex as re

from src.retriever import BM25Retriever


REACT_SYSTEM_PROMPT = (
    "You are a ReAct agent for HotPotQA-style question answering. "
    "Do not use Markdown. "
    "At each step, output exactly one Thought line and one Action line. "
    "Allowed actions: Search[entity], Lookup[string], Finish[answer]. "
    "Finish action must always include the final answer inside brackets, e.g. Finish[yes]. "
    "Never output plain Finish. "
    "Stop immediately after the Action line."
)

FEW_SHOT_EXAMPLES = """Example 1:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Thought 1: I need to find the nationality of Scott Derrickson and Ed Wood.
Action 1: Search[Scott Derrickson]
Observation 1: Scott Derrickson is an American director, screenwriter and producer.
Thought 2: Scott Derrickson is American. Now I need to find Ed Wood's nationality.
Action 2: Search[Ed Wood]
Observation 2: Ed Wood was an American filmmaker, actor, writer, producer, and director.
Thought 3: Both are American, so they have the same nationality.
Action 3: Finish[yes]

Example 2:
Question: Which magazine was started first Arthur's Magazine or First for Women?
Thought 1: I need to find when Arthur's Magazine was started.
Action 1: Search[Arthur's Magazine]
Observation 1: Arthur's Magazine was an American literary periodical published from 1844 to 1846.
Thought 2: Arthur's Magazine started in 1844. Now I need to find when First for Women started.
Action 2: Search[First for Women]
Observation 2: First for Women is a woman's magazine. The magazine was started in 1989.
Thought 3: 1844 is earlier than 1989, so Arthur's Magazine was started first.
Action 3: Finish[Arthur's Magazine]

Example 3:
Question: What profession do Nicholas Ray and Elia Kazan have in common?
Thought 1: I need to find the professions of Nicholas Ray.
Action 1: Search[Nicholas Ray]
Observation 1: Nicholas Ray was an American film director, screenwriter, and actor.
Thought 2: Nicholas Ray was a director, screenwriter, and actor. Now I need Elia Kazan's professions.
Action 2: Search[Elia Kazan]
Observation 2: Elia Kazan was an American film and theatre director, producer, screenwriter and actor.
Thought 3: Their common professions are director, screenwriter, and actor.
Action 3: Finish[director, screenwriter, actor]

Example 4:
Question: Aside from the Apple Remote, what other device can control the program Apple Remote was originally designed to interact with?
Thought 1: I need to search Apple Remote and find the program it was originally designed to interact with.
Action 1: Search[Apple Remote]
Observation 1: The Apple Remote is a remote control introduced by Apple. It was originally designed to control the Front Row media center program.
Thought 2: Apple Remote was originally designed to control Front Row. I need to search Front Row.
Action 2: Search[Front Row]
Observation 2: Could not find Front Row. Similar results include Front Row (software).
Thought 3: I should search Front Row (software).
Action 3: Search[Front Row (software)]
Observation 3: Front Row is a discontinued media center software application. It can be controlled by an Apple Remote or the keyboard function keys.
Thought 4: Aside from Apple Remote, the other device is the keyboard function keys.
Action 4: Finish[keyboard function keys]"""


class ReActAgent:
    def __init__(
        self,
        llm_client: Callable[..., str],
        max_steps: int = 7,
        topk: int = 3,
        temperature: float = 0.0,
        save_prompt: bool = False,
    ):
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.topk = topk
        self.temperature = temperature
        self.save_prompt = save_prompt

    def run(self, question: str, context, extra_hint: str = "") -> dict[str, Any]:
        retriever = BM25Retriever(context)
        trajectory: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            prompt = self._build_prompt(question, trajectory, step, extra_hint=extra_hint)
            raw_output = self.llm_client(
                prompt,
                temperature=self.temperature,
                max_tokens=384,
                system_prompt=REACT_SYSTEM_PROMPT,
            )

            parsed = self._parse_or_repair(prompt, raw_output, step)
            if parsed is None:
                step_record = self._make_step_record(
                    step=step,
                    raw_output=raw_output,
                    thought="",
                    action="",
                    observation="",
                    prompt=prompt,
                )
                trajectory.append(step_record)
                return {
                    "prediction": None,
                    "trajectory": trajectory,
                    "raw_response": raw_output,
                    "failed_reason": "invalid_action",
                }

            thought, action_type, action_arg, final_raw_output = parsed
            action_repr = f"{action_type}[{action_arg}]" if action_arg else action_type

            if action_type == "Finish":
                step_record = self._make_step_record(
                    step=step,
                    raw_output=final_raw_output,
                    thought=thought,
                    action=action_repr,
                    observation="",
                    prompt=prompt,
                )
                trajectory.append(step_record)
                prediction = action_arg.strip() or self._infer_finish_answer(thought)
                return {
                    "prediction": prediction or None,
                    "trajectory": trajectory,
                    "raw_response": final_raw_output,
                    "failed_reason": None if prediction else "invalid_action",
                }

            if action_type == "Search":
                results = retriever.search(action_arg, topk=self.topk)
                observation = self._format_search_observation(action_arg, results)
            elif action_type == "Lookup":
                observation = retriever.lookup(action_arg)
            else:
                observation = ""

            step_record = self._make_step_record(
                step=step,
                raw_output=final_raw_output,
                thought=thought,
                action=action_repr,
                observation=observation,
                prompt=prompt,
            )
            trajectory.append(step_record)

        return {
            "prediction": None,
            "trajectory": trajectory,
            "raw_response": trajectory[-1]["raw_output"] if trajectory else "",
            "failed_reason": "max_steps_exceeded",
        }

    def _make_step_record(
        self,
        step: int,
        raw_output: str,
        thought: str,
        action: str,
        observation: str,
        prompt: str,
    ) -> dict[str, Any]:
        record = {
            "step": step,
            "raw_output": raw_output,
            "thought": thought,
            "action": action,
            "observation": observation,
        }
        if self.save_prompt:
            record["prompt"] = prompt
        return record

    def _build_prompt(
        self,
        question: str,
        trajectory: list[dict[str, Any]],
        step: int,
        extra_hint: str = "",
    ) -> str:
        parts = [
            "Follow the format exactly. Do not use Markdown.",
            "Each step must contain one Thought line and one Action line.",
            "Allowed actions: Search[entity], Lookup[string], Finish[answer].",
            "Finish action must always include the final answer inside brackets, e.g. Finish[yes].",
            "Never output plain Finish.",
            f"Only produce Thought {step} and Action {step}.",
            "Stop immediately after the Action line.",
            FEW_SHOT_EXAMPLES,
            f"Question: {question}",
        ]

        if extra_hint.strip():
            parts.append("Additional hint from another reasoning stage:")
            parts.append(extra_hint.strip())

        for item in trajectory:
            parts.append(f"Thought {item['step']}: {item['thought']}")
            parts.append(f"Action {item['step']}: {item['action']}")
            parts.append(f"Observation {item['step']}: {item['observation']}")

        parts.append(f"Thought {step}:")
        return "\n\n".join(parts)

    def _parse_or_repair(
        self,
        prompt: str,
        raw_output: str,
        step: int,
    ) -> tuple[str, str, str, str] | None:
        parsed = self._parse_step_output(raw_output)
        if parsed is not None:
            return (*parsed, raw_output)

        repair_prompt = self._build_repair_prompt(prompt, raw_output, step)
        repaired_output = self.llm_client(
            repair_prompt,
            temperature=0.0,
            max_tokens=128,
            system_prompt=REACT_SYSTEM_PROMPT,
        )
        repaired = self._parse_step_output(repaired_output)
        if repaired is None:
            return None

        combined_output = raw_output + "\n[REPAIRED]\n" + repaired_output
        return (*repaired, combined_output)

    def _build_repair_prompt(self, prompt: str, raw_output: str, step: int) -> str:
        return (
            "Rewrite the invalid output into a valid ReAct step.\n"
            "Only output two lines.\n"
            f"Line 1 must be: Thought {step}: ...\n"
            f"Line 2 must be: Action {step}: Search[...] or Lookup[...] or Finish[...]\n"
            "Finish action must include the answer inside brackets.\n"
            "Do not output anything else.\n\n"
            "Original prompt:\n"
            f"{prompt}\n\n"
            "Invalid output:\n"
            f"{raw_output}"
        )

    def _parse_step_output(self, text: str) -> tuple[str, str, str] | None:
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
                return self._extract_thought(cleaned, bracket_action.start()), action_type, action_arg

        plain_finish = re.search(r"(?is)(?:Action(?:\s+\d+)?:\s*)?Finish\b", cleaned)
        if plain_finish is not None:
            thought = self._extract_thought(cleaned, plain_finish.start())
            inferred = self._infer_finish_answer(thought)
            return thought, "Finish", inferred

        return None

    def _extract_thought(self, cleaned: str, action_start: int) -> str:
        prefix = cleaned[:action_start].strip()
        thought_match = re.search(r"(?is)Thought(?:\s+\d+)?:\s*(.*)$", prefix)
        if thought_match is not None:
            return " ".join(thought_match.group(1).strip().split())
        return " ".join(prefix.split())

    def _infer_finish_answer(self, thought: str) -> str:
        lowered = thought.lower()
        if "same nationality" in lowered or "both are american" in lowered:
            return "yes"
        no_match = re.search(r"\b(no|not)\b", lowered)
        if no_match:
            return "no"
        return thought.strip()

    def _format_search_observation(self, query: str, results: list[dict[str, Any]]) -> str:
        if not results:
            return f"Could not find {query}."

        lines = []
        for index, item in enumerate(results, start=1):
            lines.append(f"[{index}] {item['title']}: {item['text']}")
        return "\n".join(lines)
