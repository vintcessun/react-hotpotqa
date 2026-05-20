from argparse import ArgumentParser
from collections import OrderedDict
from pathlib import Path
import sys

import orjson
from rich.console import Console
from rich.panel import Panel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_jsonl  # noqa: E402


console = Console()
METHODS = ("standard", "cot", "act", "react")


def parse_args():
    parser = ArgumentParser(description="Build Standard/CoT/Act/ReAct SFT chat JSONL from HotPotQA train data.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def context_to_title_sentences(context: dict | list) -> dict[str, list[str]]:
    if isinstance(context, dict):
        titles = context.get("title", [])
        sentence_groups = context.get("sentences", [])
        return {str(title): [str(sentence).strip() for sentence in sentences] for title, sentences in zip(titles, sentence_groups)}

    title_to_sentences: dict[str, list[str]] = {}
    for item in context:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            title_to_sentences[str(item[0])] = [str(sentence).strip() for sentence in item[1]]
    return title_to_sentences


def supporting_pairs(sample: dict) -> list[tuple[str, int]]:
    facts = sample.get("supporting_facts", {})
    if isinstance(facts, dict):
        titles = facts.get("title", [])
        sent_ids = facts.get("sent_id", [])
        return [(str(title), int(sent_id)) for title, sent_id in zip(titles, sent_ids)]

    pairs = []
    for item in facts:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((str(item[0]), int(item[1])))
    return pairs


def collect_evidence(sample: dict) -> OrderedDict[str, list[str]]:
    title_to_sentences = context_to_title_sentences(sample.get("context", {}))
    grouped: OrderedDict[str, list[str]] = OrderedDict()
    for title, sent_id in supporting_pairs(sample):
        sentences = title_to_sentences.get(title, [])
        if sent_id < 0 or sent_id >= len(sentences):
            continue
        grouped.setdefault(title, []).append(sentences[sent_id].strip())
    return grouped


def format_observation(sentences: list[str], max_chars: int = 900) -> str:
    text = " ".join(sentence.strip() for sentence in sentences if sentence.strip())
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def build_standard_answer(sample: dict) -> str:
    return f"Final Answer: {sample['answer']}"


def build_cot_answer(sample: dict) -> str:
    evidence = collect_evidence(sample)
    lines = ["Let's think step by step."]
    if evidence:
        index = 1
        for sentences in evidence.values():
            for sentence in sentences:
                lines.append(f"Evidence {index}: {sentence}")
                index += 1
    else:
        lines.append("Evidence 1: The supporting facts indicate the answer directly.")
    lines.append(f"Therefore, the answer is {sample['answer']}.")
    lines.append(f"Final Answer: {sample['answer']}")
    return "\n".join(lines)


def build_act_answer(sample: dict) -> str:
    evidence = collect_evidence(sample)
    lines = []
    step = 1
    for title, sentences in evidence.items():
        lines.append(f"Action {step}: Search[{title}]")
        lines.append(f"Observation {step}: {format_observation(sentences)}")
        step += 1
    lines.append(f"Action {step}: Finish[{sample['answer']}]")
    return "\n".join(lines)


def build_react_answer(sample: dict) -> str:
    evidence = collect_evidence(sample)
    lines = []
    step = 1
    for title, sentences in evidence.items():
        if step == 1:
            thought = f"I need to search for {title}."
        else:
            thought = f"Now I need to search for {title}."
        lines.append(f"Thought {step}: {thought}")
        lines.append(f"Action {step}: Search[{title}]")
        lines.append(f"Observation {step}: {format_observation(sentences)}")
        step += 1
    lines.append(f"Thought {step}: Based on the evidence, the answer is {sample['answer']}.")
    lines.append(f"Action {step}: Finish[{sample['answer']}]")
    return "\n".join(lines)


def system_prompt(method: str) -> str:
    if method == "standard":
        return "Answer HotPotQA questions with a short final answer."
    if method == "cot":
        return "Answer HotPotQA questions by giving concise reasoning and a final answer."
    if method == "act":
        return "Answer HotPotQA questions using Action, Observation, and Finish lines. Do not output Thought lines."
    return "Answer HotPotQA questions using Thought, Action, Observation, and Finish lines."


def assistant_content(method: str, sample: dict) -> str:
    builders = {
        "standard": build_standard_answer,
        "cot": build_cot_answer,
        "act": build_act_answer,
        "react": build_react_answer,
    }
    return builders[method](sample)


def to_chat_record(method: str, sample: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt(method)},
            {"role": "user", "content": f"Question: {sample['question']}"},
            {"role": "assistant", "content": assistant_content(method, sample)},
        ]
    }


def safe_preview(record: dict) -> str:
    return (
        orjson.dumps(record, option=orjson.OPT_INDENT_2)
        .decode("utf-8")
        .encode("ascii", errors="backslashreplace")
        .decode("ascii")
    )


def main() -> None:
    args = parse_args()
    samples = load_jsonl(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    first_record = None
    with args.output.open("wb") as f:
        for sample in samples:
            record = to_chat_record(args.method, sample)
            if first_record is None:
                first_record = record
            f.write(orjson.dumps(record))
            f.write(b"\n")
            count += 1

    console.print(f"SFT records written: [bold green]{count}[/bold green]")
    console.print(f"Method: [bold cyan]{args.method}[/bold cyan]")
    console.print(f"Saved to: [bold cyan]{args.output}[/bold cyan]")
    if first_record is not None:
        console.print(Panel(safe_preview(first_record), title="First SFT Record", border_style="green"))


if __name__ == "__main__":
    main()
