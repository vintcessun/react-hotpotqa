from argparse import ArgumentParser
from pathlib import Path
import sys

import orjson
from rich.console import Console


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


console = Console()


def parse_args():
    parser = ArgumentParser(description="Select presentation cases from result files.")
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--cot", type=Path, required=True)
    parser.add_argument("--act", type=Path, required=True)
    parser.add_argument("--react", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                item = orjson.loads(line)
                records[item["id"]] = item
    return records


def truncate(text: str | None, max_chars: int = 500) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def format_record(record: dict) -> list[str]:
    lines = [
        f"- id: `{record['id']}`",
        f"- question: {record['question']}",
        f"- gold_answer: {record['gold_answer']}",
        f"- prediction: {record.get('prediction')}",
        f"- failed_reason: {record.get('failed_reason')}",
    ]
    trajectory = record.get("trajectory", [])
    for step in trajectory:
        lines.append(
            f"- step {step['step']}: action=`{step.get('action', '')}` observation=`{truncate(step.get('observation', ''))}`"
        )
    return lines


def pick_cases(
    direct: dict[str, dict],
    cot: dict[str, dict],
    act: dict[str, dict],
    react: dict[str, dict],
) -> dict[str, list[dict]]:
    categories = {
        "Direct wrong, ReAct correct": [],
        "CoT wrong, ReAct correct": [],
        "Act wrong, ReAct correct": [],
        "ReAct wrong": [],
        "ReAct failed": [],
    }

    for sample_id, react_record in react.items():
        direct_record = direct.get(sample_id)
        cot_record = cot.get(sample_id)
        act_record = act.get(sample_id)

        if react_record.get("failed_reason") is not None and len(categories["ReAct failed"]) < 3:
            categories["ReAct failed"].append(react_record)

        if react_record.get("em") == 0 and len(categories["ReAct wrong"]) < 3:
            categories["ReAct wrong"].append(react_record)

        if (
            direct_record is not None
            and direct_record.get("em") == 0
            and react_record.get("em") == 1
            and len(categories["Direct wrong, ReAct correct"]) < 3
        ):
            categories["Direct wrong, ReAct correct"].append(react_record)

        if (
            cot_record is not None
            and cot_record.get("em") == 0
            and react_record.get("em") == 1
            and len(categories["CoT wrong, ReAct correct"]) < 3
        ):
            categories["CoT wrong, ReAct correct"].append(react_record)

        if (
            act_record is not None
            and act_record.get("em") == 0
            and react_record.get("em") == 1
            and len(categories["Act wrong, ReAct correct"]) < 3
        ):
            categories["Act wrong, ReAct correct"].append(react_record)

    return categories


def write_cases(path: Path, categories: dict[str, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Cases For PPT", ""]
    for title, records in categories.items():
        lines.append(f"## {title}")
        lines.append("")
        if not records:
            lines.append("No cases found.")
            lines.append("")
            continue
        for record in records:
            lines.extend(format_record(record))
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    direct = load_jsonl(args.direct)
    cot = load_jsonl(args.cot)
    act = load_jsonl(args.act)
    react = load_jsonl(args.react)

    categories = pick_cases(direct, cot, act, react)
    write_cases(args.output, categories)
    console.print(f"Cases saved to: [bold cyan]{args.output}[/bold cyan]")


if __name__ == "__main__":
    main()
