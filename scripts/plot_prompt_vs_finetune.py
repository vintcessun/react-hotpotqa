from argparse import ArgumentParser
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import exact_match  # noqa: E402
from src.utils import load_jsonl  # noqa: E402


console = Console()
METHODS = ["Standard", "CoT", "Act", "ReAct"]
METHOD_COLORS = {
    "Standard": "#4C72B0",
    "CoT": "#DD8452",
    "Act": "#55A868",
    "ReAct": "#C44E52",
}


def parse_args():
    parser = ArgumentParser(description="Plot prompt vs fine-tune EM bars for Figure 3-style reproduction.")
    parser.add_argument("--prompt-standard", type=Path, required=True)
    parser.add_argument("--prompt-cot", type=Path, required=True)
    parser.add_argument("--prompt-act", type=Path, required=True)
    parser.add_argument("--prompt-react", type=Path, required=True)
    parser.add_argument("--sft-standard", type=Path, required=True)
    parser.add_argument("--sft-cot", type=Path, required=True)
    parser.add_argument("--sft-act", type=Path, required=True)
    parser.add_argument("--sft-react", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Qwen2.5-3B HotPotQA Prompting vs LoRA SFT")
    parser.add_argument("--ylim", nargs=2, type=float, default=None)
    return parser.parse_args()


def infer_correct(record: dict) -> int | None:
    if "correct" in record:
        return int(bool(record.get("correct", False)))
    prediction = record.get("pred_answer") or record.get("prediction")
    gold = record.get("gold_answer") or record.get("answer")
    if prediction is None or gold is None:
        return None
    return exact_match(str(prediction), str(gold))


def summarize(path: Path, learning: str, method: str) -> dict | None:
    if not path.exists():
        console.print(f"[yellow]Warning:[/yellow] missing file skipped: {path}")
        return None
    records = load_jsonl(path)
    if not records:
        console.print(f"[yellow]Warning:[/yellow] empty file skipped: {path}")
        return None

    total = 0
    correct = 0
    for record in records:
        score = infer_correct(record)
        if score is None:
            continue
        total += 1
        correct += score
    if total == 0:
        console.print(f"[yellow]Warning:[/yellow] no valid samples skipped: {path}")
        return None
    return {
        "learning": learning,
        "method": method,
        "total": total,
        "correct": correct,
        "em": round(correct / total * 100, 1),
        "file": str(path),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["learning", "method", "total", "correct", "em", "file"])
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict], output: Path, title: str, ylim: list[float] | None) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    group_names = ["prompt", "finetune"]
    group_centers = [0, 1]
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    by_key = {(row["learning"], row["method"]): row for row in rows}
    for method, offset in zip(METHODS, offsets):
        xs = []
        ys = []
        labels = []
        for learning, center in zip(group_names, group_centers):
            row = by_key.get((learning, method))
            if row is None:
                continue
            xs.append(center + offset)
            ys.append(row["em"])
            labels.append(f"{row['em']:.1f}")
        bars = ax.bar(xs, ys, width=width, color=METHOD_COLORS[method], label=method)
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["Prompting", "LoRA SFT"])
    ax.set_ylabel("HotPotQA EM")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(title="Method")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    inputs = [
        ("prompt", "Standard", args.prompt_standard),
        ("prompt", "CoT", args.prompt_cot),
        ("prompt", "Act", args.prompt_act),
        ("prompt", "ReAct", args.prompt_react),
        ("finetune", "Standard", args.sft_standard),
        ("finetune", "CoT", args.sft_cot),
        ("finetune", "Act", args.sft_act),
        ("finetune", "ReAct", args.sft_react),
    ]
    rows = [row for row in (summarize(path, learning, method) for learning, method, path in inputs) if row is not None]
    if not rows:
        console.print("[red]Error:[/red] no valid result rows found.")
        return

    csv_path = args.output.with_suffix(".csv")
    write_csv(csv_path, rows)
    plot(rows, args.output, args.title, args.ylim)

    table = Table(title="Prompt vs Fine-tune")
    for column in ("learning", "method", "total", "correct", "em"):
        table.add_column(column)
    for row in rows:
        table.add_row(row["learning"], row["method"], str(row["total"]), str(row["correct"]), f"{row['em']:.1f}")
    console.print(table)
    console.print(f"PNG saved to: [bold cyan]{args.output}[/bold cyan]")
    console.print(f"CSV saved to: [bold cyan]{csv_path}[/bold cyan]")


if __name__ == "__main__":
    main()
