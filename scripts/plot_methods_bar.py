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
METHOD_ORDER = ["Standard", "CoT", "Act", "ReAct"]
METHOD_COLORS = {
    "Standard": "#4C72B0",
    "CoT": "#DD8452",
    "Act": "#55A868",
    "ReAct": "#C44E52",
}


def parse_args():
    parser = ArgumentParser(description="Plot a simple HotPotQA EM bar chart from four jsonl result files.")
    parser.add_argument("--standard", type=Path, default=None)
    parser.add_argument("--cot", type=Path, default=None)
    parser.add_argument("--act", type=Path, default=None)
    parser.add_argument("--react", type=Path, default=None)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--ylim", nargs=2, type=float, default=None, metavar=("YMIN", "YMAX"))
    return parser.parse_args()


def infer_correct(record: dict, method: str, path: Path, index: int) -> int | None:
    if "correct" in record:
        return int(bool(record.get("correct", False)))

    prediction = record.get("pred_answer")
    if prediction is None:
        prediction = record.get("prediction")

    gold_answer = record.get("gold_answer")
    if gold_answer is None:
        gold_answer = record.get("answer")

    if prediction is None or gold_answer is None:
        console.print(
            f"[yellow]Warning:[/yellow] skipped one sample in {method} from {path} at row {index} "
            "because prediction/gold_answer is missing."
        )
        return None

    return exact_match(str(prediction), str(gold_answer))


def summarize_method(method: str, path: Path | None) -> dict | None:
    if path is None:
        console.print(f"[yellow]Warning:[/yellow] missing file argument for {method}, skipped.")
        return None
    if not path.exists():
        console.print(f"[yellow]Warning:[/yellow] file not found for {method}: {path}")
        return None

    try:
        records = load_jsonl(path)
    except Exception as exc:
        console.print(f"[yellow]Warning:[/yellow] failed to read {path}: {exc}")
        return None

    if not records:
        console.print(f"[yellow]Warning:[/yellow] empty jsonl for {method}: {path}")
        return None

    total = 0
    correct = 0
    for index, record in enumerate(records, start=1):
        score = infer_correct(record, method, path, index)
        if score is None:
            continue
        total += 1
        correct += int(score)

    if total == 0:
        console.print(f"[yellow]Warning:[/yellow] no valid scored samples for {method}: {path}")
        return None

    em = round(correct / total * 100, 1)
    return {
        "method": method,
        "total": total,
        "correct": correct,
        "em": em,
        "file": str(path),
    }


def resolve_title(rows: list[dict], model_name: str, dataset: str, custom_title: str | None) -> str:
    if custom_title:
        return custom_title

    totals = sorted({row["total"] for row in rows})
    if len(totals) > 1:
        console.print(
            f"[yellow]Warning:[/yellow] methods have different sample counts {totals}; "
            f"title will use N={max(totals)}."
        )
    sample_count = max(totals) if totals else 0
    return f"{model_name} Prompting on {dataset} (N={sample_count})"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "total", "correct", "em", "file"])
        writer.writeheader()
        writer.writerows(rows)


def plot_bar(rows: list[dict], output_path: Path, title: str, ylim: tuple[float, float] | None) -> None:
    x_labels = [row["method"] for row in rows]
    values = [row["em"] for row in rows]
    colors = [METHOD_COLORS.get(row["method"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    bars = ax.bar(x_labels, values, color=colors)
    ax.set_title(title)
    ax.set_xlabel("Method")
    ax.set_ylabel("EM")
    ax.set_ylim(bottom=0)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    requested = [
        ("Standard", args.standard),
        ("CoT", args.cot),
        ("Act", args.act),
        ("ReAct", args.react),
    ]

    rows = []
    for method, path in requested:
        row = summarize_method(method, path)
        if row is not None:
            rows.append(row)

    if not rows:
        console.print("[red]Error:[/red] no valid method results found, nothing to plot.")
        return

    rows.sort(key=lambda item: METHOD_ORDER.index(item["method"]))
    title = resolve_title(rows, args.model_name, args.dataset, args.title)
    csv_path = args.output.with_suffix(".csv")

    write_csv(csv_path, rows)
    plot_bar(rows, args.output, title, tuple(args.ylim) if args.ylim else None)

    table = Table(title="Method EM Summary")
    table.add_column("Method", style="cyan")
    table.add_column("Total", style="green")
    table.add_column("Correct", style="green")
    table.add_column("EM", style="green")
    for row in rows:
        table.add_row(row["method"], str(row["total"]), str(row["correct"]), f"{row['em']:.1f}")
    console.print(table)
    console.print(f"PNG saved to: [bold cyan]{args.output}[/bold cyan]")
    console.print(f"CSV saved to: [bold cyan]{csv_path}[/bold cyan]")


if __name__ == "__main__":
    main()
