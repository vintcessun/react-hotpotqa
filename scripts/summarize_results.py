from argparse import ArgumentParser
from pathlib import Path
import csv
import sys

import orjson
from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


console = Console()


def parse_args():
    parser = ArgumentParser(description="Summarize result jsonl files.")
    parser.add_argument("--files", nargs="+", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                records.append(orjson.loads(line))
    return records


def detect_method(path: Path) -> str:
    name = path.name.lower()
    for method in (
        "cot_sc_to_react",
        "react_to_cot_sc",
        "cot_sc",
        "direct",
        "cot",
        "react",
        "act",
    ):
        if method in name:
            return method
    return "unknown"


def summarize_file(path: Path) -> dict:
    records = load_jsonl(path)
    num_samples = len(records)
    correct = sum(int(item.get("em", int(bool(item.get("correct", False))))) for item in records)
    failed_count = sum(1 for item in records if item.get("failed_reason") is not None)
    em = correct / num_samples if num_samples else 0.0
    sc_samples = records[0].get("num_samples") if records else None
    return {
        "Method": detect_method(path),
        "Num Samples": num_samples,
        "Correct": correct,
        "EM": em,
        "Failed Count": failed_count,
        "SC Samples": sc_samples,
        "Path": str(path),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Method", "Num Samples", "Correct", "EM", "Failed Count", "SC Samples", "Path"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| Method | Num Samples | Correct | EM | Failed Count | SC Samples | Path |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['Method']} | {row['Num Samples']} | {row['Correct']} | "
            f"{row['EM']:.4f} | {row['Failed Count']} | {row['SC Samples'] if row['SC Samples'] is not None else ''} | {row['Path']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = [summarize_file(path) for path in args.files]

    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows)

    table = Table(title="Summary")
    for column in ("Method", "Num Samples", "Correct", "EM", "Failed Count"):
        table.add_column(column, style="cyan" if column == "Method" else "green")
    for row in rows:
        table.add_row(
            row["Method"],
            str(row["Num Samples"]),
            str(row["Correct"]),
            f"{row['EM']:.4f}",
            str(row["Failed Count"]),
        )
    console.print(table)
    console.print(f"CSV saved to: [bold cyan]{args.output_csv}[/bold cyan]")
    console.print(f"Markdown saved to: [bold cyan]{args.output_md}[/bold cyan]")


if __name__ == "__main__":
    main()
