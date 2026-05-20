from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import re
import sys

import matplotlib.pyplot as plt
import orjson
from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import exact_match  # noqa: E402


console = Console()

SC_METHODS = {"cot_sc", "cot_sc_to_react", "react_to_cot_sc"}
BASELINE_METHODS = {"cot", "react"}
METHOD_LABELS = {
    "cot_sc": "CoT-SC",
    "cot_sc_to_react": "CoT-SC -> ReAct",
    "react_to_cot_sc": "ReAct -> CoT-SC",
    "cot": "CoT",
    "react": "ReAct",
}
METHOD_COLORS = {
    "cot_sc": "#1f77b4",
    "cot_sc_to_react": "#ff7f0e",
    "react_to_cot_sc": "#2ca02c",
    "cot": "#d62728",
    "react": "#9467bd",
}


def parse_args():
    parser = ArgumentParser(description="Plot Self-Consistency curves from experiment results.")
    parser.add_argument("--files", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline-files", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path, default=None)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                records.append(orjson.loads(line))
    return records


def parse_k_from_filename(path: Path) -> int | None:
    match = re.search(r"(?:^|[_\-])k(\d+)(?:[_\-\.]|$)", path.name.lower())
    if match:
        return int(match.group(1))
    return None


def detect_method_from_name(path: Path) -> str:
    name = path.name.lower()
    for method in ("cot_sc_to_react", "react_to_cot_sc", "cot_sc", "react", "cot"):
        if method in name:
            return method
    return "unknown"


def summarize_jsonl(path: Path) -> dict | None:
    records = load_jsonl(path)
    if not records:
        console.print(f"[yellow]Warning:[/yellow] empty file skipped: {path}")
        return None

    method = records[0].get("method") or detect_method_from_name(path)
    num_samples = records[0].get("num_samples")
    if num_samples is None:
        num_samples = parse_k_from_filename(path)

    if method in SC_METHODS and num_samples is None:
        console.print(f"[yellow]Warning:[/yellow] missing num_samples, skipped: {path}")
        return None

    total = len(records)
    if "correct" in records[0]:
        correct = sum(int(bool(item.get("correct", False))) for item in records)
    else:
        correct = sum(
            exact_match(
                item.get("pred_answer") or item.get("prediction") or "",
                item.get("gold_answer") or "",
            )
            for item in records
        )
    em = correct / total if total else 0.0

    return {
        "method": method,
        "num_samples": num_samples,
        "total": total,
        "correct": correct,
        "em": em,
        "path": str(path),
    }


def summarize_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items()}
            method = (
                row.get("method")
                or row.get("Method")
                or detect_method_from_name(path)
            )
            num_samples_raw = row.get("num_samples") or row.get("Num Samples") or row.get("SC Samples")
            num_samples = int(num_samples_raw) if num_samples_raw not in ("", None) else parse_k_from_filename(path)

            total_raw = row.get("total") or row.get("Num Samples")
            correct_raw = row.get("correct") or row.get("Correct")
            em_raw = row.get("em") or row.get("EM")
            if total_raw in (None, "") or correct_raw in (None, "") or em_raw in (None, ""):
                continue

            if method in SC_METHODS and num_samples is None:
                console.print(f"[yellow]Warning:[/yellow] missing num_samples in csv row, skipped: {path}")
                continue

            rows.append(
                {
                    "method": method,
                    "num_samples": num_samples,
                    "total": int(float(total_raw)),
                    "correct": int(float(correct_raw)),
                    "em": float(em_raw),
                    "path": str(path),
                }
            )
    return rows


def collect_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        if path.suffix.lower() == ".csv":
            rows.extend(summarize_csv(path))
        else:
            result = summarize_jsonl(path)
            if result is not None:
                rows.append(result)
    return rows


def write_curve_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "num_samples", "total", "correct", "em"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "method": row["method"],
                    "num_samples": row["num_samples"] if row["num_samples"] is not None else "",
                    "total": row["total"],
                    "correct": row["correct"],
                    "em": f"{row['em']:.6f}",
                }
            )


def plot_curve(sc_rows: list[dict], baseline_rows: list[dict], output: Path, output_pdf: Path | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in sc_rows:
        grouped[row["method"]].append(row)

    for method in ("cot_sc", "cot_sc_to_react", "react_to_cot_sc"):
        method_rows = sorted(grouped.get(method, []), key=lambda item: item["num_samples"])
        if not method_rows:
            continue
        ax.plot(
            [row["num_samples"] for row in method_rows],
            [row["em"] for row in method_rows],
            marker="o",
            linewidth=2,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    for row in baseline_rows:
        method = row["method"]
        if method not in BASELINE_METHODS:
            continue
        ax.axhline(
            y=row["em"],
            linestyle="--",
            linewidth=2,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel("#CoT-SC trials")
    ax.set_ylabel("HotpotQA EM")
    ax.set_title("Self-Consistency Curves on HotpotQA")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    if output_pdf is not None:
        fig.savefig(output_pdf)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    sc_rows = [row for row in collect_rows(args.files) if row["method"] in SC_METHODS]
    baseline_rows = [row for row in collect_rows(args.baseline_files) if row["method"] in BASELINE_METHODS]

    if not sc_rows:
        raise ValueError("No valid SC rows found to plot.")

    csv_output = args.output.with_suffix(".csv")
    all_rows = sc_rows + baseline_rows
    write_curve_csv(csv_output, all_rows)
    plot_curve(sc_rows, baseline_rows, args.output, output_pdf=args.output_pdf)

    table = Table(title="SC Curve Data")
    table.add_column("method", style="cyan")
    table.add_column("num_samples", style="green")
    table.add_column("total", style="green")
    table.add_column("correct", style="green")
    table.add_column("em", style="green")
    for row in all_rows:
        table.add_row(
            row["method"],
            str(row["num_samples"]) if row["num_samples"] is not None else "-",
            str(row["total"]),
            str(row["correct"]),
            f"{row['em']:.4f}",
        )
    console.print(table)
    console.print(f"PNG saved to: [bold cyan]{args.output}[/bold cyan]")
    console.print(f"CSV saved to: [bold cyan]{csv_output}[/bold cyan]")
    if args.output_pdf is not None:
        console.print(f"PDF saved to: [bold cyan]{args.output_pdf}[/bold cyan]")


if __name__ == "__main__":
    main()
