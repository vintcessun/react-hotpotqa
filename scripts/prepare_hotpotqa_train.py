from argparse import ArgumentParser
from pathlib import Path
import sys

import orjson
from rich.console import Console
from rich.panel import Panel
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import prepare_samples  # noqa: E402
from src.utils import ensure_runtime_directories  # noqa: E402


console = Console()
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "hotpotqa_train_3000.jsonl"


def parse_args():
    parser = ArgumentParser(description="Prepare HotPotQA train split samples for SFT data construction.")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for record in records:
            f.write(orjson.dumps(record))
            f.write(b"\n")


def safe_preview(record: dict) -> str:
    return (
        orjson.dumps(record, option=orjson.OPT_INDENT_2)
        .decode("utf-8")
        .encode("ascii", errors="backslashreplace")
        .decode("ascii")
    )


def main() -> None:
    args = parse_args()
    ensure_runtime_directories()

    try:
        dataset = load_dataset("hotpot_qa", "distractor", split="train")
    except Exception as exc:
        console.print(f"[red]Failed to load HotPotQA train split:[/red] {exc}")
        raise
    sample_limit = None if args.limit == -1 else args.limit
    samples = prepare_samples(dataset, limit=sample_limit)
    save_jsonl(args.output, samples)

    console.print(f"Train samples prepared: [bold green]{len(samples)}[/bold green]")
    console.print(f"Saved to: [bold cyan]{args.output}[/bold cyan]")
    if samples:
        console.print(Panel(safe_preview(samples[0]), title="First Train Sample", border_style="green"))


if __name__ == "__main__":
    main()
