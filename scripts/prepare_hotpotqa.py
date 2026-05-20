from argparse import ArgumentParser
from pathlib import Path
import sys

import orjson
from rich.console import Console
from rich.panel import Panel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_hotpotqa, prepare_samples  # noqa: E402
from src.utils import ensure_runtime_directories  # noqa: E402


console = Console()
OUTPUT_PATH = PROJECT_ROOT / "data" / "hotpotqa_dev_100.jsonl"
DEFAULT_LIMIT = 100


def parse_args():
    parser = ArgumentParser(description="Prepare HotPotQA samples and save them as jsonl.")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def save_jsonl(path: Path, samples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for sample in samples:
            f.write(orjson.dumps(sample))
            f.write(b"\n")


def make_console_safe_json(sample: dict) -> str:
    """Escape non-ASCII chars to avoid Windows console encoding issues."""
    preview = orjson.dumps(sample, option=orjson.OPT_INDENT_2).decode("utf-8")
    return preview.encode("ascii", errors="backslashreplace").decode("ascii")


def main() -> None:
    args = parse_args()
    ensure_runtime_directories()

    dataset = load_hotpotqa(split=args.split)
    sample_limit = None if args.limit == -1 else args.limit
    samples = prepare_samples(dataset, limit=sample_limit)
    save_jsonl(args.output, samples)

    console.print(f"Samples prepared: [bold green]{len(samples)}[/bold green]")
    console.print(f"Saved to: [bold cyan]{args.output}[/bold cyan]")
    console.print(
        Panel(
            make_console_safe_json(samples[0]),
            title="First Sample",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
