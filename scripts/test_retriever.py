from argparse import ArgumentParser
from pathlib import Path
import sys

import orjson
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import BM25Retriever  # noqa: E402


console = Console()
DEFAULT_INPUT = PROJECT_ROOT / "data" / "hotpotqa_dev_100.jsonl"


def parse_args():
    parser = ArgumentParser(description="Test the simplified BM25 retriever on one HotPotQA sample.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--topk", type=int, default=3)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    samples: list[dict] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                samples.append(orjson.loads(line))
    return samples


def to_safe_text(text: str) -> str:
    return text.encode("ascii", errors="backslashreplace").decode("ascii")


def main() -> None:
    args = parse_args()
    samples = load_jsonl(args.input)

    if args.index < 0 or args.index >= len(samples):
        raise IndexError(f"Index {args.index} is out of range for {len(samples)} samples.")

    sample = samples[args.index]
    retriever = BM25Retriever(sample["context"])
    results = retriever.search(sample["question"], topk=args.topk)

    console.print(Panel(to_safe_text(sample["question"]), title="Question", border_style="cyan"))
    console.print(Panel(to_safe_text(sample["answer"]), title="Gold Answer", border_style="green"))

    table = Table(title="Retrieved Documents")
    table.add_column("rank", style="cyan")
    table.add_column("title", style="magenta")
    table.add_column("score", style="green")
    table.add_column("text preview", style="white")

    for rank, item in enumerate(results, start=1):
        table.add_row(
            str(rank),
            to_safe_text(item["title"]),
            f"{item['score']:.4f}",
            to_safe_text(item["text"]),
        )

    console.print(table)


if __name__ == "__main__":
    main()
