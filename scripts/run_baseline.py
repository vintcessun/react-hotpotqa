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

from src.evaluate import exact_match, extract_final_answer  # noqa: E402
from src.llm_client import generate_response  # noqa: E402
from src.prompts import build_cot_prompt, build_direct_prompt  # noqa: E402
from src.utils import call_with_retry, ensure_runtime_directories, load_jsonl  # noqa: E402


console = Console()
DEFAULT_INPUT = PROJECT_ROOT / "data" / "hotpotqa_dev_100.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Run Direct or CoT baseline on HotPotQA samples.")
    parser.add_argument("--method", choices=["direct", "cot"], required=True)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args()


def build_prompt(method: str, question: str) -> str:
    if method == "direct":
        return build_direct_prompt(question)
    if method == "cot":
        return build_cot_prompt(question)
    raise ValueError(f"Unsupported method: {method}")


def save_results(path: Path, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for result in results:
            f.write(orjson.dumps(result))
            f.write(b"\n")


def default_output_path(method: str, limit: int) -> Path:
    return DEFAULT_OUTPUT_DIR / f"baseline_{method}_{limit}.jsonl"


def main() -> None:
    args = parse_args()
    ensure_runtime_directories()

    output_path = args.output or default_output_path(args.method, args.limit)
    samples = load_jsonl(args.input, args.limit)

    results: list[dict] = []
    failed_count = 0

    for index, sample in enumerate(samples, start=1):
        prompt = build_prompt(args.method, sample["question"])

        try:
            raw_output = call_with_retry(generate_response, prompt)
            prediction = extract_final_answer(raw_output)
            em = exact_match(prediction, sample["answer"])
        except Exception as exc:
            raw_output = f"[ERROR] {exc}"
            prediction = ""
            em = 0
            failed_count += 1

        result = {
            "id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "prediction": prediction,
            "raw_output": raw_output,
            "em": em,
        }
        results.append(result)

        console.print(
            f"[{index}/{len(samples)}] method={args.method} "
            f"em={em} prediction={prediction!r}"
        )

    save_results(output_path, results)

    sample_count = len(results)
    em_score = sum(item["em"] for item in results) / sample_count if sample_count else 0.0

    table = Table(title="Baseline Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("sample count", str(sample_count))
    table.add_row("EM score", f"{em_score:.4f}")
    table.add_row("failed count", str(failed_count))
    table.add_row("output", str(output_path))
    console.print(table)

    if results:
        console.print(
            Panel(
                orjson.dumps(results[0], option=orjson.OPT_INDENT_2)
                .decode("utf-8")
                .encode("ascii", errors="backslashreplace")
                .decode("ascii"),
                title="First Result",
                border_style="green",
            )
        )


if __name__ == "__main__":
    main()
