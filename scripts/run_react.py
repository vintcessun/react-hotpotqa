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

from src.config import BASE_URL, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, MODEL_NAME  # noqa: E402
from src.evaluate import exact_match  # noqa: E402
from src.llm_factory import create_llm_client  # noqa: E402
from src.react_agent import ReActAgent  # noqa: E402
from src.utils import append_jsonl_record, ensure_runtime_directories, load_existing_results, load_jsonl  # noqa: E402


console = Console()
DEFAULT_INPUT = PROJECT_ROOT / "data" / "hotpotqa_dev_100.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "react_results_5.jsonl"


def parse_args():
    parser = ArgumentParser(description="Run the simplified ReAct loop on HotPotQA.")
    parser.add_argument("--backend", choices=["openai", "hf"], default="openai")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--model-name-or-path", default="models/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=7)
    parser.add_argument("--topk", type=int, default=3)
    return parser.parse_args()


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

    samples = load_jsonl(args.input, limit=args.limit)
    _, existing_by_id = load_existing_results(args.output)
    llm_client = create_llm_client(
        backend=args.backend,
        base_url=args.base_url,
        model_name=args.model_name,
        model_name_or_path=args.model_name_or_path,
        adapter_dir=str(args.adapter_dir) if args.adapter_dir else None,
        load_in_4bit=args.load_in_4bit,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    agent = ReActAgent(
        llm_client=llm_client,
        max_steps=args.max_steps,
        topk=args.topk,
        temperature=args.temperature,
    )

    for index, sample in enumerate(samples, start=1):
        if sample["id"] in existing_by_id:
            console.print(
                f"[{index}/{len(samples)}] skip existing id={sample['id']}"
            )
            continue

        agent_result = agent.run(sample["question"], sample["context"])
        prediction = agent_result["prediction"] or ""
        em = exact_match(prediction, sample["answer"]) if prediction else 0

        record = {
            "id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "prediction": agent_result["prediction"],
            "trajectory": agent_result["trajectory"],
            "em": em,
            "failed_reason": agent_result["failed_reason"],
        }
        append_jsonl_record(args.output, record)
        existing_by_id[record["id"]] = record

        console.print(
            f"[{index}/{len(samples)}] em={em} "
            f"failed_reason={record['failed_reason']} "
            f"prediction={record['prediction']!r}"
        )

    final_records = [existing_by_id[sample["id"]] for sample in samples if sample["id"] in existing_by_id]
    sample_count = len(final_records)
    em_score = sum(item["em"] for item in final_records) / sample_count if sample_count else 0.0
    failed_count = sum(1 for item in final_records if item["failed_reason"] is not None)

    table = Table(title="ReAct Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("sample count", str(sample_count))
    table.add_row("EM score", f"{em_score:.4f}")
    table.add_row("failed count", str(failed_count))
    table.add_row("output path", str(args.output))
    console.print(table)

    if final_records:
        console.print(
            Panel(
                safe_preview(final_records[0]),
                title="First Result",
                border_style="green",
            )
        )


if __name__ == "__main__":
    main()
