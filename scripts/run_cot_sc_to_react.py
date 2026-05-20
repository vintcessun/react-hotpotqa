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

from src.evaluate import exact_match  # noqa: E402
from src.llm_client import generate_response  # noqa: E402
from src.react_agent import ReActAgent  # noqa: E402
from src.self_consistency import build_react_hint_from_cot_sc, sample_cot_sc  # noqa: E402
from src.utils import (  # noqa: E402
    append_jsonl_record,
    cache_completed_samples,
    cache_stage_result,
    default_cache_path,
    ensure_runtime_directories,
    load_cache_records,
    load_existing_results,
    load_jsonl,
    set_random_seed,
    write_jsonl_records,
)


console = Console()
DEFAULT_INPUT = PROJECT_ROOT / "data" / "hotpotqa_dev_100.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "cot_sc_to_react_results_full.jsonl"


def parse_args():
    parser = ArgumentParser(description="Run CoT-SC then ReAct on HotPotQA.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Kept for compatibility; resume is the default.")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing output/cache and rerun from scratch.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--react-temperature", type=float, default=0.0)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--always-run-react", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--cache-file", type=Path, default=None)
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
    set_random_seed(args.seed)

    if args.overwrite and args.output.exists():
        args.output.unlink()

    cache_path = args.cache_file or default_cache_path(args.output)
    if args.overwrite and cache_path.exists():
        cache_path.unlink()
    cache_records = load_cache_records(cache_path)
    samples = load_jsonl(args.input, args.limit)
    existing_records, existing_by_id = load_existing_results(args.output)
    completed_by_id = {
        record["id"]: record
        for record in existing_records
        if record.get("failed_reason") is None
    }
    if existing_records and len(completed_by_id) != len(existing_records):
        write_jsonl_records(args.output, list(completed_by_id.values()))
    existing_by_id = completed_by_id

    react_agent = ReActAgent(
        llm_client=generate_response,
        max_steps=7,
        topk=3,
        temperature=args.react_temperature,
    )

    for index, sample in enumerate(samples, start=1):
        existing_record = existing_by_id.get(sample["id"])
        if existing_record is not None and existing_record.get("failed_reason") is None:
            console.print(f"[{index}/{len(samples)}] skip existing id={sample['id']}")
            continue

        failed_reason = None
        react_used = False
        react_result = {"used": False, "trajectory": [], "raw_response": "", "parsed_answer": ""}

        try:
            cached_samples = cache_completed_samples(cache_records, sample["id"], "cot_sc")

            def on_sample(sample_index: int, cached_sample: dict) -> None:
                cache_record = {
                    "id": sample["id"],
                    "stage": "cot_sc",
                    "sample_index": sample_index,
                    "raw_response": cached_sample["raw_response"],
                    "parsed_answer": cached_sample["parsed_answer"],
                    "temperature": args.temperature,
                    "num_samples": args.num_samples,
                }
                append_jsonl_record(cache_path, cache_record)
                cache_records.append(cache_record)

            cot_sc_result = sample_cot_sc(
                sample["question"],
                generate_response,
                num_samples=args.num_samples,
                temperature=args.temperature,
                cached_samples=cached_samples,
                on_sample=on_sample,
            )
            majority_answer = cot_sc_result["majority_answer"]
            confidence = cot_sc_result["confidence"]
            should_run_react = (
                args.always_run_react
                or not majority_answer
                or confidence < args.confidence_threshold
            )

            pred_answer = majority_answer
            if should_run_react:
                react_used = True
                cached_react_result = cache_stage_result(cache_records, sample["id"], "react")
                if cached_react_result is not None:
                    agent_result = cached_react_result
                else:
                    hint = build_react_hint_from_cot_sc(cot_sc_result)
                    agent_result = react_agent.run(sample["question"], sample["context"], extra_hint=hint)
                    cache_record = {
                        "id": sample["id"],
                        "stage": "react",
                        "result": agent_result,
                        "react_temperature": args.react_temperature,
                    }
                    append_jsonl_record(cache_path, cache_record)
                    cache_records.append(cache_record)
                react_result = {
                    "used": True,
                    "trajectory": agent_result["trajectory"],
                    "raw_response": agent_result.get("raw_response", ""),
                    "parsed_answer": agent_result.get("prediction"),
                }
                pred_answer = agent_result.get("prediction") or majority_answer
                if agent_result.get("failed_reason") is not None and not pred_answer:
                    failed_reason = agent_result["failed_reason"]
        except KeyboardInterrupt:
            console.print("\nInterrupted. Existing output/cache has been kept; rerun the same command to continue.")
            raise
        except Exception as exc:
            console.print(
                f"[{index}/{len(samples)}] error id={sample['id']}: {exc}. "
                "No result record was written; rerun will retry this sample.",
                style="red",
            )
            continue

        em = exact_match(pred_answer, sample["answer"]) if pred_answer else 0
        record = {
            "id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "pred_answer": pred_answer,
            "prediction": pred_answer,
            "correct": bool(em),
            "em": em,
            "method": "cot_sc_to_react",
            "cot_sc": {
                "samples": cot_sc_result["samples"],
                "vote_counts": cot_sc_result["vote_counts"],
                "majority_answer": cot_sc_result["majority_answer"],
                "confidence": cot_sc_result["confidence"],
            },
            "react": react_result,
            "num_samples": args.num_samples,
            "temperature": args.temperature,
            "react_temperature": args.react_temperature,
            "cache_file": str(cache_path),
            "failed_reason": failed_reason,
        }
        append_jsonl_record(args.output, record)
        existing_by_id[record["id"]] = record
        console.print(f"[{index}/{len(samples)}] em={em} react_used={react_used} pred_answer={pred_answer!r}")

    final_records = [existing_by_id[s["id"]] for s in samples if s["id"] in existing_by_id]
    sample_count = len(final_records)
    em_score = sum(item["em"] for item in final_records) / sample_count if sample_count else 0.0
    failed_count = sum(1 for item in final_records if item.get("failed_reason") is not None)

    table = Table(title="CoT-SC -> ReAct Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("sample count", str(sample_count))
    table.add_row("EM score", f"{em_score:.4f}")
    table.add_row("failed count", str(failed_count))
    table.add_row("output path", str(args.output))
    console.print(table)
    if final_records:
        console.print(Panel(safe_preview(final_records[0]), title="First Result", border_style="green"))


if __name__ == "__main__":
    main()
