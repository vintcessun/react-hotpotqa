from argparse import ArgumentParser
from pathlib import Path
import re
import sys

import orjson
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE  # noqa: E402
from src.evaluate import clean_short_answer, exact_match, extract_final_answer  # noqa: E402
from src.llm_factory import create_llm_client  # noqa: E402
from src.utils import append_jsonl_record, load_existing_results, load_jsonl  # noqa: E402


console = Console()
METHODS = ("standard", "cot", "act", "react")


def parse_args():
    parser = ArgumentParser(description="Evaluate a base model plus LoRA adapter on HotPotQA.")
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def system_prompt(method: str) -> str:
    if method == "standard":
        return "Answer HotPotQA questions with a short final answer."
    if method == "cot":
        return "Answer HotPotQA questions by giving concise reasoning and a final answer."
    if method == "act":
        return "Answer HotPotQA questions using Action, Observation, and Finish lines. Do not output Thought lines."
    return "Answer HotPotQA questions using Thought, Action, Observation, and Finish lines."


def build_messages(method: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(method)},
        {"role": "user", "content": f"Question: {question}"},
    ]


def _cleanup_extracted_answer(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"^[`*_#>\-\s]+|[`*_#>\-\s]+$", "", cleaned)
    cleaned = re.sub(r"^(?:Action\s*\d*\s*:\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:Finish(?:\s+line)?\s*:\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:Answer\s*:\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:Explanation\s*:\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(?:Therefore|So),?\s+the\s+answer\s+is\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return clean_short_answer(cleaned)


def _extract_last_match(pattern: str, text: str) -> str:
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not matches:
        return ""
    if isinstance(matches[-1], tuple):
        candidate = next((item for item in reversed(matches[-1]) if item), "")
    else:
        candidate = matches[-1]
    return _cleanup_extracted_answer(candidate)


def extract_sft_answer(raw_output: str, method: str) -> str:
    text = raw_output.strip()
    if not text:
        return ""

    if method in {"standard", "cot"}:
        for pattern in (
            r"Final\s+Answer\s*:\s*(.+?)(?=$|\n)",
            r"Answer\s*:\s*(.+?)(?=$|\n)",
            r"Therefore,\s+the\s+answer\s+is\s+(.+?)(?=$|\n)",
            r"So\s+the\s+answer\s+is\s+(.+?)(?=$|\n)",
        ):
            candidate = _extract_last_match(pattern, text)
            if candidate:
                return candidate
        return extract_final_answer(text)

    for pattern in (
        r"Final\s+Answer\s*:\s*(.+?)(?=$|\n)",
        r"Finish\s*\[\s*(.+?)\s*\]",
        r"Action\s*\d+\s*:\s*Finish\s*\[\s*(.+?)\s*\]",
        r"Finish\s*:\s*(.+?)(?=$|\n)",
        r"Action\s*:\s*Finish\s+(.+?)(?=$|\n)",
        r"Action\s*\d+\s*:\s*Finish\s+(.+?)(?=$|\n)",
        r"Therefore,\s+the\s+answer\s+is\s+(.+?)(?=$|\n)",
        r"So\s+the\s+answer\s+is\s+(.+?)(?=$|\n)",
    ):
        candidate = _extract_last_match(pattern, text)
        if candidate:
            return candidate

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return _cleanup_extracted_answer(lines[-1])
def safe_preview(record: dict) -> str:
    return (
        orjson.dumps(record, option=orjson.OPT_INDENT_2)
        .decode("utf-8")
        .encode("ascii", errors="backslashreplace")
        .decode("ascii")
    )


def main() -> None:
    args = parse_args()
    samples = load_jsonl(args.input, args.limit)
    if args.overwrite and args.output.exists():
        args.output.unlink()
    _, existing_by_id = load_existing_results(args.output)
    llm_client = create_llm_client(
        backend="hf",
        model_name_or_path=args.model_name_or_path,
        adapter_dir=str(args.adapter_dir),
        load_in_4bit=args.load_in_4bit,
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
    )

    for index, sample in enumerate(samples, start=1):
        if sample["id"] in existing_by_id:
            console.print(f"[{index}/{len(samples)}] skip existing id={sample['id']}")
            continue

        try:
            raw_output = llm_client(
                prompt=f"Question: {sample['question']}",
                system_prompt=system_prompt(args.method),
                temperature=args.temperature,
                max_tokens=args.max_new_tokens,
            )
            pred_answer = extract_sft_answer(raw_output, args.method)
            em = exact_match(pred_answer, sample["answer"]) if pred_answer else 0
            failed_reason = None
        except KeyboardInterrupt:
            console.print("\nInterrupted. Existing output has been kept; rerun the same command to continue.")
            raise
        except Exception as exc:
            console.print(f"[{index}/{len(samples)}] error id={sample['id']}: {exc}", style="red")
            continue

        record = {
            "id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "pred_answer": pred_answer,
            "prediction": pred_answer,
            "raw_output": raw_output,
            "correct": bool(em),
            "em": em,
            "method": f"sft_{args.method}",
            "adapter_dir": str(args.adapter_dir),
            "failed_reason": failed_reason,
        }
        append_jsonl_record(args.output, record)
        existing_by_id[record["id"]] = record
        console.print(f"[{index}/{len(samples)}] em={em} pred_answer={pred_answer!r}")

    final_records = [existing_by_id[sample["id"]] for sample in samples if sample["id"] in existing_by_id]
    sample_count = len(final_records)
    em_score = sum(item.get("em", 0) for item in final_records) / sample_count if sample_count else 0.0
    failed_count = sum(1 for item in final_records if item.get("failed_reason") is not None)

    table = Table(title=f"SFT {args.method} Summary")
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
