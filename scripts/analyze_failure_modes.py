from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import sys

import orjson


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import exact_match  # noqa: E402
from src.utils import load_jsonl  # noqa: E402


HARD_CATEGORIES = [
    "success_correct",
    "format_error",
    "step_limit",
    "search_failed",
    "parse_error",
    "other",
]

SOFT_CATEGORIES = [
    "hallucination",
    "reasoning_error",
    "answer_extraction_error",
]

REVIEW_CATEGORIES = SOFT_CATEGORIES + ["other"]


def parse_args():
    parser = ArgumentParser(description="Analyze CoT/ReAct failure modes from existing output JSONL files.")
    parser.add_argument("--cot", type=Path, required=True)
    parser.add_argument("--react", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--review-jsonl", type=Path, required=True)
    return parser.parse_args()


def infer_em(record: dict) -> int:
    if "em" in record:
        return int(record["em"])
    prediction = record.get("prediction") or record.get("pred_answer") or ""
    gold = record.get("gold_answer") or record.get("answer") or ""
    return exact_match(str(prediction), str(gold))


def latest_react_raw_output(record: dict) -> str:
    trajectory = record.get("trajectory") or []
    if trajectory:
        for step in reversed(trajectory):
            raw_output = step.get("raw_output")
            if raw_output:
                return str(raw_output)
    return str(record.get("raw_output") or "")


def latest_react_observation(record: dict) -> str:
    trajectory = record.get("trajectory") or []
    if trajectory:
        for step in reversed(trajectory):
            observation = step.get("observation")
            if observation:
                return str(observation)
    return ""


def classify_cot(record: dict) -> tuple[str, str | None]:
    em = infer_em(record)
    if em == 1:
        return "success_correct", None

    raw_output = str(record.get("raw_output") or "")
    prediction = str(record.get("prediction") or record.get("pred_answer") or "").strip()

    if not prediction:
        return "parse_error", "answer_extraction_error"

    lowered = raw_output.lower()
    if "final answer:" in lowered and prediction and prediction not in raw_output:
        return "parse_error", "answer_extraction_error"

    return "other", "reasoning_error"


def classify_react(record: dict) -> tuple[str, str | None]:
    em = infer_em(record)
    if em == 1:
        return "success_correct", None

    failed_reason = str(record.get("failed_reason") or "").lower()
    prediction = str(record.get("prediction") or record.get("pred_answer") or "").strip()
    raw_output = latest_react_raw_output(record)
    observation = latest_react_observation(record).lower()
    trajectory = record.get("trajectory") or []

    if "max_steps" in failed_reason:
        return "step_limit", None

    if "invalid_action" in failed_reason:
        return "format_error", None

    if any(
        marker in observation
        for marker in (
            "could not find",
            "no current page",
            "no more results",
        )
    ):
        return "search_failed", None

    if not prediction:
        if "finish[" in raw_output.lower() or "finish:" in raw_output.lower():
            return "parse_error", "answer_extraction_error"
        return "parse_error", None

    if not trajectory:
        return "format_error", "reasoning_error"

    return "other", "reasoning_error"


def summarize(method: str, records: list[dict]) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    review_rows: list[dict] = []
    for record in records:
        if method == "cot":
            hard, soft = classify_cot(record)
        else:
            hard, soft = classify_react(record)
        rows.append(
            {
                "method": method,
                "id": record.get("id"),
                "hard_category": hard,
                "soft_category": soft or "",
                "em": infer_em(record),
            }
        )
        if soft in REVIEW_CATEGORIES or hard == "other":
            review_rows.append(
                {
                    "method": method,
                    "id": record.get("id"),
                    "question": record.get("question"),
                    "gold_answer": record.get("gold_answer") or record.get("answer"),
                    "prediction": record.get("prediction") or record.get("pred_answer"),
                    "em": infer_em(record),
                    "hard_category": hard,
                    "soft_category": soft,
                    "raw_output": record.get("raw_output", ""),
                    "trajectory": record.get("trajectory"),
                    "failed_reason": record.get("failed_reason"),
                }
            )
    return rows, review_rows


def percentages(counter: Counter, total: int) -> dict[str, str]:
    return {
        key: f"{counter.get(key, 0)} ({(counter.get(key, 0) / total * 100):.1f}%)" if total else "0 (0.0%)"
        for key in HARD_CATEGORIES + SOFT_CATEGORIES
    }


def write_csv(path: Path, method_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "category_type", "category", "count", "percent"],
        )
        writer.writeheader()
        for row in method_rows:
            writer.writerow(row)


def write_review_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for row in rows:
            f.write(orjson.dumps(row))
            f.write(b"\n")


def build_markdown(
    cot_path: Path,
    react_path: Path,
    cot_total: int,
    react_total: int,
    cot_counter: Counter,
    react_counter: Counter,
    cot_soft_counter: Counter,
    react_soft_counter: Counter,
) -> str:
    cot_pct = percentages(cot_counter + cot_soft_counter, cot_total)
    react_pct = percentages(react_counter + react_soft_counter, react_total)

    lines = [
        "# Failure Analysis",
        "",
        "## 数据来源",
        f"- CoT: `{cot_path}`",
        f"- ReAct: `{react_path}`",
        "- 本次统计优先基于同一批 HotPotQA 样本的现有输出文件。",
        "",
        "## 样本数量",
        f"- CoT: {cot_total}",
        f"- ReAct: {react_total}",
        "",
        "## 自动统计说明",
        "- `success_correct / format_error / step_limit / search_failed / parse_error` 视为自动统计的硬指标。",
        "- `hallucination / reasoning_error / answer_extraction_error` 目前仅能作为待人工复核的软标签候选。",
        "- 当前仓库没有逐步人工标注的失败原因字段，因此无法直接无争议复现论文式人工 Failure Analysis 比例。",
        "",
        "## CoT vs ReAct 对比",
        "",
        "| Category | CoT | ReAct | Type |",
        "|---|---:|---:|---|",
    ]

    for category in HARD_CATEGORIES:
        lines.append(f"| {category} | {cot_pct[category]} | {react_pct[category]} | auto |")
    for category in SOFT_CATEGORIES:
        lines.append(f"| {category} | {cot_pct[category]} | {react_pct[category]} | manual-review-needed |")

    lines.extend(
        [
            "",
            "## 是否足够替换 PPT 当前 Table 2",
            "- 可以替换成一版“项目内自动失败分析 + 人工复核待办”的 Table 2。",
            "- 不能直接声称复现论文中类似 `56% / 23%` 的人工失败类型比例，除非再做人工标注。",
            "",
            "## 当前数据的局限",
            "- CoT 输出只有 `raw_output / prediction / gold_answer / em`，没有证据对齐字段，因此无法可靠自动判断 hallucination 与 reasoning_error。",
            "- ReAct 输出有 `trajectory / failed_reason`，可以较可靠地抓出 `format_error / step_limit / search_failed`，但 hallucination 与 reasoning_error 仍需要人工复核。",
            "- 如果需要严格论文风格 Table 2，建议从 `review jsonl` 中抽样逐条人工标注。",
            "",
            "## 结论",
            "- 当前项目数据可以支持一版保守、可复现的失败分析。",
            "- 当前项目数据无法直接支持论文中精细人工错误比例，需要改为“论文引用 + 本项目自动统计 + 人工复核样例”。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cot_records = load_jsonl(args.cot, limit=-1)
    react_records = load_jsonl(args.react, limit=-1)

    cot_rows, cot_review = summarize("cot", cot_records)
    react_rows, react_review = summarize("react", react_records)

    cot_counter = Counter(row["hard_category"] for row in cot_rows)
    react_counter = Counter(row["hard_category"] for row in react_rows)
    cot_soft_counter = Counter(row["soft_category"] for row in cot_rows if row["soft_category"])
    react_soft_counter = Counter(row["soft_category"] for row in react_rows if row["soft_category"])

    csv_rows: list[dict] = []
    for method, total, hard_counter, soft_counter in (
        ("cot", len(cot_rows), cot_counter, cot_soft_counter),
        ("react", len(react_rows), react_counter, react_soft_counter),
    ):
        for category in HARD_CATEGORIES:
            count = hard_counter.get(category, 0)
            csv_rows.append(
                {
                    "method": method,
                    "category_type": "auto",
                    "category": category,
                    "count": count,
                    "percent": f"{(count / total * 100):.1f}" if total else "0.0",
                }
            )
        for category in SOFT_CATEGORIES:
            count = soft_counter.get(category, 0)
            csv_rows.append(
                {
                    "method": method,
                    "category_type": "manual-review-needed",
                    "category": category,
                    "count": count,
                    "percent": f"{(count / total * 100):.1f}" if total else "0.0",
                }
            )

    markdown = build_markdown(
        cot_path=args.cot,
        react_path=args.react,
        cot_total=len(cot_rows),
        react_total=len(react_rows),
        cot_counter=cot_counter,
        react_counter=react_counter,
        cot_soft_counter=cot_soft_counter,
        react_soft_counter=react_soft_counter,
    )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown, encoding="utf-8")
    write_csv(args.output_csv, csv_rows)
    write_review_jsonl(args.review_jsonl, cot_review + react_review)

    print(markdown)
    print(f"CSV saved to: {args.output_csv}")
    print(f"Review JSONL saved to: {args.review_jsonl}")


if __name__ == "__main__":
    main()
