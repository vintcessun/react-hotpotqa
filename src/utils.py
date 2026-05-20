from collections import OrderedDict
from pathlib import Path
import random
import time

import orjson

from src.evaluate import normalize_answer


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_runtime_directories() -> None:
    """Create runtime directories used by later experiments."""
    for dirname in ("data", "outputs", "logs"):
        (PROJECT_ROOT / dirname).mkdir(parents=True, exist_ok=True)


def set_random_seed(seed: int | None) -> None:
    if seed is not None:
        random.seed(seed)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    effective_limit = None if limit == -1 else limit
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                records.append(orjson.loads(line))
            if effective_limit is not None and len(records) >= effective_limit:
                break
    return records


def load_existing_results(path: Path) -> tuple[list[dict], dict[str, dict]]:
    if not path.exists():
        return [], {}

    records = load_jsonl(path)
    return records, {item["id"]: item for item in records}


def append_jsonl_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        f.write(orjson.dumps(record))
        f.write(b"\n")
        f.flush()


def write_jsonl_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for record in records:
            f.write(orjson.dumps(record))
            f.write(b"\n")
        f.flush()


def default_cache_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.cache.jsonl")


def load_cache_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return load_jsonl(path)


def cache_completed_samples(records: list[dict], sample_id: str, stage: str) -> list[dict]:
    indexed: dict[int, dict] = {}
    for record in records:
        if record.get("id") != sample_id or record.get("stage") != stage:
            continue
        sample_index = record.get("sample_index")
        if sample_index is None:
            continue
        indexed[int(sample_index)] = {
            "raw_response": record.get("raw_response", ""),
            "parsed_answer": record.get("parsed_answer", ""),
        }
    return [indexed[index] for index in sorted(indexed)]


def cache_stage_result(records: list[dict], sample_id: str, stage: str) -> dict | None:
    result = None
    for record in records:
        if record.get("id") == sample_id and record.get("stage") == stage:
            result = record.get("result")
    return result


def majority_vote(answers: list[str]) -> tuple[str, dict[str, int]]:
    normalized_to_info: OrderedDict[str, dict[str, object]] = OrderedDict()

    for answer in answers:
        normalized = normalize_answer(answer)
        if normalized not in normalized_to_info:
            normalized_to_info[normalized] = {"original": answer, "count": 0}
        normalized_to_info[normalized]["count"] = int(normalized_to_info[normalized]["count"]) + 1

    if not normalized_to_info:
        return "", {}

    best_normalized = ""
    best_count = -1
    for normalized, info in normalized_to_info.items():
        count = int(info["count"])
        if count > best_count:
            best_normalized = normalized
            best_count = count

    vote_counts = {normalized: int(info["count"]) for normalized, info in normalized_to_info.items()}
    pred_answer = str(normalized_to_info[best_normalized]["original"])
    return pred_answer, vote_counts


def call_with_retry(
    fn,
    *args,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    **kwargs,
):
    last_exc = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            time.sleep(retry_delay)
    raise last_exc
