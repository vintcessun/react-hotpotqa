from typing import Any

from datasets import Dataset, load_dataset


def load_hotpotqa(split: str = "validation") -> Dataset:
    """Load the HotPotQA distractor split from Hugging Face."""
    try:
        dataset = load_dataset("hotpot_qa", "distractor", split=split)
    except Exception as exc:
        print(
            "[Dataset Error] Failed to load HotPotQA "
            f"(name='hotpot_qa', config='distractor', split='{split}'): {exc}"
        )
        raise

    return dataset


def prepare_samples(dataset: Dataset, limit: int | None = 100) -> list[dict[str, Any]]:
    """Keep only the fields needed for later Direct / CoT / ReAct experiments."""
    samples: list[dict[str, Any]] = []

    iterable = dataset.select(range(min(limit, len(dataset)))) if limit is not None else dataset

    for item in iterable:
        samples.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
                "context": item["context"],
                "supporting_facts": item["supporting_facts"],
            }
        )

    return samples
