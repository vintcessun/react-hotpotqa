from collections import OrderedDict

from src.evaluate import extract_final_answer
from src.prompts import build_cot_prompt, build_cot_prompt_with_evidence
from src.utils import call_with_retry, majority_vote


def sample_cot_sc(
    question: str,
    llm_client,
    num_samples: int = 10,
    temperature: float = 0.7,
    max_tokens: int = 512,
    evidence: str = "",
    cached_samples: list[dict] | None = None,
    on_sample=None,
):
    prompt = build_cot_prompt_with_evidence(question, evidence) if evidence.strip() else build_cot_prompt(question)
    samples: list[dict[str, str]] = list(cached_samples or [])[:num_samples]

    for sample_index in range(len(samples), num_samples):
        raw_response = call_with_retry(
            llm_client,
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed_answer = extract_final_answer(raw_response)
        sample = {
            "raw_response": raw_response,
            "parsed_answer": parsed_answer,
        }
        samples.append(sample)
        if on_sample is not None:
            on_sample(sample_index, sample)

    pred_answer, vote_counts = majority_vote([item["parsed_answer"] for item in samples])
    confidence = 0.0
    if samples and vote_counts:
        winning_key = next(iter(vote_counts))
        winning_count = max(vote_counts.values())
        confidence = winning_count / len(samples)
        if pred_answer:
            for normalized, count in vote_counts.items():
                if count == winning_count:
                    winning_key = normalized
                    break
    return {
        "prompt": prompt,
        "samples": samples,
        "vote_counts": vote_counts,
        "majority_answer": pred_answer,
        "confidence": confidence,
    }


def build_react_hint_from_cot_sc(cot_sc_result: dict, max_rationales: int = 3) -> str:
    lines = []
    majority_answer = cot_sc_result.get("majority_answer", "")
    if majority_answer:
        lines.append(f"CoT-SC majority answer: {majority_answer}")
    lines.append("CoT-SC sampled responses:")
    for index, sample in enumerate(cot_sc_result.get("samples", [])[:max_rationales], start=1):
        lines.append(f"[{index}] parsed_answer={sample['parsed_answer']}")
        lines.append(sample["raw_response"])
    return "\n".join(lines)


def summarize_react_evidence(trajectory: list[dict], max_steps: int = 7) -> str:
    lines = []
    for step in trajectory[:max_steps]:
        action = step.get("action", "")
        observation = step.get("observation", "")
        if action:
            lines.append(f"Step {step['step']} Action: {action}")
        if observation:
            lines.append(f"Step {step['step']} Observation: {observation}")
    return "\n".join(lines)
