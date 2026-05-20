import string

import regex as re


def normalize_answer(text: str) -> str:
    def lower(value: str) -> str:
        return value.lower()

    def remove_punc(value: str) -> str:
        return "".join(ch for ch in value if ch not in string.punctuation)

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    normalized = lower(text)
    normalized = remove_punc(normalized)
    normalized = remove_articles(normalized)
    normalized = white_space_fix(normalized)
    return normalized


def exact_match(prediction: str, gold: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(gold))


def clean_short_answer(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^\*+|\*+$", "", cleaned)
    cleaned = re.sub(r'^["\'`]+|["\'`]+$', "", cleaned)
    cleaned = cleaned.rstrip(".")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_final_answer(raw_output: str) -> str:
    text = raw_output.strip()
    if not text:
        return ""

    final_answers = re.findall(r"(?is)Final Answer\s*:\s*(.+?)(?=$|\n)", text)
    if final_answers:
        candidate = clean_short_answer(final_answers[-1])
        if candidate:
            return candidate

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return clean_short_answer(lines[-1])
