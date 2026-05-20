from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_sft_model import extract_sft_answer  # noqa: E402


def main() -> None:
    cases = [
        ("Action 3: Finish[yes]", "react"),
        ("Finish: Terry Richardson is older than Annie Morton", "react"),
        ("Therefore, the answer is 4,000.", "react"),
        ("Final Answer: Arthur's Magazine", "cot"),
    ]

    for raw_output, method in cases:
        parsed = extract_sft_answer(raw_output, method)
        print(f"method={method} raw={raw_output!r} -> parsed={parsed!r}")


if __name__ == "__main__":
    main()
