from pathlib import Path
import sys
import traceback

from rich.console import Console
from rich.panel import Panel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import generate_response  # noqa: E402
from src.utils import ensure_runtime_directories  # noqa: E402


console = Console()
TEST_PROMPT = "Who is the president of the United States?"


def main() -> None:
    ensure_runtime_directories()

    console.print(Panel(TEST_PROMPT, title="Prompt", border_style="cyan"))
    response = generate_response(TEST_PROMPT)
    console.print(Panel(response, title="Model Response", border_style="green"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        console.print_exception(show_locals=False)
        traceback.print_exc()
        raise
