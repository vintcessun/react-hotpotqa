from __future__ import annotations

from src.config import BASE_URL, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, MODEL_NAME
from src.hf_llm_client import HFLlmClient
from src.llm_client import OpenAILlmClient


def create_llm_client(
    backend: str,
    base_url: str | None = None,
    model_name: str | None = None,
    model_name_or_path: str | None = None,
    adapter_dir: str | None = None,
    load_in_4bit: bool = False,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
):
    normalized_backend = backend.lower()
    if normalized_backend == "openai":
        client = OpenAILlmClient(
            base_url=base_url or BASE_URL,
            model_name=model_name or MODEL_NAME,
        )
        return client.generate_response

    if normalized_backend == "hf":
        if not model_name_or_path:
            raise ValueError("backend=hf requires --model-name-or-path")
        client = HFLlmClient(
            model_name_or_path=model_name_or_path,
            adapter_dir=adapter_dir,
            load_in_4bit=load_in_4bit,
            temperature=temperature,
            max_new_tokens=max_tokens,
        )
        return client.generate_response

    raise ValueError(f"Unsupported backend: {backend}")
