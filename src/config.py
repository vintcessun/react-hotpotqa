import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = os.getenv("BASE_URL", "http://127.0.0.1:8857/v1")
    model_name: str = os.getenv("MODEL_NAME", "qwen2.5-vl-3b-128k")
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "512"))
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.0"))
    default_system_prompt: str = os.getenv(
        "DEFAULT_SYSTEM_PROMPT",
        "You are a helpful reasoning assistant.",
    )


SETTINGS = LLMConfig()

BASE_URL = SETTINGS.base_url
MODEL_NAME = SETTINGS.model_name
DEFAULT_MAX_TOKENS = SETTINGS.default_max_tokens
DEFAULT_TEMPERATURE = SETTINGS.default_temperature
DEFAULT_SYSTEM_PROMPT = SETTINGS.default_system_prompt
