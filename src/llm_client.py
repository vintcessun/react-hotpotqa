from openai import APIConnectionError, APIError, OpenAI

from src.config import (
    BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    MODEL_NAME,
)


client = OpenAI(
    base_url=BASE_URL,
    api_key="EMPTY",
)


def generate_response(
    prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Generate a plain-text response from the configured local model."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except APIConnectionError as exc:
        print(f"[LLM Connection Error] Failed to reach {BASE_URL}: {exc}")
        raise
    except APIError as exc:
        print(f"[LLM API Error] Request failed for model '{MODEL_NAME}': {exc}")
        raise
    except Exception as exc:
        print(f"[LLM Unexpected Error] Unexpected failure during generation: {exc}")
        raise

    message = response.choices[0].message.content if response.choices else ""
    if isinstance(message, list):
        text_parts = []
        for item in message:
            if getattr(item, "type", None) == "text":
                text_parts.append(getattr(item, "text", ""))
        return "".join(text_parts).strip()

    return (message or "").strip()
