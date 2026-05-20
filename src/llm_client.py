from openai import APIConnectionError, APIError, OpenAI

from src.config import (
    BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    MODEL_NAME,
)


class OpenAILlmClient:
    def __init__(
        self,
        base_url: str = BASE_URL,
        model_name: str = MODEL_NAME,
        api_key: str = "EMPTY",
    ) -> None:
        self.base_url = base_url
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate_response(
        self,
        prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:
        """Generate a plain-text response from the configured OpenAI-compatible backend."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except APIConnectionError as exc:
            print(f"[LLM Connection Error] Failed to reach {self.base_url}: {exc}")
            raise
        except APIError as exc:
            print(f"[LLM API Error] Request failed for model '{self.model_name}': {exc}")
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


default_client = OpenAILlmClient()


def generate_response(
    prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    return default_client.generate_response(
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
    )
