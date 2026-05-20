from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import DEFAULT_MAX_TOKENS, DEFAULT_SYSTEM_PROMPT, DEFAULT_TEMPERATURE


def _resolve_dtype(dtype: str | torch.dtype) -> str | torch.dtype:
    if not isinstance(dtype, str):
        return dtype
    normalized = dtype.lower()
    if normalized == "auto":
        return "auto"
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[normalized]


def _infer_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


class HFLlmClient:
    def __init__(
        self,
        model_name_or_path: str,
        adapter_dir: str | Path | None = None,
        device_map: str | dict = "auto",
        dtype: str | torch.dtype = "auto",
        load_in_4bit: bool = False,
        max_new_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = 0.9,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.adapter_dir = str(adapter_dir) if adapter_dir else None
        self.device_map = device_map if torch.cuda.is_available() else None
        self.requested_dtype = dtype
        self.torch_dtype = _resolve_dtype(dtype)
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.compute_dtype = _infer_compute_dtype()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization_config = None
        if self.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                device_map=self.device_map,
                torch_dtype=None if self.load_in_4bit else self.torch_dtype,
                quantization_config=quantization_config,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load model with AutoModelForCausalLM. "
                "For HotPotQA text inference, prefer a text-only checkpoint such as "
                "'Qwen/Qwen2.5-3B-Instruct' or your local 'models/Qwen2.5-3B-Instruct'."
            ) from exc

        if self.adapter_dir:
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)

        self.model.eval()
        device = getattr(self.model, "device", None)
        device_text = str(device) if device is not None else "multi-device"
        loaded_dtype = getattr(self.model, "dtype", None)
        print(
            "[HF LLM] "
            f"device={device_text} "
            f"dtype={loaded_dtype or self.torch_dtype} "
            f"load_in_4bit={self.load_in_4bit} "
            f"adapter_dir={self.adapter_dir or 'None'}"
        )

    def _input_device(self) -> torch.device:
        if hasattr(self.model, "device") and self.model.device is not None:
            return self.model.device
        return next(self.model.parameters()).device

    def generate_response(
        self,
        prompt: str,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        effective_temperature = self.temperature if temperature is None else temperature
        effective_max_tokens = self.max_new_tokens if max_tokens is None else max_tokens

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            rendered_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered_prompt = "\n".join(
                f"{item['role']}: {item['content']}" for item in messages
            ) + "\nassistant:"

        model_inputs = self.tokenizer(rendered_prompt, return_tensors="pt")
        input_device = self._input_device()
        model_inputs = {key: value.to(input_device) for key, value in model_inputs.items()}

        generate_kwargs = {
            "max_new_tokens": effective_max_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "do_sample": effective_temperature > 0,
        }
        if effective_temperature > 0:
            generate_kwargs["temperature"] = effective_temperature
            generate_kwargs["top_p"] = self.top_p

        with torch.inference_mode():
            output_ids = self.model.generate(**model_inputs, **generate_kwargs)

        generated_ids = output_ids[0][model_inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
