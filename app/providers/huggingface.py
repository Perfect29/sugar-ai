"""
HuggingFace local provider — wraps the existing transformers pipeline
into the BaseProvider interface.

This is a zero-regression refactor: all inference behavior is identical
to what RAGAgent did before the provider abstraction was introduced.
"""
import logging
from typing import AsyncIterator

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
)

from app.config import settings
from app.providers.base import BaseProvider

logger = logging.getLogger("sugar-ai")


class HuggingFaceLocalProvider(BaseProvider):

    def __init__(self, model_name: str, quantize: bool = True):
        self.model_name = model_name
        dev_mode = getattr(settings, "DEV_MODE", False)
        self.use_quant = quantize and torch.cuda.is_available() and not dev_mode
        device = 0 if torch.cuda.is_available() and not dev_mode else -1
        dtype = torch.float16 if device == 0 else torch.float32

        if self.use_quant:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model_obj = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self._pipeline = pipeline(
                "text-generation",
                model=model_obj,
                tokenizer=tokenizer,
                max_new_tokens=1024,
                truncation=True,
            )
        else:
            self._pipeline = pipeline(
                "text-generation",
                model=model_name,
                max_new_tokens=1024,
                truncation=True,
                torch_dtype=dtype,
                device=device,
            )

        logger.info("HuggingFaceLocalProvider ready: model=%s quant=%s", model_name, self.use_quant)

    # --- BaseProvider interface ---

    def generate(self, prompt: str, **kwargs) -> str:
        """Plain text completion."""
        gen_kwargs = self._default_gen_kwargs()
        gen_kwargs.update(kwargs)
        response = self._pipeline(prompt, **gen_kwargs)
        return self._extract_text(response, prompt)

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Chat completion using the tokenizer's chat template."""
        normalized = self._normalize_chat_messages(messages)
        full_prompt = self._pipeline.tokenizer.apply_chat_template(
            normalized,
            tokenize=False,
            add_generation_prompt=True,
        )
        gen_kwargs = self._default_gen_kwargs()
        gen_kwargs.update(kwargs)
        response = self._pipeline(full_prompt, **gen_kwargs)
        return self._extract_after_prompt(
            response[0]["generated_text"],
            full_prompt,
            getattr(self._pipeline.tokenizer, "eos_token", None),
        )

    async def stream(self, messages: list[dict], **kwargs) -> AsyncIterator[str]:
        """HuggingFace local pipeline does not support true streaming.
        We yield the full response as a single chunk for interface compatibility."""
        result = self.chat(messages, **kwargs)
        yield result

    def health_check(self) -> bool:
        """Pipeline is loaded in __init__; if we got here, it's healthy."""
        return self._pipeline is not None

    # --- Expose pipeline for backward compatibility with RAGAgent chains ---

    @property
    def pipeline(self):
        """Direct access to the underlying transformers pipeline,
        needed by RAGAgent's LangChain chains and set_model()."""
        return self._pipeline

    @property
    def tokenizer(self):
        return self._pipeline.tokenizer

    # --- Internal helpers (moved from RAGAgent) ---

    @staticmethod
    def _default_gen_kwargs() -> dict:
        return {
            "max_length": 1024,
            "truncation": True,
            "repetition_penalty": 1.1,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "do_sample": True,
        }

    def _normalize_chat_messages(self, messages: list[dict]) -> list[dict]:
        """Normalize roles for the loaded model's chat template."""
        system_content = ""
        for msg in messages:
            if msg.get("role") == "system" and msg.get("content"):
                system_content = msg["content"]
                break

        non_system = [m for m in messages if m.get("role") != "system"]
        if not non_system:
            return []

        normalized = []
        first_role = non_system[0].get("role")

        if first_role == "assistant" and system_content:
            normalized.append({"role": "user", "content": system_content})

        for i, msg in enumerate(non_system):
            role = msg.get("role")
            content = msg.get("content", "")

            if role == "assistant" and "gemma" in self.model_name.lower():
                role = "model"

            if role == "user" and i == 0 and first_role == "user" and system_content:
                content = f"{system_content}\n\n{content}"

            normalized.append({"role": role, "content": content})

        return normalized

    def _extract_text(self, response: list, prompt: str) -> str:
        """Extract generated text, stripping the input prompt."""
        if not response:
            return ""
        text = response[0].get("generated_text", "")
        if text.startswith(prompt):
            text = text[len(prompt):]
        return text.strip()

    @staticmethod
    def _extract_after_prompt(full_text: str, prompt: str, eos_token: str = None) -> str:
        """Return only the model's new output after the input prompt."""
        if full_text.startswith(prompt):
            answer = full_text[len(prompt):].strip()
        else:
            answer = full_text.strip()

        if eos_token and eos_token in answer:
            answer = answer.split(eos_token)[0].strip()

        if "\n\n" in answer:
            candidate = answer.split("\n\n", 1)[0].strip()
            if len(candidate) > 10:
                answer = candidate
        return answer
