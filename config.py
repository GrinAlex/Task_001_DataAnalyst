"""Конфігурація проєкту, фабрика LLM (OpenRouter + Ollama), structured outputs та JSON-логер."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "google/gemini-3.1-flash-lite")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "openai")


def get_llm(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Створює екземпляр LLM для обраного провайдера ('openai', 'gemini', 'ollama')."""
    selected = (provider or DEFAULT_PROVIDER).strip().lower()

    if selected in {"openai", "gemini"}:
        if not OPENROUTER_API_KEY:
            raise ValueError("Не задано OPENROUTER_API_KEY у файлі .env")
        default_model = OPENAI_MODEL if selected == "openai" else GEMINI_MODEL
        return ChatOpenAI(
            model=model_name or default_model,
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            temperature=temperature,
            max_tokens=2048,
            default_headers={
                "HTTP-Referer": "https://localhost/data-analyst-agent",
                "X-Title": "Data Analyst Agent HW",
            },
        )

    if selected == "ollama":
        return ChatOllama(
            model=model_name or OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
            num_ctx=8192,
        )

    raise ValueError(f"Невідомий провайдер '{selected}'. Доступні: 'openai', 'gemini', 'ollama'.")


def invoke_structured(
    llm: BaseChatModel,
    schema: Type[T],
    messages: list[BaseMessage],
) -> T:
    """Гарантовано повертає Pydantic-модель через with_structured_output із резервним JSON-парсингом."""
    # Спроба 1: стандартний with_structured_output
    try:
        result = llm.with_structured_output(schema).invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        pass

    # Спроба 2: явний режим function_calling
    try:
        result = llm.with_structured_output(schema, method="function_calling").invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        pass

    # Спроба 3: резервний JSON-парсинг (корисно для локальних моделей Ollama)
    schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    fallback_messages = list(messages) + [
        HumanMessage(
            content=(
                "Поверни ВИКЛЮЧНО валідний JSON без markdown-обгорток, "
                f"що відповідає JSON Schema:\n{schema_hint}"
            )
        )
    ]
    raw_response = llm.invoke(fallback_messages)
    text = str(raw_response.content).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Не вдалося витягти JSON для {schema.__name__}: {text[:200]}")
    return schema.model_validate(json.loads(match.group(0)))


def save_trajectory(
    trajectory: list[dict[str, Any]],
    filename: str = "trajectory.json",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Зберігає траєкторію виконання агента у JSON-файл у корені проєкту."""
    payload = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "total_events": len(trajectory),
        "events": trajectory,
    }
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return os.path.abspath(filename)