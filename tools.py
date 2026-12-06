"""Mock-БД, Pydantic v2 схеми, ChromaDB RAG (10 документів), 6 інструментів та fallback-стратегії."""

from __future__ import annotations

import copy
import json
import math
import operator
import re
import statistics
from collections import defaultdict
from typing import Any, Literal, Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

# ============================================================================
# 1. MOCK-БАЗА ДАНИХ (СЛОВНИК PYTHON) ТА БЕЗПЕЧНИЙ WHERE-ПАРСЕР
# ============================================================================

_INITIAL_DB: dict[str, list[dict[str, Any]]] = {
    "sales": [
        # 2025 рік (аномалії: спад у серпні, пік у листопаді)
        {"id": 1, "year": 2025, "month": 1, "quarter": "Q1", "region": "Kyiv", "revenue": 105000.0, "orders": 410},
        {"id": 2, "year": 2025, "month": 2, "quarter": "Q1", "region": "Kyiv", "revenue": 110000.0, "orders": 430},
        {"id": 3, "year": 2025, "month": 3, "quarter": "Q1", "region": "Lviv", "revenue": 118000.0, "orders": 460},
        {"id": 4, "year": 2025, "month": 4, "quarter": "Q2", "region": "Lviv", "revenue": 122000.0, "orders": 475},
        {"id": 5, "year": 2025, "month": 5, "quarter": "Q2", "region": "Dnipro", "revenue": 129000.0, "orders": 500},
        {"id": 6, "year": 2025, "month": 6, "quarter": "Q2", "region": "Dnipro", "revenue": 134000.0, "orders": 520},
        {"id": 7, "year": 2025, "month": 7, "quarter": "Q3", "region": "Odesa", "revenue": 138000.0, "orders": 535},
        {"id": 8, "year": 2025, "month": 8, "quarter": "Q3", "region": "Odesa", "revenue": 45000.0, "orders": 170},
        {"id": 9, "year": 2025, "month": 9, "quarter": "Q3", "region": "Kyiv", "revenue": 144000.0, "orders": 560},
        {"id": 10, "year": 2025, "month": 10, "quarter": "Q4", "region": "Lviv", "revenue": 152000.0, "orders": 590},
        {"id": 11, "year": 2025, "month": 11, "quarter": "Q4", "region": "Kyiv", "revenue": 310000.0, "orders": 1180},
        {"id": 12, "year": 2025, "month": 12, "quarter": "Q4", "region": "Dnipro", "revenue": 168000.0, "orders": 650},
        # 2026 рік (аномалії: спад у серпні, пік у листопаді)
        {"id": 13, "year": 2026, "month": 1, "quarter": "Q1", "region": "Kyiv", "revenue": 120000.0, "orders": 460},
        {"id": 14, "year": 2026, "month": 2, "quarter": "Q1", "region": "Kyiv", "revenue": 126000.0, "orders": 485},
        {"id": 15, "year": 2026, "month": 3, "quarter": "Q1", "region": "Lviv", "revenue": 135000.0, "orders": 515},
        {"id": 16, "year": 2026, "month": 4, "quarter": "Q2", "region": "Lviv", "revenue": 141000.0, "orders": 540},
        {"id": 17, "year": 2026, "month": 5, "quarter": "Q2", "region": "Dnipro", "revenue": 149000.0, "orders": 570},
        {"id": 18, "year": 2026, "month": 6, "quarter": "Q2", "region": "Dnipro", "revenue": 155000.0, "orders": 595},
        {"id": 19, "year": 2026, "month": 7, "quarter": "Q3", "region": "Odesa", "revenue": 160000.0, "orders": 610},
        {"id": 20, "year": 2026, "month": 8, "quarter": "Q3", "region": "Odesa", "revenue": 42000.0, "orders": 160},
        {"id": 21, "year": 2026, "month": 9, "quarter": "Q3", "region": "Kyiv", "revenue": 168000.0, "orders": 640},
        {"id": 22, "year": 2026, "month": 10, "quarter": "Q4", "region": "Lviv", "revenue": 176000.0, "orders": 675},
        {"id": 23, "year": 2026, "month": 11, "quarter": "Q4", "region": "Kyiv", "revenue": 355000.0, "orders": 1340},
        {"id": 24, "year": 2026, "month": 12, "quarter": "Q4", "region": "Dnipro", "revenue": 192000.0, "orders": 730},
    ],
    "customers": [
        {"id": 1, "name": "Alpha Retail", "segment": "Enterprise", "region": "Kyiv", "ltv": 540000.0},
        {"id": 2, "name": "Beta Logistics", "segment": "SMB", "region": "Lviv", "ltv": 145000.0},
        {"id": 3, "name": "Gamma Tech", "segment": "Enterprise", "region": "Dnipro", "ltv": 420000.0},
        {"id": 4, "name": "Delta Market", "segment": "SMB", "region": "Odesa", "ltv": 98000.0},
        {"id": 5, "name": "Epsilon Foods", "segment": "Mid-Market", "region": "Kyiv", "ltv": 230000.0},
    ],
}

MOCK_DB: dict[str, list[dict[str, Any]]] = copy.deepcopy(_INITIAL_DB)
ALLOWED_TABLES = tuple(_INITIAL_DB.keys())

_OPS = {
    "=": operator.eq,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
_CONDITION_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|==|!=|>=|<=|>|<)\s*(.+?)\s*$")


def reset_db() -> None:
    """Скидає mock-базу до початкового стану."""
    MOCK_DB.clear()
    MOCK_DB.update(copy.deepcopy(_INITIAL_DB))


def _parse_literal(raw_value: str) -> Any:
    val = raw_value.strip()
    if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def matches_where(row: dict[str, Any], where_clause: str | None) -> bool:
    """Безпечно перевіряє рядок на відповідність умові WHERE (підтримка AND)."""
    if not where_clause or not where_clause.strip():
        return True
    for cond in re.split(r"\s+AND\s+", where_clause.strip(), flags=re.IGNORECASE):
        match = _CONDITION_RE.match(cond)
        if not match:
            raise ValueError(f"Некоректний синтаксис умови WHERE: '{cond}'.")
        col, op_str, raw_val = match.groups()
        if col not in row:
            raise ValueError(f"Стовпець '{col}' відсутній у таблиці.")
        target = _parse_literal(raw_val)
        cell = row[col]
        if isinstance(cell, str) and isinstance(target, str):
            if not _OPS[op_str](cell.lower(), target.lower()):
                return False
        elif not _OPS[op_str](cell, target):
            return False
    return True


# ============================================================================
# 2. PYDANTIC V2 СХЕМИ ІНСТРУМЕНТІВ ТА PLAN-AND-EXECUTE
# ============================================================================

_DANGEROUS_SQL_RE = re.compile(r"(;|--|\bDROP\b|\bALTER\b|\bTRUNCATE\b|\bEXEC\b)", re.IGNORECASE)
_COLUMN_NAME_RE = re.compile(r"^(\*|[a-zA-Z_][a-zA-Z0-9_]*)$")
_ALLOWED_AGGREGATIONS = {"sum", "avg", "mean", "min", "max", "count", "sum_by_month", "sum_by_quarter"}


class RunQueryInput(BaseModel):
    """Схема параметрів для SQL-подібного запиту run_query."""

    table: str = Field(..., description=f"Назва таблиці: {', '.join(ALLOWED_TABLES)}.")
    columns: list[str] = Field(default_factory=lambda: ["*"], description="Стовпці для вибірки, наприклад ['month', 'revenue'].")
    where_clause: Optional[str] = Field(default=None, description="Умова фільтрації без WHERE, наприклад \"year = 2026\".")
    aggregation: Optional[str] = Field(default=None, description="Агрегація: sum, avg, min, max, count, sum_by_month, sum_by_quarter.")

    @field_validator("table")
    @classmethod
    def validate_table(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in ALLOWED_TABLES:
            raise ValueError(f"Недопустима таблиця '{value}'. Дозволені: {', '.join(ALLOWED_TABLES)}.")
        return cleaned

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Список columns не може бути порожнім.")
        cleaned = []
        for col in value:
            c = col.strip()
            if not _COLUMN_NAME_RE.match(c):
                raise ValueError(f"Недопустима назва стовпця: '{col}'.")
            cleaned.append(c)
        return cleaned

    @field_validator("where_clause")
    @classmethod
    def validate_where_clause(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        if _DANGEROUS_SQL_RE.search(cleaned):
            raise ValueError("Умова where_clause містить заборонені SQL-конструкції.")
        return cleaned

    @field_validator("aggregation")
    @classmethod
    def validate_aggregation(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        cleaned = value.strip().lower()
        if cleaned not in _ALLOWED_AGGREGATIONS:
            raise ValueError(f"Недопустима агрегація '{value}'. Дозволені: {sorted(_ALLOWED_AGGREGATIONS)}.")
        return cleaned


class DescribeStatsInput(BaseModel):
    """Схема параметрів для describe_stats."""

    data_json: str = Field(..., description="JSON зі списком чисел '[120000, 126000]' або '{\"values\": [...]}'.")

    @field_validator("data_json")
    @classmethod
    def validate_data_json(cls, value: str) -> str:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некоректний JSON у data_json: {exc}") from exc
        nums = parsed.get("values") if isinstance(parsed, dict) else parsed
        if not isinstance(nums, list) or len(nums) == 0:
            raise ValueError("data_json має містити непорожній список чисел.")
        for item in nums:
            if not isinstance(item, (int, float)) or isinstance(item, bool):
                raise ValueError(f"Усі елементи мають бути числами, знайдено: {item!r}")
        return value


class DetectAnomaliesInput(BaseModel):
    """Схема параметрів для detect_anomalies."""

    values: list[float] = Field(..., description="Список чисел (мінімум 3) для детекції викидів.")
    method: str = Field(default="zscore", description="Метод детекції: 'zscore' або 'iqr'.")

    @field_validator("values")
    @classmethod
    def validate_values(cls, value: list[float]) -> list[float]:
        if len(value) < 3:
            raise ValueError("Для детекції аномалій потрібно щонайменше 3 числові значення.")
        return value

    @field_validator("method")
    @classmethod
    def validate_method(cls, value: str) -> str:
        normalized = value.strip().lower().replace("-", "")
        if normalized not in {"zscore", "iqr"}:
            raise ValueError("Параметр method має бути 'zscore' або 'iqr'.")
        return normalized


class LinearForecastInput(BaseModel):
    """Схема параметрів для linear_forecast."""

    values: list[float] = Field(..., description="Історичний часовий ряд чисел (мінімум 2 точки).")
    periods_ahead: int = Field(default=3, ge=1, le=24, description="Горизонт прогнозу (1–24; квартал = 3).")

    @field_validator("values")
    @classmethod
    def validate_values(cls, value: list[float]) -> list[float]:
        if len(value) < 2:
            raise ValueError("Для лінійного прогнозу потрібно щонайменше 2 точки.")
        return value


class DeleteRecordsInput(BaseModel):
    """Схема параметрів для ризикового інструмента delete_records (HITL)."""

    table: str = Field(..., description=f"Таблиця для видалення: {', '.join(ALLOWED_TABLES)}.")
    where_clause: str = Field(..., description="Обов'язкова умова WHERE, наприклад \"year = 2025 AND month = 8\".")

    @field_validator("table")
    @classmethod
    def validate_table(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in ALLOWED_TABLES:
            raise ValueError(f"Недопустима таблиця '{value}'. Дозволені: {', '.join(ALLOWED_TABLES)}.")
        return cleaned

    @field_validator("where_clause")
    @classmethod
    def validate_where_clause(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or len(cleaned) < 3:
            raise ValueError("Поле where_clause є обов'язковим для безпечного видалення.")
        if _DANGEROUS_SQL_RE.search(cleaned):
            raise ValueError("Умова where_clause містить заборонені SQL-конструкції.")
        return cleaned


class SearchKBInput(BaseModel):
    """Схема параметрів для Agentic RAG пошуку."""

    query: str = Field(..., description="Запит щодо методик статистики, візуалізацій, аномалій, прогнозу чи SQL.")
    top_k: int = Field(default=3, ge=1, le=5, description="Кількість релевантних документів (1–5).")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Пошуковий запит має містити щонайменше 3 символи.")
        return cleaned


class PlanStep(BaseModel):
    """Окремий крок у плані Plan-and-Execute."""

    step_number: int = Field(..., ge=1, description="Порядковий номер кроку.")
    description: str = Field(..., min_length=5, description="Опис конкретної дії для executor.")
    expected_tool: str = Field(default="run_query", description="Очікуваний інструмент.")


class Plan(BaseModel):
    """Структурований план аналізу (structured output для planner)."""

    goal: str = Field(..., description="Головна мета аналітичного запиту.")
    steps: list[PlanStep] = Field(..., description="Упорядкований список від 1 до 8 кроків.")

    @field_validator("steps")
    @classmethod
    def validate_steps(cls, value: list[PlanStep]) -> list[PlanStep]:
        if not (1 <= len(value) <= 8):
            raise ValueError("План має містити від 1 до 8 кроків.")
        return value


class ReplanDecision(BaseModel):
    """Рішення вузла replanner після виконання чергового кроку."""

    action: Literal["continue", "replan", "finish"] = Field(
        ..., description="'continue' — далі за планом; 'replan' — змінити план; 'finish' — дати фінальну відповідь."
    )
    reasoning: str = Field(..., min_length=5, description="Обґрунтування рішення.")
    updated_steps: list[PlanStep] = Field(default_factory=list, description="Оновлені кроки при action='replan'.")
    final_answer: Optional[str] = Field(default=None, description="Фінальна відповідь при action='finish'.")

    @field_validator("final_answer")
    @classmethod
    def validate_final_answer(cls, value: Optional[str]) -> Optional[str]:
        return None if (value is not None and not value.strip()) else value


# ============================================================================
# 3. БАЗА ЗНАНЬ CHROMADB (10 ДОКУМЕНТІВ, БЕЗКОШТОВНІ ЛОКАЛЬНІ EMBEDDINGS)
# ============================================================================

KNOWLEDGE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_stats_01",
        "topic": "методи статистичного аналізу",
        "title": "Описова статистика: mean, median, std",
        "content": (
            "Середнє (mean) чутливе до екстремальних викидів, тоді як медіана (median) є робастною. "
            "Якщо mean > median, розподіл має правосторонню асиметрію. Стандартне відхилення (std) показує розкид."
        ),
    },
    {
        "id": "doc_stats_02",
        "topic": "методи статистичного аналізу",
        "title": "Квартилі та інтерквартильний розмах (IQR)",
        "content": (
            "Q1 (25-й перцентиль) і Q3 (75-й перцентиль) охоплюють центральні 50% даних. "
            "IQR = Q3 - Q1 надійно оцінює розкид у скошених розподілах із викидами."
        ),
    },
    {
        "id": "doc_stats_03",
        "topic": "методи статистичного аналізу",
        "title": "Зростання MoM / QoQ та кореляція",
        "content": (
            "Місячне зростання MoM = ((V_t - V_{t-1}) / V_{t-1}) * 100%. "
            "Квартальне зростання QoQ порівнює сумарну виручку кварталів. Пірсон вимірює лінійний зв'язок, Спірмен — ранговий."
        ),
    },
    {
        "id": "doc_viz_01",
        "topic": "типи візуалізацій",
        "title": "Line Chart та Bar Chart для бізнес-аналітики",
        "content": (
            "Line Chart — стандарт для часових рядів виручки та лінії прогнозу. "
            "Bar Chart — для порівняння категорій, регіонів і кварталів. Кругові діаграми небажані при >5 категоріях."
        ),
    },
    {
        "id": "doc_viz_02",
        "topic": "типи візуалізацій",
        "title": "Boxplot, Histogram та Scatter Plot",
        "content": (
            "Boxplot наочно показує медіану, Q1, Q3 та викиди за 1.5*IQR. "
            "Histogram демонструє форму розподілу, Scatter Plot — залежність двох числових змінних і тренд."
        ),
    },
    {
        "id": "doc_anom_01",
        "topic": "методи детекції аномалій",
        "title": "Метод Z-score",
        "content": (
            "Z-score = (x - mean) / std. Для коротких бізнес-рядів (12 місяців) зазвичай беруть поріг |z| > 2.0. "
            "Обмеження: чутливий до сильної асиметрії та сам втрачає чутливість при великих викидах, які роздувають std."
        ),
    },
    {
        "id": "doc_anom_02",
        "topic": "методи детекції аномалій",
        "title": "Метод IQR (правило Тьюкі)",
        "content": (
            "Межі норми: [Q1 - 1.5*IQR; Q3 + 1.5*IQR]. Точки поза межами вважаються викидами. "
            "Метод робастний, не потребує нормальності розподілу й чудово працює для фінансових даних."
        ),
    },
    {
        "id": "doc_forecast_01",
        "topic": "основи прогнозування",
        "title": "Лінійна регресія (OLS) для тренду",
        "content": (
            "Метод найменших квадратів підбирає пряму y = a*t + b. Нахил 'a' відображає середній приріст за період. "
            "Сильні викиди наприкінці періоду можуть викривити нахил, тому їх варто оцінювати перед прогнозом."
        ),
    },
    {
        "id": "doc_forecast_02",
        "topic": "основи прогнозування",
        "title": "Метрики якості прогнозу (R2, MAE, MAPE) та сезонність",
        "content": (
            "R^2 оцінює частку дисперсії, пояснену трендом; MAE — абсолютну похибку, MAPE — відносну (%). "
            "Лінійна модель підходить для коротких горизонтів (квартал), але не враховує сезонність без декомпозиції."
        ),
    },
    {
        "id": "doc_sql_01",
        "topic": "SQL-синтаксис",
        "title": "Аналітичний SQL та безпека DELETE",
        "content": (
            "SELECT є read-only операцією: WHERE фільтрує рядки, агрегації (SUM, AVG, MIN, MAX, COUNT) згортають дані. "
            "DELETE безповоротно змінює стан бази, тому вимагає точної умови WHERE та підтвердження людиною (HITL)."
        ),
    },
]


class KnowledgeBase:
    """Обгортка над ChromaDB із безкоштовними локальними embeddings (DefaultEmbeddingFunction)."""

    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = "data_analyst_kb") -> None:
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=DefaultEmbeddingFunction(),
        )
        if self.collection.count() < len(KNOWLEDGE_DOCUMENTS):
            self.collection.upsert(
                ids=[d["id"] for d in KNOWLEDGE_DOCUMENTS],
                documents=[f"{d['title']}. {d['content']}" for d in KNOWLEDGE_DOCUMENTS],
                metadatas=[{"topic": d["topic"], "title": d["title"]} for d in KNOWLEDGE_DOCUMENTS],
            )

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        results = self.collection.query(query_texts=[query], n_results=top_k)
        hits = []
        for doc_id, text, meta, dist in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append(
                {
                    "id": doc_id,
                    "topic": meta.get("topic", ""),
                    "title": meta.get("title", ""),
                    "content": text,
                    "distance": round(float(dist), 4),
                }
            )
        return hits


_KB_INSTANCE: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    global _KB_INSTANCE
    if _KB_INSTANCE is None:
        _KB_INSTANCE = KnowledgeBase()
    return _KB_INSTANCE


# ============================================================================
# 4. ДОМЕННІ ІНСТРУМЕНТИ (TOOLS) ЗІ СТАНДАРТНИМ JSON-ВИХОДОМ
# ============================================================================

def _ok(data: Any) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _err(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


@tool(args_schema=RunQueryInput)
def run_query(
    table: str,
    columns: list[str] = ["*"],
    where_clause: Optional[str] = None,
    aggregation: Optional[str] = None,
) -> str:
    """Виконує read-only SQL-подібний запит до mock-таблиць ('sales', 'customers') із підтримкою WHERE та агрегацій."""
    try:
        rows = MOCK_DB.get(table)
        if rows is None:
            return _err(f"Таблицю '{table}' не знайдено.")

        filtered = [r for r in rows if matches_where(r, where_clause)]
        if not filtered:
            return _ok({"rows": [], "row_count": 0, "note": "Записів за умовою не знайдено."})

        sample_keys = set(filtered[0].keys())
        if columns != ["*"]:
            missing = [c for c in columns if c not in sample_keys]
            if missing:
                return _err(f"Стовпці {missing} відсутні у '{table}'. Доступні: {sorted(sample_keys)}")

        if aggregation:
            agg = aggregation.lower()
            if agg == "count":
                return _ok({"table": table, "aggregation": "count", "value": len(filtered)})

            numeric_cols = [
                c for c in (sample_keys if columns == ["*"] else columns)
                if isinstance(filtered[0].get(c), (int, float)) and c not in {"id", "year", "month"}
            ]
            target_col = "revenue" if "revenue" in numeric_cols else (numeric_cols[0] if numeric_cols else None)
            if not target_col:
                return _err("Не знайдено числового стовпця для агрегації.")

            if agg in {"sum_by_month", "sum_by_quarter"}:
                group_key = "month" if agg == "sum_by_month" else "quarter"
                if group_key not in sample_keys:
                    return _err(f"Стовпець '{group_key}' відсутній у '{table}'.")
                grouped: dict[Any, float] = defaultdict(float)
                for r in filtered:
                    grouped[r[group_key]] += float(r[target_col])
                ordered = [{group_key: k, target_col: round(v, 2)} for k, v in sorted(grouped.items())]
                return _ok({"table": table, "aggregation": agg, "metric": target_col, "results": ordered})

            vals = [float(r[target_col]) for r in filtered]
            agg_map = {"sum": sum(vals), "avg": statistics.mean(vals), "mean": statistics.mean(vals), "min": min(vals), "max": max(vals)}
            return _ok({"table": table, "aggregation": agg, "metric": target_col, "value": round(agg_map[agg], 2), "row_count": len(filtered)})

        projected = filtered if columns == ["*"] else [{c: r[c] for c in columns} for r in filtered]
        return _ok({"table": table, "row_count": len(projected), "rows": projected})
    except Exception as exc:
        return _err(f"Помилка run_query: {exc}")


@tool(args_schema=DescribeStatsInput)
def describe_stats(data_json: str) -> str:
    """Обчислює описову статистику (count, mean, median, std, min, max, q1, q3) для числового набору в JSON."""
    try:
        parsed = json.loads(data_json)
        values = [float(x) for x in (parsed["values"] if isinstance(parsed, dict) else parsed)]
        n = len(values)
        mean_val = statistics.mean(values)
        median_val = statistics.median(values)
        std_val = statistics.stdev(values) if n > 1 else 0.0
        quartiles = statistics.quantiles(sorted(values), n=4) if n >= 4 else [min(values), median_val, max(values)]
        return _ok(
            {
                "count": n,
                "mean": round(mean_val, 2),
                "median": round(median_val, 2),
                "std": round(std_val, 2),
                "min": round(min(values), 2),
                "max": round(max(values), 2),
                "q1": round(quartiles[0], 2),
                "q3": round(quartiles[2], 2),
            }
        )
    except Exception as exc:
        return _err(f"Помилка describe_stats: {exc}")


@tool(args_schema=DetectAnomaliesInput)
def detect_anomalies(values: list[float], method: str = "zscore") -> str:
    """Виявляє аномалії (викиди) у списку чисел методом 'zscore' (|z| > 2.0) або 'iqr' (правило Тьюкі 1.5*IQR)."""
    try:
        nums = [float(v) for v in values]
        anomalies: list[dict[str, Any]] = []

        if method == "zscore":
            mean_val = statistics.mean(nums)
            std_val = statistics.stdev(nums)
            if math.isclose(std_val, 0.0, abs_tol=1e-9):
                return _err("Стандартне відхилення дорівнює 0 — метод zscore незастосовний.")
            for idx, val in enumerate(nums):
                z = (val - mean_val) / std_val
                if abs(z) > 2.0:
                    anomalies.append({"index": idx, "period": idx + 1, "value": val, "z_score": round(z, 3), "type": "high" if z > 0 else "low"})
            return _ok({"method": "zscore", "threshold": 2.0, "mean": round(mean_val, 2), "std": round(std_val, 2), "anomalies": anomalies, "anomaly_count": len(anomalies)})

        q1, _, q3 = statistics.quantiles(sorted(nums), n=4)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        for idx, val in enumerate(nums):
            if val < lower or val > upper:
                anomalies.append({"index": idx, "period": idx + 1, "value": val, "type": "high" if val > upper else "low"})
        return _ok({"method": "iqr", "q1": round(q1, 2), "q3": round(q3, 2), "iqr": round(iqr, 2), "bounds": {"lower": round(lower, 2), "upper": round(upper, 2)}, "anomalies": anomalies, "anomaly_count": len(anomalies)})
    except Exception as exc:
        return _err(f"Помилка detect_anomalies: {exc}")


@tool(args_schema=LinearForecastInput)
def linear_forecast(values: list[float], periods_ahead: int = 3) -> str:
    """Будує лінійний прогноз (OLS) на задану кількість періодів уперед."""
    try:
        y = [float(v) for v in values]
        n = len(y)
        x = list(range(1, n + 1))
        x_mean, y_mean = sum(x) / n, sum(y) / n
        ss_xx = sum((xi - x_mean) ** 2 for xi in x)
        ss_xy = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
        if math.isclose(ss_xx, 0.0):
            return _err("Недостатня варіативність індексів для регресії.")

        slope = ss_xy / ss_xx
        intercept = y_mean - slope * x_mean
        ss_tot = sum((yi - y_mean) ** 2 for yi in y)
        ss_res = sum((yi - (slope * xi + intercept)) ** 2 for xi, yi in zip(x, y))
        r2 = 1.0 - (ss_res / ss_tot) if not math.isclose(ss_tot, 0.0) else 1.0

        forecast = [{"period_index": n + s, "predicted_value": round(slope * (n + s) + intercept, 2)} for s in range(1, periods_ahead + 1)]
        return _ok(
            {
                "slope": round(slope, 2),
                "intercept": round(intercept, 2),
                "r_squared": round(r2, 4),
                "periods_ahead": periods_ahead,
                "forecast": forecast,
                "forecast_total": round(sum(i["predicted_value"] for i in forecast), 2),
            }
        )
    except Exception as exc:
        return _err(f"Помилка linear_forecast: {exc}")


@tool(args_schema=DeleteRecordsInput)
def delete_records(table: str, where_clause: str) -> str:
    """РИЗИКОВИЙ ІНСТРУМЕНТ (потребує HITL): безповоротно видаляє записи з таблиці за умовою WHERE."""
    try:
        rows = MOCK_DB.get(table)
        if rows is None:
            return _err(f"Таблицю '{table}' не знайдено.")
        kept, deleted = [], []
        for row in rows:
            (deleted if matches_where(row, where_clause) else kept).append(row)
        MOCK_DB[table] = kept
        return _ok({"table": table, "where_clause": where_clause, "deleted_count": len(deleted), "remaining_count": len(kept), "deleted_ids": [r.get("id") for r in deleted]})
    except Exception as exc:
        return _err(f"Помилка delete_records: {exc}")


@tool(args_schema=SearchKBInput)
def search_knowledge_base(query: str, top_k: int = 3) -> str:
    """Шукає довідкову інформацію у базі знань ChromaDB (статистика, візуалізації, аномалії, прогнозування, SQL)."""
    try:
        hits = get_knowledge_base().search(query=query, top_k=top_k)
        return _ok({"query": query, "results": hits})
    except Exception as exc:
        return _err(f"Помилка search_knowledge_base: {exc}")


SAFE_TOOLS = [run_query, describe_stats, detect_anomalies, linear_forecast, search_knowledge_base]
RISKY_TOOLS = [delete_records]
ALL_TOOLS = SAFE_TOOLS + RISKY_TOOLS
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


# ============================================================================
# 5. АВТОМАТИЧНА FALLBACK-СТРАТЕГІЯ ПРИ ПОМИЛКАХ ІНСТРУМЕНТІВ
# ============================================================================

def _is_error_payload(raw_result: str) -> tuple[bool, str]:
    try:
        parsed = json.loads(raw_result)
        if isinstance(parsed, dict) and parsed.get("status") == "error":
            return True, str(parsed.get("error", "Невідома помилка"))
    except json.JSONDecodeError:
        pass
    return False, ""


def execute_tool_with_fallback(tool_name: str, tool_args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Викликає інструмент; у разі помилки автоматично запускає резервну стратегію."""
    tool_obj = TOOLS_BY_NAME.get(tool_name)
    if tool_obj is None:
        return _err(f"Інструмент '{tool_name}' не знайдено."), None

    primary_error = ""
    try:
        raw_output = str(tool_obj.invoke(tool_args))
        is_err, err_msg = _is_error_payload(raw_output)
        if not is_err:
            return raw_output, None
        primary_error = err_msg
    except Exception as exc:
        primary_error = str(exc)

    # Стратегія A: detect_anomalies -> перемикання zscore <-> iqr
    if tool_name == "detect_anomalies":
        alt_args = dict(tool_args)
        alt_method = "iqr" if str(tool_args.get("method", "")).lower() != "iqr" else "zscore"
        alt_args["method"] = alt_method
        try:
            alt_output = str(tool_obj.invoke(alt_args))
            if not _is_error_payload(alt_output)[0]:
                payload = json.loads(alt_output)
                payload.update({"fallback_used": True, "primary_error": primary_error})
                return json.dumps(payload, ensure_ascii=False), {"strategy": f"detect_anomalies -> '{alt_method}'", "primary_error": primary_error}
        except Exception:
            pass

    # Стратегія B: run_query -> резервний запит SELECT * без агрегації
    if tool_name == "run_query":
        alt_args = {"table": tool_args.get("table", "sales"), "columns": ["*"], "where_clause": tool_args.get("where_clause"), "aggregation": None}
        try:
            alt_output = str(tool_obj.invoke(alt_args))
            if not _is_error_payload(alt_output)[0]:
                payload = json.loads(alt_output)
                payload.update({"fallback_used": True, "primary_error": primary_error})
                return json.dumps(payload, ensure_ascii=False), {"strategy": "run_query -> SELECT * без агрегації", "primary_error": primary_error}
        except Exception:
            pass

    # Стратегія C: linear_forecast із 1 точкою -> наївний константний прогноз
    if tool_name == "linear_forecast" and isinstance(tool_args.get("values"), list) and len(tool_args["values"]) == 1:
        val = float(tool_args["values"][0])
        periods = int(tool_args.get("periods_ahead", 3))
        naive = {
            "status": "ok",
            "fallback_used": True,
            "primary_error": primary_error,
            "data": {
                "method": "naive_last_value_fallback",
                "periods_ahead": periods,
                "forecast": [{"period_index": 1 + i, "predicted_value": round(val, 2)} for i in range(1, periods + 1)],
                "forecast_total": round(val * periods, 2),
            },
        }
        return json.dumps(naive, ensure_ascii=False), {"strategy": "linear_forecast -> наївний прогноз", "primary_error": primary_error}

    return json.dumps({"status": "error", "error": primary_error, "fallback_attempted": True}, ensure_ascii=False), None