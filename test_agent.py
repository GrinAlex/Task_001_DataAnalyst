"""Повний набір pytest-тестів: Pydantic-схеми, інструменти, RAG, fallback, ReAct та HITL."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from agents import build_react_graph, create_sqlite_checkpointer
from tools import (
    MOCK_DB,
    DeleteRecordsInput,
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    Plan,
    PlanStep,
    ReplanDecision,
    RunQueryInput,
    SearchKBInput,
    delete_records,
    describe_stats,
    detect_anomalies,
    execute_tool_with_fallback,
    get_knowledge_base,
    linear_forecast,
    reset_db,
    run_query,
    search_knowledge_base,
)


# ============================================================================
# 1. ТЕСТИ ВАЛІДАЦІЇ PYDANTIC V2 СХЕМ (10 ТЕСТІВ)
# ============================================================================

def test_schema_run_query_valid():
    obj = RunQueryInput(table="sales", columns=["month", "revenue"], where_clause="year = 2026", aggregation="sum")
    assert obj.table == "sales"
    assert obj.aggregation == "sum"


def test_schema_run_query_invalid_table():
    with pytest.raises(ValidationError):
        RunQueryInput(table="unknown_table")


def test_schema_run_query_sql_injection_blocked():
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", where_clause="year = 2026; DROP TABLE sales")


def test_schema_run_query_invalid_aggregation():
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", aggregation="bad_agg")


def test_schema_describe_stats_validation():
    assert DescribeStatsInput(data_json="[10, 20, 30]").data_json == "[10, 20, 30]"
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json="{broken")
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json="[]")


def test_schema_detect_anomalies_validation():
    assert DetectAnomaliesInput(values=[1, 2, 3], method="Z-Score").method == "zscore"
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[1, 2], method="iqr")
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[1, 2, 3], method="dbscan")


def test_schema_linear_forecast_validation():
    assert LinearForecastInput(values=[10, 20], periods_ahead=3).periods_ahead == 3
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[10], periods_ahead=3)
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[10, 20], periods_ahead=0)


def test_schema_delete_records_validation():
    assert DeleteRecordsInput(table="sales", where_clause="year = 2025 AND month = 8").table == "sales"
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales", where_clause="  ")
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales", where_clause="id = 1; --")


def test_schema_search_kb_validation():
    assert SearchKBInput(query="IQR аномалії", top_k=2).top_k == 2
    with pytest.raises(ValidationError):
        SearchKBInput(query="ab", top_k=2)


def test_schema_plan_and_replan_validation():
    plan = Plan(goal="Аналіз", steps=[PlanStep(step_number=1, description="Запит продажів")])
    assert len(plan.steps) == 1
    with pytest.raises(ValidationError):
        Plan(goal="Порожній", steps=[])
    dec = ReplanDecision(action="finish", reasoning="Усі кроки готові", final_answer="Звіт")
    assert dec.action == "finish"


# ============================================================================
# 2. ТЕСТИ ІНСТРУМЕНТІВ, CHROMADB RAG ТА FALLBACK
# ============================================================================

def test_tool_run_query_and_aggregation():
    reset_db()
    res = json.loads(run_query.invoke({"table": "sales", "columns": ["month", "revenue"], "where_clause": "year = 2026"}))
    assert res["status"] == "ok" and res["data"]["row_count"] == 12

    agg = json.loads(run_query.invoke({"table": "sales", "columns": ["quarter", "revenue"], "where_clause": "year = 2026", "aggregation": "sum_by_quarter"}))
    assert agg["status"] == "ok" and len(agg["data"]["results"]) == 4


def test_tool_describe_stats():
    res = json.loads(describe_stats.invoke({"data_json": "[10, 20, 30, 40, 50]"}))
    assert res["status"] == "ok"
    assert res["data"]["mean"] == 30.0
    assert res["data"]["median"] == 30.0


def test_tool_detect_anomalies():
    vals = [120, 126, 135, 141, 149, 155, 160, 42, 168, 176, 355, 192]
    res_iqr = json.loads(detect_anomalies.invoke({"values": vals, "method": "iqr"}))
    found = [a["value"] for a in res_iqr["data"]["anomalies"]]
    assert 42.0 in found and 355.0 in found


def test_tool_linear_forecast():
    res = json.loads(linear_forecast.invoke({"values": [100.0, 110.0, 120.0, 130.0], "periods_ahead": 3}))
    assert [p["predicted_value"] for p in res["data"]["forecast"]] == [140.0, 150.0, 160.0]
    assert res["data"]["r_squared"] == 1.0


def test_tool_delete_records_and_reset():
    reset_db()
    initial = len(MOCK_DB["sales"])
    res = json.loads(delete_records.invoke({"table": "sales", "where_clause": "year = 2025 AND month = 8"}))
    assert res["data"]["deleted_count"] == 1
    assert len(MOCK_DB["sales"]) == initial - 1
    reset_db()
    assert len(MOCK_DB["sales"]) == initial


def test_tool_rag_chromadb():
    assert get_knowledge_base().collection.count() >= 8
    res = json.loads(search_knowledge_base.invoke({"query": "правило Тьюкі IQR", "top_k": 2}))
    assert res["status"] == "ok" and len(res["data"]["results"]) == 2


def test_fallback_strategy_on_error():
    raw, fb = execute_tool_with_fallback("detect_anomalies", {"values": [50.0, 50.0, 50.0, 50.0], "method": "zscore"})
    res = json.loads(raw)
    assert res["status"] == "ok" and res["fallback_used"] is True
    assert fb is not None and "iqr" in fb["strategy"]


# ============================================================================
# 3. ТЕСТИ REACT-ЦИКЛУ, ДЕТЕКЦІЇ ПОВТОРІВ, ТАЙМАУТУ ТА HITL (MOCK LLM)
# ============================================================================

class _FakeLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def bind_tools(self, tools: Any) -> "_FakeLLM":
        return self

    def invoke(self, messages: Any) -> AIMessage:
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def test_react_cycle_llm_tools_llm():
    reset_db()
    llm = _FakeLLM([
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "run_query", "args": {"table": "sales", "columns": ["revenue"], "where_clause": "year = 2026", "aggregation": "sum"}}]),
        AIMessage(content="Сумарна виручка за 2026 рік: 1 919 000."),
    ])
    graph = build_react_graph(llm=llm, max_steps=5, checkpointer=None, enable_hitl=False)
    res = graph.invoke({"messages": [HumanMessage(content="Виручка 2026")], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None})
    assert res["step_count"] == 2
    assert any(e.get("tool") == "run_query" for e in res["trajectory"])


def test_react_duplicate_detection():
    dup = {"name": "run_query", "args": {"table": "customers", "columns": ["name"]}}
    llm = _FakeLLM([
        AIMessage(content="", tool_calls=[dict(dup, id="1")]),
        AIMessage(content="", tool_calls=[dict(dup, id="2")]),
        AIMessage(content="", tool_calls=[dict(dup, id="3")]),
        AIMessage(content="Завершено."),
    ])
    graph = build_react_graph(llm=llm, max_steps=10, max_duplicate_calls=2, checkpointer=None, enable_hitl=False)
    res = graph.invoke({"messages": [HumanMessage(content="Клієнти")], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None})
    assert any(e.get("event") == "duplicate_blocked" for e in res["trajectory"])


def test_react_timeout_guard():
    llm = _FakeLLM([AIMessage(content="Не має викликатися")])
    graph = build_react_graph(llm=llm, timeout_seconds=1.0, checkpointer=None, enable_hitl=False)
    res = graph.invoke({"messages": [HumanMessage(content="Тест")], "step_count": 0, "start_time": time.time() - 5.0, "tool_call_history": [], "trajectory": [], "terminated_reason": None})
    assert res["terminated_reason"] == "timeout"


def test_react_hitl_interrupt_before_delete(tmp_path):
    reset_db()
    initial = len(MOCK_DB["sales"])
    cp = create_sqlite_checkpointer(os.path.join(tmp_path, "test_hitl.db"))
    llm = _FakeLLM([
        AIMessage(content="", tool_calls=[{"id": "d1", "name": "delete_records", "args": {"table": "sales", "where_clause": "year = 2025 AND month = 8"}}]),
        AIMessage(content="Видалено після затвердження."),
    ])
    graph = build_react_graph(llm=llm, checkpointer=cp, enable_hitl=True)
    cfg = {"configurable": {"thread_id": "t_hitl"}}

    graph.invoke({"messages": [HumanMessage(content="Видали серпень 2025")], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None}, config=cfg)
    assert graph.get_state(cfg).next == ("risky_tools",)
    assert len(MOCK_DB["sales"]) == initial

    res = graph.invoke(None, config=cfg)
    assert len(MOCK_DB["sales"]) == initial - 1
    assert "видалено" in res["messages"][-1].content.lower()
    reset_db()

