"""Єдиний скрипт усіх демонстрацій та бенчмарків Data Analyst-агента.

Приклади запуску:
  python run_demos.py                  # запустити все
  python run_demos.py --only hitl      # лише HITL (reject + approve)
  python run_demos.py --only bench     # лише порівняння ReAct vs Plan-and-Execute
  python run_demos.py --only providers # лише порівняння OpenAI vs Gemini vs Ollama
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage

from agents import (
    build_plan_execute_graph,
    build_react_graph,
    create_sqlite_checkpointer,
    run_async_query,
    run_react_query,
)
from config import get_llm, save_trajectory
from tools import MOCK_DB, execute_tool_with_fallback, get_knowledge_base, reset_db

MAIN_TASK_2026 = (
    "Проаналізуй дані продажів за 2026 рік із таблиці sales: "
    "1) обчисли щомісячну виручку; "
    "2) знайди місяць із найбільшим зростанням порівняно з попереднім місяцем; "
    "3) вияви аномалії (викиди); "
    "4) побудуй лінійний прогноз на наступний квартал (3 місяці)."
)


def demo_mermaid(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + "\n1. ВІЗУАЛІЗАЦІЯ ГРАФІВ (draw_mermaid)\n" + "=" * 70)
    llm = get_llm(provider=provider)
    react_mmd = build_react_graph(llm=llm, checkpointer=None, enable_hitl=False).get_graph().draw_mermaid()
    pe_mmd = build_plan_execute_graph(llm=llm).get_graph().draw_mermaid()

    with open("react_graph.mmd", "w", encoding="utf-8") as f:
        f.write(react_mmd)
    with open("plan_execute_graph.mmd", "w", encoding="utf-8") as f:
        f.write(pe_mmd)
    print("Збережено Mermaid-діаграми: react_graph.mmd та plan_execute_graph.mmd")


def demo_fallback() -> None:
    print("\n" + "=" * 70 + "\n2. ДЕМОНСТРАЦІЯ FALLBACK-СТРАТЕГІЇ\n" + "=" * 70)
    res1, fb1 = execute_tool_with_fallback("detect_anomalies", {"values": [100.0, 100.0, 100.0, 100.0], "method": "zscore"})
    print(f"[Fallback 1] {fb1}\nВідповідь: {res1}")

    res2, fb2 = execute_tool_with_fallback("run_query", {"table": "sales", "columns": ["bad_col"], "where_clause": "year = 2026 AND month = 1"})
    print(f"\n[Fallback 2] {fb2}\nВідповідь: {res2[:250]}...")


def demo_rag(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + "\n3. ДЕМОНСТРАЦІЯ AGENTIC RAG (ChromaDB)\n" + "=" * 70)
    print(f"Документів у ChromaDB: {get_knowledge_base().collection.count()}")
    graph = build_react_graph(llm=get_llm(provider=provider), checkpointer=None, enable_hitl=False)

    r1 = run_react_query(graph, "Чим метод IQR кращий за Z-score для фінансових даних і який графік обрати для викидів?")
    print(f"[Теоретичний запит] Інструменти: {[e['tool'] for e in r1['trajectory'] if e.get('tool')]}")
    print(f"Відповідь: {str(r1['messages'][-1].content)[:400]}...\n")

    r2 = run_react_query(graph, "Порахуй кількість клієнтів у таблиці customers.")
    print(f"[Прямий запит до БД] Інструменти: {[e['tool'] for e in r2['trajectory'] if e.get('tool')]}")
    print(f"Відповідь: {r2['messages'][-1].content}")


def demo_checkpoint(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + "\n4. ДЕМОНСТРАЦІЯ CHECKPOINTER (SqliteSaver + get_state)\n" + "=" * 70)
    db_path = "session_checkpoints.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    llm = get_llm(provider=provider)
    thread_id = "analyst_session_2026"
    config = {"configurable": {"thread_id": thread_id}}

    g1 = build_react_graph(llm=llm, checkpointer=create_sqlite_checkpointer(db_path), enable_hitl=True)
    r1 = run_react_query(g1, "Яка сумарна виручка компанії за 2026 рік у таблиці sales?", thread_id=thread_id)
    print(f"[Запит 1] {r1['messages'][-1].content}")

    snap1 = g1.get_state(config)
    print(f"[get_state()] Повідомлень: {len(snap1.values['messages'])}, step_count={snap1.values['step_count']}, next={snap1.next}")

    # Імітація перезапуску: нове підключення до тієї ж SQLite БД
    g2 = build_react_graph(llm=llm, checkpointer=create_sqlite_checkpointer(db_path), enable_hitl=True)
    r2 = run_react_query(g2, "А який місяць того ж року мав мінімальну виручку?", thread_id=thread_id)
    print(f"[Запит 2 після відновлення] {r2['messages'][-1].content}")


def demo_hitl(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + "\n5. ДЕМОНСТРАЦІЯ HUMAN-IN-THE-LOOP (delete_records: REJECT + APPROVE)\n" + "=" * 70)
    reset_db()
    db_path = "hitl_checkpoints.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    graph = build_react_graph(llm=get_llm(provider=provider), checkpointer=create_sqlite_checkpointer(db_path), enable_hitl=True)

    # Сценарій 1: REJECT
    before = len(MOCK_DB["sales"])
    cfg_rej = {"configurable": {"thread_id": "hitl_reject"}}
    graph.invoke({"messages": [HumanMessage(content="Видали з таблиці sales запис за серпень 2025 року (year = 2025 AND month = 8).")], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None}, config=cfg_rej)
    state = graph.get_state(cfg_rej)
    pending = getattr(state.values["messages"][-1], "tool_calls", [])
    print(f"[REJECT] Зупинка перед: {state.next} | Виклик: {pending}")

    rej_msgs = [
        ToolMessage(content=json.dumps({"status": "error", "error": "Операцію delete_records ВІДХИЛЕНО оператором (HITL)."}, ensure_ascii=False), tool_call_id=tc["id"], name=tc["name"])
        for tc in pending
    ]
    graph.update_state(cfg_rej, {"messages": rej_msgs}, as_node="risky_tools")
    res_rej = graph.invoke(None, config=cfg_rej)
    print(f"[REJECT] Відповідь: {res_rej['messages'][-1].content}")
    print(f"[REJECT] Записів у sales до/після: {before} -> {len(MOCK_DB['sales'])}\n")

    # Сценарій 2: APPROVE
    before = len(MOCK_DB["sales"])
    cfg_app = {"configurable": {"thread_id": "hitl_approve"}}
    graph.invoke({"messages": [HumanMessage(content="Видали з таблиці sales запис за серпень 2025 року (year = 2025 AND month = 8).")], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None}, config=cfg_app)
    state = graph.get_state(cfg_app)
    print(f"[APPROVE] Зупинка перед: {state.next} -> Підтверджуємо виконання")
    res_app = graph.invoke(None, config=cfg_app)
    print(f"[APPROVE] Відповідь: {res_app['messages'][-1].content}")
    print(f"[APPROVE] Записів у sales до/після: {before} -> {len(MOCK_DB['sales'])}")
    reset_db()


def demo_async(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + "\n6. ДЕМОНСТРАЦІЯ ASYNC-АГЕНТА (AsyncSqliteSaver + ainvoke)\n" + "=" * 70)
    db_path = "async_checkpoints.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    res = asyncio.run(run_async_query(get_llm(provider=provider), "Яка середня та медіанна виручка за 2026 рік у sales?", db_path=db_path))
    print(f"Кроків: {res['steps']} | Повідомлень у AsyncSqliteSaver: {res['checkpoint_messages']}\nВідповідь: {res['answer']}")


def demo_benchmark_react_vs_pe(provider: str = "openai") -> None:
    print("\n" + "=" * 70 + f"\n7. ПОРІВНЯННЯ ReAct vs Plan-and-Execute ({provider})\n" + "=" * 70)
    llm = get_llm(provider=provider)
    rows: list[dict[str, Any]] = []

    # ReAct
    t0 = time.perf_counter()
    r_out = run_react_query(build_react_graph(llm=llm, max_steps=10, timeout_seconds=120.0), MAIN_TASK_2026, thread_id="bench_react")
    r_time = round(time.perf_counter() - t0, 2)
    r_ans = str(r_out["messages"][-1].content)
    save_trajectory(r_out.get("trajectory", []), "trajectory.json", {"agent": "ReAct", "provider": provider})
    rows.append({"arch": "ReAct", "steps": r_out.get("step_count", 0), "time": r_time, "len": len(r_ans), "full": ("прогноз" in r_ans.lower() and ("аномал" in r_ans.lower() or "викид" in r_ans.lower()))})

    # Plan-and-Execute
    t0 = time.perf_counter()
    pe_out = build_plan_execute_graph(llm=llm).invoke({"input_query": MAIN_TASK_2026, "plan": [], "past_steps": [], "replan_count": 0, "final_answer": None, "trajectory": [], "start_time": time.time()})
    pe_time = round(time.perf_counter() - t0, 2)
    pe_ans = str(pe_out.get("final_answer", ""))
    save_trajectory(pe_out.get("trajectory", []), "trajectory_plan_execute.json", {"agent": "Plan-and-Execute", "provider": provider})
    sub = sum(p.get("sub_steps", 0) for p in pe_out.get("past_steps", []))
    rows.append({"arch": "Plan-and-Execute", "steps": f"{len(pe_out.get('past_steps', []))} плану ({sub} LLM)", "time": pe_time, "len": len(pe_ans), "full": ("прогноз" in pe_ans.lower() and ("аномал" in pe_ans.lower() or "викид" in pe_ans.lower()))})

    print("\n| Архітектура | Кроки | Час (с) | Довжина | Аномалії + Прогноз |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arch']} | {r['steps']} | {r['time']} | {r['len']} | {'Так' if r['full'] else 'Частково'} |")
    print("\nJSON-лог траєкторії збережено у trajectory.json")


def demo_providers() -> None:
    print("\n" + "=" * 70 + "\n8. ПОРІВНЯННЯ LLM-ПРОВАЙДЕРІВ (OpenAI vs Gemini vs Ollama)\n" + "=" * 70)
    task = "Витягни виручку за 2026 рік із sales, знайди аномалії методом iqr та обчисли описову статистику."
    print("\n| Провайдер | Статус | Кроки | Час (с) | Інструменти |")
    print("|---|---|---|---|---|")
    for prov in ["openai", "gemini", "ollama"]:
        try:
            t0 = time.perf_counter()
            out = run_react_query(build_react_graph(llm=get_llm(provider=prov), max_steps=8), task, thread_id=f"p_{prov}")
            elapsed = round(time.perf_counter() - t0, 2)
            used = ", ".join(
                e["tool"] for e in out.get("trajectory", [])
                if e.get("tool") and e.get("event") != "duplicate_blocked"
            ) or "none"
            print(f"| {prov} | OK | {out.get('step_count', 0)} | {elapsed} | {used} |")
        except Exception as exc:
            print(f"| {prov} | ERROR: {str(exc)[:55]} | - | - | - |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск демонстрацій Data Analyst-агента")
    parser.add_argument("--provider", default="openai", choices=["openai", "gemini", "ollama"])
    parser.add_argument("--only", default="all", choices=["all", "mermaid", "fallback", "rag", "checkpoint", "hitl", "async", "bench", "providers"])
    args = parser.parse_args()

    actions = {
        "mermaid": lambda: demo_mermaid(args.provider),
        "fallback": demo_fallback,
        "rag": lambda: demo_rag(args.provider),
        "checkpoint": lambda: demo_checkpoint(args.provider),
        "hitl": lambda: demo_hitl(args.provider),
        "async": lambda: demo_async(args.provider),
        "bench": lambda: demo_benchmark_react_vs_pe(args.provider),
        "providers": demo_providers,
    }
    if args.only == "all":
        for fn in actions.values():
            fn()
    else:
        actions[args.only]()


if __name__ == "__main__":
    main()