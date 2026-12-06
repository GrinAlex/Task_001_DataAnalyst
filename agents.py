"""Агенти Data Analyst у LangGraph: ReAct (HITL + SqliteSaver), Plan-and-Execute та Async ReAct."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config import invoke_structured
from tools import ALL_TOOLS, Plan, ReplanDecision, execute_tool_with_fallback

SYSTEM_PROMPT = """Ти — професійний AI-асистент Data Analyst.
Правила роботи:
1. Отримуй дані через run_query (таблиця 'sales': id, year, month, quarter, region, revenue, orders за 2025 і 2026 роки; таблиця 'customers': id, name, segment, region, ltv).
2. Використовуй describe_stats для статистики, detect_anomalies для викидів, linear_forecast для прогнозу.
3. Викликай search_knowledge_base ТІЛЬКИ для теоретичних питань, формул або вибору візуалізацій (не для простих обчислень).
4. Викликай delete_records ТІЛЬКИ за прямою вимогою користувача видалити записи з точною умовою where_clause.
5. Не повторюй однакові виклики інструментів. Відповідай українською з конкретними цифрами."""


class ReActState(TypedDict):
    """Стан графа ReAct-агента."""

    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    start_time: float
    tool_call_history: list[str]
    trajectory: list[dict[str, Any]]
    terminated_reason: Optional[str]


def _call_sig(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


# ============================================================================
# 1. REACT-АГЕНТ (ЗАХИСНІ МЕХАНІЗМИ + FALLBACK + HITL + SQLITESAVER)
# ============================================================================

def build_react_graph(
    llm: BaseChatModel,
    max_steps: int = 10,
    timeout_seconds: float = 120.0,
    max_duplicate_calls: int = 2,
    checkpointer: Any = None,
    enable_hitl: bool = True,
):
    """Компілює ReAct-агента з окремим вузлом risky_tools для Human-in-the-Loop."""
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: ReActState) -> dict[str, Any]:
        now = time.time()
        start_time = state.get("start_time") or now
        step_count = state.get("step_count", 0)
        trajectory = list(state.get("trajectory", []))

        # Захист 1: timeout
        if now - start_time > timeout_seconds:
            trajectory.append({"step": step_count, "node": "agent", "event": "timeout", "elapsed_sec": round(now - start_time, 2)})
            return {"messages": [AIMessage(content=f"Зупинено: перевищено timeout ({timeout_seconds:.0f} с).")], "terminated_reason": "timeout", "trajectory": trajectory}

        # Захист 2: max_steps
        if step_count >= max_steps:
            trajectory.append({"step": step_count, "node": "agent", "event": "max_steps_reached"})
            return {"messages": [AIMessage(content=f"Зупинено: досягнуто ліміт кроків (max_steps={max_steps}).")], "terminated_reason": "max_steps", "trajectory": trajectory}

        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        t0 = time.perf_counter()
        response = llm_with_tools.invoke(messages)
        duration = round(time.perf_counter() - t0, 3)

        new_step = step_count + 1
        trajectory.append(
            {
                "step": new_step,
                "node": "agent",
                "duration_sec": duration,
                "tool_calls": [{"name": tc["name"], "args": tc["args"]} for tc in (getattr(response, "tool_calls", None) or [])],
                "content_preview": str(response.content)[:300],
            }
        )
        return {"messages": [response], "step_count": new_step, "start_time": start_time, "trajectory": trajectory}

    def _run_tools(state: ReActState, node_label: str) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        history = list(state.get("tool_call_history", []))
        trajectory = list(state.get("trajectory", []))
        tool_messages: list[ToolMessage] = []

        for tc in tool_calls:
            name, args, tc_id = tc["name"], tc.get("args", {}), tc["id"]
            sig = _call_sig(name, args)

            # Захист 3: детекція повторних викликів
            if history.count(sig) >= max_duplicate_calls:
                warn = json.dumps({"status": "error", "error": f"Заблоковано повторний виклик '{name}' із тими самими аргументами."}, ensure_ascii=False)
                tool_messages.append(ToolMessage(content=warn, tool_call_id=tc_id, name=name))
                trajectory.append({"step": state.get("step_count", 0), "node": node_label, "event": "duplicate_blocked", "tool": name})
                continue

            history.append(sig)
            t0 = time.perf_counter()
            result_str, fb_info = execute_tool_with_fallback(name, args)
            tool_messages.append(ToolMessage(content=result_str, tool_call_id=tc_id, name=name))
            trajectory.append(
                {
                    "step": state.get("step_count", 0),
                    "node": node_label,
                    "tool": name,
                    "args": args,
                    "duration_sec": round(time.perf_counter() - t0, 3),
                    "fallback": fb_info,
                    "result_preview": result_str[:300],
                }
            )

        return {"messages": tool_messages, "tool_call_history": history, "trajectory": trajectory}

    def safe_tools_node(state: ReActState) -> dict[str, Any]:
        return _run_tools(state, "safe_tools")

    def risky_tools_node(state: ReActState) -> dict[str, Any]:
        return _run_tools(state, "risky_tools")

    def route_after_agent(state: ReActState) -> str:
        if state.get("terminated_reason"):
            return END
        tool_calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if not tool_calls:
            return END
        return "risky_tools" if any(tc["name"] == "delete_records" for tc in tool_calls) else "safe_tools"

    builder = StateGraph(ReActState)
    builder.add_node("agent", agent_node)
    builder.add_node("safe_tools", safe_tools_node)
    builder.add_node("risky_tools", risky_tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END})
    builder.add_edge("safe_tools", "agent")
    builder.add_edge("risky_tools", "agent")

    interrupt_nodes = ["risky_tools"] if (enable_hitl and checkpointer is not None) else None
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)


def create_sqlite_checkpointer(db_path: str) -> SqliteSaver:
    """Створює SqliteSaver для збереження/відновлення стану."""
    return SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))


def run_react_query(graph, query: str, thread_id: str = "default_thread") -> dict[str, Any]:
    """Запускає один запит у ReAct-агенті."""
    return graph.invoke(
        {"messages": [HumanMessage(content=query)], "start_time": time.time(), "terminated_reason": None},
        config={"configurable": {"thread_id": thread_id}},
    )


# ============================================================================
# 2. PLAN-AND-EXECUTE АГЕНТ (PLANNER -> EXECUTOR -> REPLANNER)
# ============================================================================

class PlanExecuteState(TypedDict):
    """Стан графа Plan-and-Execute."""

    input_query: str
    plan: list[dict[str, Any]]
    past_steps: list[dict[str, Any]]
    replan_count: int
    final_answer: Optional[str]
    trajectory: list[dict[str, Any]]
    start_time: float


PLANNER_PROMPT = """Ти — старший Data Analyst-архітектор.
Розклади складний аналітичний запит на 3–6 послідовних кроків.
Інструменти: run_query (таблиця 'sales' за 2025/2026), describe_stats, detect_anomalies, linear_forecast, search_knowledge_base."""

REPLANNER_PROMPT = """Ти — контролер якості Plan-and-Execute (replanner).
Оціни мету, виконані кроки та залишок плану й обери action:
- 'continue' — продовжити виконання наступного кроку;
- 'replan' — змінити кроки, якщо проміжні дані потребують іншої стратегії;
- 'finish' — усі дані зібрано; сформуй повну структуровану відповідь українською у final_answer."""


def build_plan_execute_graph(
    llm: BaseChatModel,
    max_replans: int = 8,
    executor_max_steps: int = 6,
    timeout_seconds: float = 180.0,
    checkpointer: Any = None,
):
    """Компілює Plan-and-Execute граф із вкладеним ReAct-виконавцем."""
    executor_react = build_react_graph(llm=llm, max_steps=executor_max_steps, timeout_seconds=60.0, checkpointer=None, enable_hitl=False)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        t0 = time.perf_counter()
        plan_obj: Plan = invoke_structured(
            llm, Plan, [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=f"Склади план для:\n{state['input_query']}")]
        )
        steps_dicts = [s.model_dump() for s in plan_obj.steps]
        traj = list(state.get("trajectory", []))
        traj.append({"node": "planner", "duration_sec": round(time.perf_counter() - t0, 3), "goal": plan_obj.goal, "planned_steps": steps_dicts})
        return {"plan": steps_dicts, "past_steps": [], "replan_count": 0, "start_time": state.get("start_time") or time.time(), "trajectory": traj}

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        plan = list(state.get("plan", []))
        past_steps = list(state.get("past_steps", []))
        traj = list(state.get("trajectory", []))
        if not plan:
            return {"plan": []}

        step, remaining = plan[0], plan[1:]
        context = "\n".join(f"- Крок {p['step_number']} ({p['description']}): {p['result']}" for p in past_steps) or "Немає."
        prompt = (
            f"Мета: {state['input_query']}\nПопередні результати:\n{context}\n\n"
            f"ВИКОНАЙ КРОК №{step['step_number']}: {step['description']} (очікуваний tool: {step.get('expected_tool', 'auto')}). "
            "Поверни стислий результат із цифрами."
        )

        t0 = time.perf_counter()
        exec_res = executor_react.invoke(
            {"messages": [HumanMessage(content=prompt)], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None}
        )
        answer = str(exec_res["messages"][-1].content)
        past_steps.append({"step_number": step["step_number"], "description": step["description"], "result": answer, "sub_steps": exec_res.get("step_count", 0)})
        traj.append(
            {
                "node": "executor",
                "step_number": step["step_number"],
                "description": step["description"],
                "duration_sec": round(time.perf_counter() - t0, 3),
                "sub_steps": exec_res.get("step_count", 0),
                "result_preview": answer[:300],
            }
        )
        return {"plan": remaining, "past_steps": past_steps, "trajectory": traj}

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        traj = list(state.get("trajectory", []))
        replan_count = state.get("replan_count", 0) + 1
        force_finish = replan_count > max_replans or (time.time() - (state.get("start_time") or time.time())) > timeout_seconds

        prompt = (
            f"Мета: {state['input_query']}\n"
            f"Виконано:\n{json.dumps(state.get('past_steps', []), ensure_ascii=False, indent=2)}\n"
            f"Залишок плану:\n{json.dumps(state.get('plan', []), ensure_ascii=False, indent=2)}\n"
        )
        if force_finish or not state.get("plan"):
            prompt += "Усі кроки завершено або досягнуто ліміт — обери action='finish' і заповни final_answer."

        t0 = time.perf_counter()
        decision: ReplanDecision = invoke_structured(
            llm, ReplanDecision, [SystemMessage(content=REPLANNER_PROMPT), HumanMessage(content=prompt)]
        )
        new_plan = list(state.get("plan", []))
        final_answer = decision.final_answer

        if decision.action == "replan" and decision.updated_steps and not force_finish:
            new_plan = [s.model_dump() for s in decision.updated_steps]
        elif decision.action == "finish" or force_finish or not new_plan:
            new_plan = []
            if not final_answer:
                final_answer = "\n\n".join(f"**Крок {p['step_number']}:** {p['result']}" for p in state.get("past_steps", []))

        traj.append(
            {
                "node": "replanner",
                "replan_count": replan_count,
                "duration_sec": round(time.perf_counter() - t0, 3),
                "action": "finish" if final_answer else decision.action,
                "reasoning": decision.reasoning,
                "remaining_steps": len(new_plan),
            }
        )
        return {"plan": new_plan, "replan_count": replan_count, "final_answer": final_answer, "trajectory": traj}

    builder = StateGraph(PlanExecuteState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("replanner", replanner_node)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", lambda s: END if (s.get("final_answer") or not s.get("plan")) else "executor", {"executor": "executor", END: END})
    return builder.compile(checkpointer=checkpointer)


# ============================================================================
# 3. ASYNC REACT-АГЕНТ (ASYNCSQLITESAVER + AINVOKE)
# ============================================================================

def build_async_react_graph(llm: BaseChatModel, checkpointer: AsyncSqliteSaver, max_steps: int = 10, timeout_seconds: float = 120.0):
    """Створює асинхронний ReAct-граф із AsyncSqliteSaver."""
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    async def async_agent_node(state: ReActState) -> dict[str, Any]:
        now = time.time()
        start_time = state.get("start_time") or now
        step_count = state.get("step_count", 0)
        if now - start_time > timeout_seconds:
            return {"messages": [AIMessage(content="Зупинено за таймаутом (async).")], "terminated_reason": "timeout"}
        if step_count >= max_steps:
            return {"messages": [AIMessage(content="Досягнуто max_steps (async).")], "terminated_reason": "max_steps"}

        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response], "step_count": step_count + 1, "start_time": start_time}

    async def async_tools_node(state: ReActState) -> dict[str, Any]:
        tool_calls = getattr(state["messages"][-1], "tool_calls", None) or []
        tool_messages = []
        for tc in tool_calls:
            res_str, _ = await asyncio.to_thread(execute_tool_with_fallback, tc["name"], tc.get("args", {}))
            tool_messages.append(ToolMessage(content=res_str, tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": tool_messages}

    builder = StateGraph(ReActState)
    builder.add_node("async_agent", async_agent_node)
    builder.add_node("async_tools", async_tools_node)
    builder.add_edge(START, "async_agent")
    builder.add_conditional_edges(
        "async_agent",
        lambda s: END if (s.get("terminated_reason") or not getattr(s["messages"][-1], "tool_calls", None)) else "async_tools",
        {"async_tools": "async_tools", END: END},
    )
    builder.add_edge("async_tools", "async_agent")
    return builder.compile(checkpointer=checkpointer)


async def run_async_query(llm: BaseChatModel, query: str, db_path: str = "async_checkpoints.db", thread_id: str = "async_1") -> dict[str, Any]:
    """Запускає асинхронний запит через ainvoke та повертає знімок стану з AsyncSqliteSaver."""
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = build_async_react_graph(llm=llm, checkpointer=checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content=query)], "step_count": 0, "start_time": time.time(), "tool_call_history": [], "trajectory": [], "terminated_reason": None},
            config=config,
        )
        snap = await graph.aget_state(config)
        return {"answer": str(res["messages"][-1].content), "steps": res.get("step_count", 0), "checkpoint_messages": len(snap.values.get("messages", []))}