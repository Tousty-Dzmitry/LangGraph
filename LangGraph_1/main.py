"""Ансамбль агентов на LangGraph: математик и поиск в интернете.

Маршрутизатор решает, кого звать, и через Send запускает специалистов
параллельно. Поиском управляет локальная qwen2.5:7b: она вызывает
инструмент search_web и по сниппетам пишет краткий ответ.
Синтезатор собирает ответы специалистов в один итог.

Запуск:
    python main.py
    python main.py "сколько будет 12 * (7 + 3) и что такое LangGraph"
"""

from __future__ import annotations

import json
import operator
import re
import sys
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents import SEARCH_MODEL, _SEARCH_TOOL, ask_ollama, search_web, solve_math


class EnsembleState(TypedDict):
    query: str
    route: list[str]
    math_result: str
    search_messages: list[dict]
    search_results: list[dict[str, str]]
    search_answer: str
    notes: Annotated[list[str], operator.add]
    answer: str


AgentName = Literal["mathematician", "web_search"]


def route_query(query: str) -> list[AgentName]:
    """Выбирает специалистов по тексту запроса. Оба могут работать вместе."""
    text = query.lower()
    wants_math = bool(
        re.search(r"\d\s*[-+*/]\s*\d", text)
        or re.search(
            r"\b(посчитай|вычисли|сколько будет|арифметик|уравнен|процент|"
            r"плюс|минус|умножить|разделить|степень)\b",
            text,
        )
    )
    wants_search = bool(
        re.search(
            r"\b(найди|поищи|поиск|интернет|что такое|кто такой|новости|"
            r"актуальн|сегодня|курс|погода|ссылк)\b",
            text,
        )
        or not wants_math
    )
    agents: list[AgentName] = []
    if wants_math:
        agents.append("mathematician")
    if wants_search:
        agents.append("web_search")
    return agents


def router(state: EnsembleState) -> dict:
    agents = route_query(state["query"])
    labels = {"mathematician": "математик", "web_search": "поиск"}
    chosen = ", ".join(labels[name] for name in agents)
    return {"route": agents, "notes": [f"Маршрутизатор выбрал: {chosen}."]}


def fan_out(state: EnsembleState) -> list[Send]:
    """Параллельный запуск выбранных агентов. Каждый получает только запрос."""
    return [Send(name, {"query": state["query"]}) for name in state["route"]]


def mathematician(state: dict) -> dict:
    try:
        result = solve_math(state["query"])
        note = f"Математик: {result}."
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        result = ""
        note = f"Математик не смог посчитать: {error}."
    return {"math_result": result, "notes": [note]}


def web_search(state: dict) -> dict:
    """qwen2.5:7b формулирует запрос и решает вызвать поиск."""
    messages = [
        {
            "role": "system",
            "content": (
                "Ты агент веб-поиска. Вызови search_web ровно один раз "
                "с коротким запросом по сути вопроса. Не считай арифметику."
            ),
        },
        {"role": "user", "content": state["query"]},
    ]
    try:
        message = ask_ollama(messages, tools=[_SEARCH_TOOL])
    except Exception as error:
        return {
            "search_messages": messages,
            "search_results": [],
            "notes": [f"{SEARCH_MODEL} недоступна: {error}."],
        }
    return {
        "search_messages": messages + [message],
        "notes": [f"{SEARCH_MODEL} подготовила поисковый запрос."],
    }


def run_search(state: EnsembleState) -> dict:
    """Выполняет вызов search_web, который запросила модель."""
    message = state["search_messages"][-1]
    calls = message.get("tool_calls") or []
    if not calls:
        return {
            "search_results": [],
            "search_messages": state["search_messages"]
            + [{"role": "tool", "content": "Поиск не вызывался."}],
            "notes": ["Модель не вызвала поиск, отвечаю по исходному запросу."],
        }

    call = calls[0]
    arguments = call.get("function", {}).get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    query = arguments.get("query") or state["query"]
    try:
        results = search_web(query)
        payload = json.dumps(results, ensure_ascii=False)
        titles = "; ".join(item["title"] for item in results)
        note = f"Поиск по запросу «{query}»: {titles}."
    except Exception as error:
        results = []
        payload = f"Ошибка поиска: {error}"
        note = f"Поиск не удался: {error}."
    return {
        "search_results": results,
        "search_messages": state["search_messages"]
        + [{"role": "tool", "content": payload}],
        "notes": [note],
    }


def explain_search(state: EnsembleState) -> dict:
    """Модель кратко отвечает, опираясь только на сниппеты."""
    messages = state["search_messages"] + [
        {
            "role": "user",
            "content": (
                "Ответь на исходный вопрос в 2-4 предложениях, "
                "только по результатам поиска. Укажи источники ссылками."
            ),
        }
    ]
    try:
        message = ask_ollama(messages)
        text = (message.get("content") or "").strip()
    except Exception as error:
        text = ""
        return {
            "search_answer": text,
            "notes": [f"{SEARCH_MODEL} не сформулировала ответ: {error}."],
        }
    if not text:
        return {"search_answer": "", "notes": ["Модель вернула пустой ответ."]}
    return {"search_answer": text, "notes": [f"{SEARCH_MODEL} сформулировала ответ."]}


def synthesize(state: EnsembleState) -> dict:
    parts: list[str] = []
    if state.get("math_result"):
        parts.append(f"Расчёт: {state['math_result']}.")
    if state.get("search_answer"):
        parts.append(state["search_answer"])
    results = state.get("search_results") or []
    if results:
        lines = [
            f"{index}. {item['title']} — {item['url']}"
            for index, item in enumerate(results, start=1)
        ]
        parts.append("Источники:\n" + "\n".join(lines))
    if not parts:
        parts.append("Агенты не смогли подготовить ответ. Уточните запрос.")
    return {"answer": "\n\n".join(parts)}


def build_graph():
    graph = StateGraph(EnsembleState)
    graph.add_node("router", router)
    graph.add_node("mathematician", mathematician)
    graph.add_node("web_search", web_search)
    graph.add_node("run_search", run_search)
    graph.add_node("explain_search", explain_search)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        fan_out,
        ["mathematician", "web_search"],
    )
    graph.add_edge("mathematician", "synthesize")
    graph.add_edge("web_search", "run_search")
    graph.add_edge("run_search", "explain_search")
    graph.add_edge("explain_search", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


def main() -> None:
    query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Посчитай 12 * (7 + 3) и найди, что такое LangGraph"
    )
    app = build_graph()
    result = app.invoke(
        {
            "query": query,
            "route": [],
            "math_result": "",
            "search_messages": [],
            "search_results": [],
            "search_answer": "",
            "notes": [],
            "answer": "",
        }
    )

    print(f"Запрос: {query}\n")
    print("Ход ансамбля:")
    for note in result["notes"]:
        print(f"- {note}")
    print(f"\nОтвет:\n{result['answer']}")

    png_bytes = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as image:
        image.write(png_bytes)
    print("\nСхема графа сохранена в graph.png")


if __name__ == "__main__":
    main()
