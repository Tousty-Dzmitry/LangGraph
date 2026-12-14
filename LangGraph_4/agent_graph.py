"""
Реализация многоагентной схемы на LangGraph:
Supervisor → 3 параллельных агента поиска → Агрегатор → Запись в .md
"""
from typing import Annotated, List, Literal
from dataclasses import dataclass, field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

# ──────────────────
# Состояние графа
# ──────────────────
@dataclass
class AgentState:
    messages: Annotated[List[BaseMessage], add_messages] = field(default_factory=list)
    topic: str = ""                    # исходная тема от пользователя
    subtopics: List[str] = field(default_factory=list)  # темы A, B, C
    search_results: List[str] = field(default_factory=list)  # результаты от агентов
    final_report: str = ""             # итоговый отчёт


# ──────────────────
# Инструменты (моки для примера)
# ──────────────────
@tool
def search_topic_a(query: str) -> str:
    """Поиск информации по теме A."""
    return f"[Тема A] Найдено по запросу '{query}': данные об архитектуре, паттернах, best practices."


@tool
def search_topic_b(query: str) -> str:
    """Поиск информации по теме B."""
    return f"[Тема B] Найдено по запросу '{query}': данные об оптимизации, производительности, метриках."


@tool
def search_topic_c(query: str) -> str:
    """Поиск информации по теме C."""
    return f"[Тема C] Найдено по запросу '{query}': данные о безопасности, авторизации, шифровании."


# ──────────────────
# LLM
# ──────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) if os.getenv("OPENAI_API_KEY") else None


# ──────────────────
# Узлы графа
# ──────────────────
def supervisor_router(state: AgentState) -> AgentState:
    """
    Supervisor: анализирует запрос, разбивает на подтемы A/B/C
    и решает, какие агенты запускать.
    """
    user_msg = state.messages[-1].content if state.messages else ""
    state.topic = user_msg
    
    # Простая эвристика: всегда запускаем всех трёх агентов
    # В реальности здесь может быть LLM-классификатор
    state.subtopics = ["тема A: архитектура", "тема B: производительность", "тема C: безопасность"]
    return state


def agent_search_a(state: AgentState) -> AgentState:
    """Агент 1: поиск по теме A."""
    query = state.subtopics[0] if state.subtopics else state.topic
    result = search_topic_a.invoke({"query": query})
    state.search_results.append(result)
    return state


def agent_search_b(state: AgentState) -> AgentState:
    """Агент 2: поиск по теме B."""
    query = state.subtopics[1] if len(state.subtopics) > 1 else state.topic
    result = search_topic_b.invoke({"query": query})
    state.search_results.append(result)
    return state


def agent_search_c(state: AgentState) -> AgentState:
    """Агент 3: поиск по теме C."""
    query = state.subtopics[2] if len(state.subtopics) > 2 else state.topic
    result = search_topic_c.invoke({"query": query})
    state.search_results.append(result)
    return state


def aggregator_node(state: AgentState) -> AgentState:
    """
    Агрегатор: собирает результаты от всех агентов,
    формирует итоговый Markdown-отчёт.
    """
    md_lines = [
        f"# Отчёт по теме: {state.topic}\n",
        "## Результаты поиска\n"
    ]
    for i, result in enumerate(state.search_results, 1):
        md_lines.append(f"### Результат {i}\n{result}\n")
    
    state.final_report = "\n".join(md_lines)
    state.messages.append(AIMessage(content=state.final_report))
    return state


def write_to_md(state: AgentState) -> AgentState:
    """Записывает отчёт в .md файл."""
    filename = "report.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(state.final_report)
    state.messages.append(AIMessage(content=f"✅ Отчёт сохранён в {filename}"))
    return state


# ──────────────────
# Построение графа
# ──────────────────
builder = StateGraph(AgentState)

# Добавляем узлы
builder.add_node("supervisor", supervisor_router)
builder.add_node("agent_a", agent_search_a)
builder.add_node("agent_b", agent_search_b)
builder.add_node("agent_c", agent_search_c)
builder.add_node("aggregator", aggregator_node)
builder.add_node("writer", write_to_md)

# Вход
builder.add_edge(START, "supervisor")

# Supervisor → три параллельных агента (fan-out)
builder.add_edge("supervisor", "agent_a")
builder.add_edge("supervisor", "agent_b")
builder.add_edge("supervisor", "agent_c")

# Все агенты → агрегатор (fan-in)
builder.add_edge("agent_a", "aggregator")
builder.add_edge("agent_b", "aggregator")
builder.add_edge("agent_c", "aggregator")

# Агрегатор → запись в файл → конец
builder.add_edge("aggregator", "writer")
builder.add_edge("writer", END)

graph = builder.compile()


# ──────────────────
# Запуск
# ──────────────────
if __name__ == "__main__":
    initial_state = AgentState(
        messages=[HumanMessage(content="Расскажи про микросервисную архитектуру")]
    )
    
    print("🚀 Запуск графа...")
    final_state = graph.invoke(initial_state)
    
    print("\n📄 Итоговый отчёт:")
    print(final_state["final_report"])
    print("\n✅ Готово! Проверьте report.md")