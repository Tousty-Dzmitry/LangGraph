import os
from typing import Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END

# 1. Загружаем переменные из файла .env в окружение программы
load_dotenv()

# Получаем ключ из окружения (если файла или ключа нет, вернётся None)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# 2. Определяем инструмент (функцию), который модель сможет вызывать самостоятельно
@tool
def multiply(a: int, b: int) -> int:
    """Умножает два целых числа."""
    return a * b

tools = [multiply]
tools_by_name = {t.name: t for t in tools}

# 3. Инициализируем языковую модель через OpenRouter
llm = ChatOpenAI(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    api_key=OPENROUTER_API_KEY,
    # Обязательно добавляем /api/v1 в конце адреса!
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

# Привязываем список инструментов к модели
llm_with_tools = llm.bind_tools(tools)

# 4. Узел (Node) вызова языковой модели
def call_model(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 5. Узел (Node) выполнения инструментов
def call_tools(state: MessagesState):
    last_message = state["messages"][-1]
    tool_messages = []

    for tool_call in last_message.tool_calls:
        tool_fn = tools_by_name[tool_call["name"]]
        observation = tool_fn.invoke(tool_call["args"])

        tool_messages.append({
            "role": "tool",
            "content": str(observation),
            "tool_call_id": tool_call["id"]
        })

    return {"messages": tool_messages}

# 6. Функция маршрутизации (условное ребро)
def should_continue(state: MessagesState) -> Literal["tools", END]:
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END

# 7. Собираем архитектуру графа
workflow = StateGraph(MessagesState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", call_tools)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

app = workflow.compile()

# 8. Тестируем работу агента

user_text = input("Введите ваш вопрос: ")

inputs = {
    "messages": [
        {"role": "user", "content": user_text}
    ]
}
# inputs = {"messages": [{"role": "user", "content": "Сколько будет 42 умножить на 19?"}]}
final_state = app.invoke(inputs)

print(final_state["messages"][-1].content)
