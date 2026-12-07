from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Описываем структуру состояния
class MyState(TypedDict):
    text: str
    step_count: int

# 2. Создаём узлы (функции)
def step_one(state: MyState):
    return {
        "text": state["text"] + " -> Шаг 1 пройден",
        "step_count": state["step_count"] + 1
    }

def step_two(state: MyState):
    return {
        "text": state["text"] + " -> Шаг 2 пройден",
        "step_count": state["step_count"] + 1
    }

# 3. Инициализируем граф
builder = StateGraph(MyState)

# Добавляем узлы
builder.add_node("first", step_one)
builder.add_node("second", step_two)

# Выстраиваем связи (рёбра)
builder.add_edge(START, "first")
builder.add_edge( "first", "second")
builder.add_edge("second", END)

# 4. Компилируем граф в исполняемое приложение
graph = builder.compile()

# 5. Запускаем
result = graph.invoke({"text": "Старт", "step_count": 0})
print(result)
# Вывод: {'text': 'Старт -> Шаг 1 пройден -> Шаг 2 пройден', 'step_count': 2}
