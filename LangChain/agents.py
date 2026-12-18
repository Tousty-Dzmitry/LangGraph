# from langchain_openai.chat_models import ChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.runnables import chain
# from openai.types.beta.agents.environments import template_create_params
#
# # the building dlocks
#
# template = ChatPromptTemplate.from_messages([
#     ('system', 'ты полезный помощник.'),
#     ('human', '{question}'),
# ])
#
# model = ChatOpenAI
#
# # объединяет их в функцию
# # декоратор @chain добавляет вашему коду интерфейс Runnable, как у остальных компанентов
#
# @chain
# def chatbot (values):
#
#     prompt = template.invoke(values)
#     return model.invoke(prompt)
#
# # используем метод invoke
#
# chatbot.invoke({"quastion": "Кто является поставщиком LLM?"})

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain

# Загружаем ключ OPENROUTER_API_KEY из файла .env
load_dotenv()

# 1. Шаблон промпта
template = ChatPromptTemplate.from_messages([
    ("system", "Ты полезный помощник."),
    ("human", "{question}"),
])

# 2. Инициализируем модель NVIDIA Nemotron на OpenRouter
model = ChatOpenAI(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# 3. Объединяем шаблон и модель через декоратор @chain
@chain
def chatbot(values):
    prompt = template.invoke(values)
    return model.invoke(prompt)

# 4. Запускаем цепочку и выводим ответ
response = chatbot.invoke({"question": "црщ?"})
print(response.content)
