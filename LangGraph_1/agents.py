"""Специалисты ансамбля: математик и поиск в интернете.

Математик считает безопасным AST-выражением. Поиск берёт сниппеты
из lite-выдачи DuckDuckGo, а локальная qwen2.5:7b через Ollama
формулирует запрос и отвечает по найденному.
"""

from __future__ import annotations

import ast
import html
import json
import operator
import re
import urllib.parse
import urllib.request
from typing import Any

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SEARCH_MODEL = "qwen2.5:7b"


_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_WORD_TO_NUMBER = {
    "ноль": "0",
    "один": "1",
    "одну": "1",
    "два": "2",
    "две": "2",
    "три": "3",
    "четыре": "4",
    "пять": "5",
    "шесть": "6",
    "семь": "7",
    "восемь": "8",
    "девять": "9",
    "десять": "10",
}


def _eval_node(node: ast.AST) -> float:
    """Считает только числа и арифметику. Имена, вызовы и атрибуты запрещены."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("слишком большая степень")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("разрешены только числа и + - * / // % **")


def _extract_expression(query: str) -> str:
    text = query.lower().replace(",", ".")
    text = text.replace("×", "*").replace("∙", "*").replace("·", "*").replace(":", "/")
    text = text.replace("^", "**")
    text = text.replace("(", " ( ").replace(")", " ) ")
    for word, digit in _WORD_TO_NUMBER.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    replacements = (
        (r"\b(плюс|прибавить|сложить)\b", " + "),
        (r"\b(минус|вычесть|отнять)\b", " - "),
        (r"\b(умножить на|умножить|помножить на|помножить)\b", " * "),
        (r"\b(разделить на|разделить|поделить на|поделить)\b", " / "),
        (r"\b(в степени|степень)\b", " ** "),
    )
    for pattern, symbol in replacements:
        text = re.sub(pattern, symbol, text)

    token = r"\d+(?:\.\d+)?|\*\*|//|[+\-*/%()]"
    tokens = re.findall(token, text)
    runs: list[list[str]] = []
    current: list[str] = []
    for item in tokens:
        if current and re.fullmatch(r"\d+(?:\.\d+)?", current[-1]) and re.fullmatch(r"\d+(?:\.\d+)?", item):
            runs.append(current)
            current = [item]
        else:
            current.append(item)
    if current:
        runs.append(current)

    def readable(run: list[str]) -> str:
        parts: list[str] = []
        for item in run:
            if parts and parts[-1] not in "(" and item not in ")+-":
                if not (parts[-1] in "+-" and item[:1].isdigit()):
                    parts.append(" ")
            parts.append(item)
        return "".join(parts).strip()

    candidates = []
    for run in runs:
        expression = readable(run)
        if not re.search(r"\d", expression) or not re.search(r"[+\-*/%]", expression):
            continue
        try:
            ast.parse(expression, mode="eval")
        except SyntaxError:
            continue
        candidates.append(expression)
    if not candidates:
        raise ValueError("в запросе не нашлось арифметического выражения")
    return max(candidates, key=len)


def solve_math(query: str) -> str:
    expression = _extract_expression(query)
    value = _eval_node(ast.parse(expression, mode="eval"))
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _search_query(query: str) -> str:
    """Убирает из смешанного запроса арифметику и слова-команды."""
    text = re.sub(
        r"\d+(?:[.,]\d+)?\s*[-+*/%]+\s*\([^()]*\d[^()]*\)"
        r"|\([^()]*\d[^()]*\)\s*[-+*/%]+\s*\d+(?:[.,]\d+)?"
        r"|\([^()]*\d[^()]*\)"
        r"|\d+(?:[.,]\d+)?(?:\s*[-+*/%]+\s*\d+(?:[.,]\d+)?)+"
        r"|[-+*/%]+",
        " ",
        query,
    )
    text = re.sub(
        r"\b(посчитай|вычисли|сколько будет|арифметик\w*|уравнен\w*|процент\w*|"
        r"плюс|минус|умножить|разделить|степень|найди|поищи|поиск|в интернете|"
        r"интернет|ссылк\w*|и)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text).strip(" .,;:?")
    return text or query


def search_web(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Возвращает заголовки, ссылки и короткие сниппеты из lite-выдачи DuckDuckGo."""
    url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": _search_query(query)})
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        page = response.read().decode("utf-8", errors="replace")

    blocks = re.findall(
        r"class='result-link'>(.*?)</a>.*?class='result-snippet'>(.*?)</td>",
        page,
        flags=re.DOTALL,
    )
    links = re.findall(r"href=\"([^\"]+)\" class='result-link'", page)

    results: list[dict[str, str]] = []
    for href, (title_html, snippet_html) in zip(links, blocks):
        link = html.unescape(href)
        parsed = urllib.parse.urlparse(link)
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [link])[0]
        title = _strip_tags(title_html)
        if not title:
            continue
        results.append(
            {"title": title, "url": target, "snippet": _strip_tags(snippet_html)}
        )
        if len(results) >= limit:
            break
    if not results:
        raise RuntimeError("поиск не вернул результатов")
    return results


_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Ищет в интернете и возвращает заголовки, ссылки и сниппеты.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Короткий поисковый запрос без лишних слов.",
                }
            },
            "required": ["query"],
        },
    },
}


def ask_ollama(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Один ход локальной модели. Возвращает message из ответа Ollama."""
    payload: dict[str, Any] = {
        "model": SEARCH_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},
    }
    if tools:
        payload["tools"] = tools
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode())
    return body["message"]
