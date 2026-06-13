"""Agent 可调用的工具：定义（JSON Schema）+ 实现。

核心工具是 search_knowledge_base —— 它把 RAG 检索封装成「Agent 的一个工具」，
让大模型自主决定何时检索（而不是固定每次都检索）。这是现代 LLM 应用里
RAG 与 Agent 结合的典型范式。

另外提供 calculator、get_current_datetime 两个工具，用来演示多工具协同与
「不让模型心算」的工程实践。
"""
import json
import ast
import math
import operator
from datetime import datetime
from typing import Dict, Any, List

from . import rag

# ---------------------------------------------------------------------------
# 工具 Schema：遵循 OpenAI function-calling 规范，可直接传给 tools 参数
# ---------------------------------------------------------------------------
TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在企业知识库中检索与问题相关的资料。涉及公司、产品、政策、流程等事实性内容时应调用本工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用于检索的查询语句，应聚焦核心关键词"},
                    "k": {"type": "integer", "description": "召回片段数量，默认 4", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算一个数学表达式并返回结果。需要任何数值计算时使用，不要自行心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 (99*5)*12"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "获取当前的日期与时间。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------
def search_knowledge_base(query: str, k: int = 4) -> str:
    chunks = rag.retrieve(query, k=k)
    results = [
        {
            "source": c["metadata"].get("source", "未知来源"),
            "score": c.get("score", 0.0),
            "text": c["text"],
        }
        for c in chunks
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


# 仅允许的安全运算，杜绝 eval 注入
_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):  # 数字字面量
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("仅支持数值")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = getattr(math, node.func.id, None)
        if fn is None:
            raise ValueError(f"不支持的函数: {node.func.id}")
        return fn(*[_safe_eval(a) for a in node.args])
    raise ValueError("表达式中包含不支持的语法")


def calculator(expression: str) -> str:
    try:
        value = _safe_eval(ast.parse(expression, mode="eval").body)
        return json.dumps({"expression": expression, "result": value}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"expression": expression, "error": str(e)}, ensure_ascii=False)


def get_current_datetime() -> str:
    now = datetime.now()
    return json.dumps(
        {"datetime": now.strftime("%Y-%m-%d %H:%M:%S"), "weekday": now.strftime("%A")},
        ensure_ascii=False,
    )


_IMPL = {
    "search_knowledge_base": search_knowledge_base,
    "calculator": calculator,
    "get_current_datetime": get_current_datetime,
}


def run_tool(name: str, arguments: Dict[str, Any]) -> str:
    """按名字执行工具，统一返回字符串（供模型作为 tool 消息消费）。"""
    fn = _IMPL.get(name)
    if fn is None:
        return json.dumps({"error": f"未知工具: {name}"}, ensure_ascii=False)
    try:
        return fn(**(arguments or {}))
    except TypeError as e:
        return json.dumps({"error": f"参数错误: {e}"}, ensure_ascii=False)
