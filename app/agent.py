"""Agent 主循环：基于大模型原生 function-calling 的多步工具调用。

循环逻辑（ReAct 思想的原生工具调用版本）：
  1. 把「系统提示 + 历史 + 用户问题 + 工具列表」发给模型；
  2. 若模型返回 tool_calls，则逐个执行工具，把结果作为 role="tool" 的消息回填；
  3. 重复，直到模型不再请求工具（给出最终答案）或达到最大迭代次数。

同时收集：
  - steps：每一步调用了什么工具、参数、结果摘要（用于前端展示「思考轨迹」）；
  - sources：从知识库检索结果中提取的去重来源（用于答案溯源）。
"""
import json
from typing import List, Dict, Any, Optional

from .llm import LLMClient
from .tools import TOOLS_SCHEMA, run_tool
from .prompts import AGENT_SYSTEM
from .config import settings


def _collect_sources(tool_result: str, sources: List[Dict[str, Any]], seen: set) -> None:
    """从 search_knowledge_base 的返回里提取去重来源。"""
    try:
        data = json.loads(tool_result)
    except Exception:
        return
    for r in data.get("results", []):
        src = r.get("source", "未知来源")
        if src in seen:
            continue
        seen.add(src)
        sources.append(
            {"source": src, "score": r.get("score", 0.0), "snippet": (r.get("text", "")[:160])}
        )


def run_agent(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    max_iters: Optional[int] = None,
) -> Dict[str, Any]:
    max_iters = max_iters or settings.max_agent_iters
    llm = LLMClient()

    messages: List[Dict[str, Any]] = [{"role": "system", "content": AGENT_SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    steps: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    seen_sources: set = set()

    for _ in range(max_iters):
        resp = llm.chat(messages, tools=TOOLS_SCHEMA)
        msg = resp.choices[0].message

        # 模型没有再请求工具 → 这是最终答案
        if not getattr(msg, "tool_calls", None):
            return {"answer": msg.content or "", "steps": steps, "sources": sources}

        # 回填 assistant 的工具调用请求（必须保留，模型才知道上下文）
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # 逐个执行工具，并把结果作为 tool 消息回填
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(name, args)

            steps.append(
                {"tool": name, "arguments": args, "result_preview": result[:300]}
            )
            if name == "search_knowledge_base":
                _collect_sources(result, sources, seen_sources)

            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )

    return {
        "answer": "（已达到最大工具调用步数，请尝试简化问题或拆分提问。）",
        "steps": steps,
        "sources": sources,
    }
