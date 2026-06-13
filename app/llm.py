"""对话大模型客户端。

封装「OpenAI 兼容」的 Chat Completions 接口，统一支持：
- 普通对话
- function-calling（工具调用）
- 流式输出（stream=True）

因为走的是 OpenAI 兼容协议，只要改 .env 里的 base_url / api_key / model，
即可在 OpenAI、DeepSeek、通义千问、智谱、本地 Ollama 等之间无缝切换。
"""
from typing import List, Dict, Any, Optional

from openai import OpenAI

from .config import settings


class LLMClient:
    def __init__(self) -> None:
        if not settings.llm_api_key:
            raise RuntimeError(
                "未配置 LLM_API_KEY，请在 .env 中填写对话模型的 API Key。"
            )
        self.client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.request_timeout,
        )
        self.model = settings.llm_model

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        stream: bool = False,
    ):
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            stream=stream,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return self.client.chat.completions.create(**kwargs)
