"""API 的请求/响应数据模型（Pydantic）。"""
from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="user / assistant")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    history: Optional[List[ChatMessage]] = Field(default=None, description="多轮对话历史（可选）")
    top_k: Optional[int] = Field(default=None, description="检索召回数量（可选，覆盖默认值）")


class Source(BaseModel):
    source: str
    score: float
    snippet: str


class AgentStep(BaseModel):
    tool: str
    arguments: Dict[str, Any]
    result_preview: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    steps: List[AgentStep] = []


class IngestRequest(BaseModel):
    path: Optional[str] = Field(default=None, description="文档目录，默认 ./data/docs")
    reset: bool = Field(default=False, description="是否先清空已有索引")


class IngestResponse(BaseModel):
    indexed_chunks: int
    total_chunks_in_store: int
