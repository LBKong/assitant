"""RAG 检索与上下文拼装，以及一个「经典 RAG」问答管线。

本文件提供两层能力：
1) retrieve / format_context：被 Agent 的 search_knowledge_base 工具复用；
2) answer_with_rag：固定流程的「检索 → 拼 prompt → 生成」，用于和 Agent 模式对照演示，
   也支持流式输出。

检索管线（两阶段）：
  粗排：向量近似检索，快速召回 Top-rerank_top_k（或 top_k）个候选；
  精排：Reranker 对 (query, passage) 联合打分，取 Top-rerank_top_n 送给 LLM。
  RERANK_PROVIDER=none 时退化为单阶段向量检索，行为与旧版完全兼容。
"""
from typing import List, Dict, Any, Optional, Iterator

from .config import settings
from .embeddings import get_embedder
from .vectorstore import get_store
from .reranker import get_reranker
from .llm import LLMClient
from .prompts import RAG_SYSTEM, build_rag_user_prompt


def retrieve(query: str, k: Optional[int] = None, rerank: Optional[bool] = None) -> List[Dict[str, Any]]:
    """两阶段检索：向量粗排 → Rerank 精排（可按调用方需要单独关闭）。

    Args:
        query:  用户问题或检索词。
        k:      最终返回片段数。启用 rerank 时作为精排 top_n；否则为向量检索 top_k。
        rerank: None = 跟随配置（RERANK_PROVIDER），True/False 可强制开关。
    """
    use_rerank = settings.rerank_provider != "none" if rerank is None else rerank

    if use_rerank:
        # 粗排：多拿一些候选，给精排留足选择空间
        fetch_k = settings.rerank_top_k
        top_n   = k or settings.rerank_top_n
    else:
        fetch_k = k or settings.top_k
        top_n   = fetch_k

    emb = get_embedder().embed(query)[0]
    candidates = get_store().query(emb, k=fetch_k)

    if not use_rerank:
        return candidates[:top_n]

    reranker = get_reranker()
    ranked = reranker.rerank(query, candidates)
    return ranked[:top_n]


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """把召回的片段拼成带「来源编号」的上下文，便于模型引用。"""
    parts = []
    for i, c in enumerate(chunks, 1):
        src = c["metadata"].get("source", "未知来源")
        parts.append(f"[来源{i}] (文件: {src})\n{c['text']}")
    return "\n\n".join(parts) if parts else "（知识库中未检索到相关内容）"


def answer_with_rag(question: str, k: Optional[int] = None, stream: bool = False):
    """经典 RAG：一次检索 + 一次生成。

    stream=False → 返回 {"answer", "sources"}；
    stream=True  → 返回逐 token 的生成器（最后一段以 sources 元信息收尾由上层处理）。
    """
    chunks = retrieve(question, k=k)
    context = format_context(chunks)
    messages = [
        {"role": "system", "content": RAG_SYSTEM},
        {"role": "user", "content": build_rag_user_prompt(question, context)},
    ]
    llm = LLMClient()
    sources = _dedup_sources(chunks)

    if not stream:
        resp = llm.chat(messages, stream=False)
        return {"answer": resp.choices[0].message.content, "sources": sources}

    def _gen() -> Iterator[str]:
        for chunk in llm.chat(messages, stream=True):
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    return {"stream": _gen(), "sources": sources}


def _dedup_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for c in chunks:
        src = c["metadata"].get("source", "未知来源")
        if src in seen:
            continue
        seen.add(src)
        out.append(
            {"source": src, "score": c.get("score", 0.0), "snippet": c["text"][:160]}
        )
    return out
