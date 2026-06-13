"""重排序（Rerank）模块。

RAG 两阶段检索的第二阶段：
  粗排：向量近似检索，速度快（O(log n)），但只看语义距离，会把字面相似但语义偏离的片段混进来。
  精排：Cross-Encoder 对「(query, passage)」联合编码打分，同时看两侧语义，准确率更高，
        但计算量与候选数线性相关，因此只对粗排 Top-K 跑，而不是全库扫描。

支持两种后端（由 RERANK_PROVIDER 控制）：
  "api"   — Cohere Rerank API（或兼容接口）。国内可用智谱 rerank。
  "local" — 本地 Cross-Encoder（如 BAAI/bge-reranker-base），离线、免费、中文友好。
  "none"  — 关闭重排序，直接返回向量检索结果（默认）。

接口统一：rerank(query, chunks) → 重新排序并截断到 top_n 的 chunks 列表。
"""
from typing import List, Dict, Any
from functools import lru_cache

from .config import settings


class Reranker:
    def __init__(self) -> None:
        self.provider = settings.rerank_provider.lower()
        self.top_n = settings.rerank_top_n

        if self.provider == "api":
            import httpx
            if not settings.rerank_api_key:
                raise RuntimeError("RERANK_PROVIDER=api 但未配置 RERANK_API_KEY。")
            self._http = httpx.Client(timeout=settings.request_timeout)
            self._url = settings.rerank_api_url
            self._model = settings.rerank_api_model
            self._headers = {
                "Authorization": f"Bearer {settings.rerank_api_key}",
                "Content-Type": "application/json",
            }

        elif self.provider == "local":
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(
                settings.local_rerank_model,
                max_length=512,
            )

        elif self.provider != "none":
            raise ValueError(f"未知的 RERANK_PROVIDER: {self.provider}（合法值：none / api / local）")

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """对 chunks 按与 query 的相关性重新排序，返回 Top-N 个（附 rerank_score 字段）。"""
        if not chunks or self.provider == "none":
            return chunks[: self.top_n]

        texts = [c["text"] for c in chunks]

        if self.provider == "api":
            return self._rerank_api(query, texts, chunks)
        return self._rerank_local(query, texts, chunks)

    # ------------------------------------------------------------------ api
    def _rerank_api(self, query: str, texts: List[str], chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        payload = {
            "model": self._model,
            "query": query,
            "documents": texts,
            "top_n": self.top_n,
            "return_documents": False,
        }
        resp = self._http.post(self._url, headers=self._headers, json=payload)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        ranked = []
        for r in results:
            c = dict(chunks[r["index"]])
            c["rerank_score"] = round(float(r.get("relevance_score", 0)), 4)
            ranked.append(c)
        return ranked

    # ---------------------------------------------------------------- local
    def _rerank_local(self, query: str, texts: List[str], chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pairs = [(query, t) for t in texts]
        scores = self._ce.predict(pairs).tolist()
        scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        result = []
        for score, c in scored[: self.top_n]:
            c = dict(c)
            c["rerank_score"] = round(float(score), 4)
            result.append(c)
        return result


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """进程内单例，避免重复加载本地模型。"""
    return Reranker()
