"""文本向量化（Embedding）。

支持两种来源（由 EMBEDDING_PROVIDER 控制）：
- "api"  ：云端 OpenAI 兼容 Embedding 接口（如通义 text-embedding-v2、OpenAI text-embedding-3-small）。
- "local"：本地 sentence-transformers 模型（如 BAAI/bge-small-zh-v1.5），离线可用、零调用成本。

把 Embedding 与对话模型解耦，是 RAG 系统里很常见也很重要的设计：
二者可以来自不同供应商，按成本/效果/合规独立选型。
"""
from typing import List
from functools import lru_cache

from .config import settings

# 批量调用云端接口时的分批大小，避免单次请求过大
_API_BATCH = 64


class Embedder:
    def __init__(self) -> None:
        self.provider = settings.embedding_provider.lower()
        if self.provider == "api":
            from openai import OpenAI

            if not settings.embedding_api_key:
                raise RuntimeError(
                    "EMBEDDING_PROVIDER=api 但未配置 EMBEDDING_API_KEY。"
                )
            self._client = OpenAI(
                api_key=settings.embedding_api_key,
                base_url=settings.embedding_base_url,
                timeout=settings.request_timeout,
            )
            self._model = settings.embedding_model
        elif self.provider == "local":
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(settings.local_embedding_model)
        else:
            raise ValueError(f"未知的 EMBEDDING_PROVIDER: {self.provider}")

    def embed(self, texts) -> List[List[float]]:
        """把字符串或字符串列表转成向量列表。"""
        if isinstance(texts, str):
            texts = [texts]

        if self.provider == "api":
            vectors: List[List[float]] = []
            for i in range(0, len(texts), _API_BATCH):
                batch = texts[i : i + _API_BATCH]
                resp = self._client.embeddings.create(model=self._model, input=batch)
                vectors.extend([d.embedding for d in resp.data])
            return vectors

        # local
        return self._st.encode(texts, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """进程内单例，避免重复加载本地模型 / 重复建连。"""
    return Embedder()
