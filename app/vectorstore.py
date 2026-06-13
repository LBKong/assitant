"""向量库封装（ChromaDB）。

选用 ChromaDB 的原因：本地持久化、零外部依赖、API 简洁，非常适合中小规模知识库与演示；
后续若要上规模，可平滑替换为 Milvus / pgvector / Qdrant 等（只需替换本文件）。

相似度用 cosine；query 返回的 distance 越小越相似，这里换算成 score = 1 - distance 便于阅读。
"""
from typing import List, Dict, Any
from functools import lru_cache

import chromadb

from .config import settings


class VectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        ids: List[str],
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        # upsert：重复 id 覆盖，重复 ingest 不会产生脏数据
        self.collection.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def query(self, embedding: List[float], k: int = 4) -> List[Dict[str, Any]]:
        res = self.collection.query(query_embeddings=[embedding], n_results=k)
        out: List[Dict[str, Any]] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            out.append(
                {"text": doc, "metadata": meta or {}, "score": round(1.0 - float(dist), 4)}
            )
        return out

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        name = self.collection.name
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()
