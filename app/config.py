"""集中式配置：全部参数都从环境变量（.env）读取，方便切换模型供应商与部署环境。

设计要点：
- LLM 与 Embedding 都走「OpenAI 兼容」协议，因此可以无缝切换
  OpenAI / DeepSeek / 通义千问(DashScope 兼容模式) / 智谱 / 本地 Ollama 等。
- Embedding 支持两种来源：api（云端）或 local（本地 sentence-transformers，如 BGE）。
"""
import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # python-dotenv 未安装时也能运行（直接读系统环境变量）
    pass


def _get(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


@dataclass
class Settings:
    # ---------- 对话大模型（OpenAI 兼容）----------
    llm_base_url: str = field(default_factory=lambda: _get("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    llm_api_key: str = field(default_factory=lambda: _get("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _get("LLM_MODEL", "deepseek-chat"))

    # ---------- 向量化 Embedding ----------
    # embedding_provider: "api"（云端，OpenAI 兼容）或 "local"（本地模型）
    embedding_provider: str = field(default_factory=lambda: _get("EMBEDDING_PROVIDER", "api"))
    embedding_base_url: str = field(default_factory=lambda: _get("EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    embedding_api_key: str = field(default_factory=lambda: _get("EMBEDDING_API_KEY", ""))
    embedding_model: str = field(default_factory=lambda: _get("EMBEDDING_MODEL", "text-embedding-v2"))
    local_embedding_model: str = field(default_factory=lambda: _get("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"))

    # ---------- 向量库 (ChromaDB) ----------
    chroma_dir: str = field(default_factory=lambda: _get("CHROMA_DIR", "./.chroma"))
    collection_name: str = field(default_factory=lambda: _get("COLLECTION_NAME", "knowledge_base"))

    # ---------- 文档切分与检索 ----------
    chunk_size: int = field(default_factory=lambda: int(_get("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(default_factory=lambda: int(_get("CHUNK_OVERLAP", "80")))
    top_k: int = field(default_factory=lambda: int(_get("TOP_K", "4")))

    # ---------- 重排序（Rerank）----------
    # rerank_provider: "none"（关闭）/ "api"（云端，Cohere 兼容）/ "local"（本地 Cross-Encoder）
    rerank_provider: str = field(default_factory=lambda: _get("RERANK_PROVIDER", "none"))
    rerank_api_key: str = field(default_factory=lambda: _get("RERANK_API_KEY", ""))
    rerank_api_url: str = field(default_factory=lambda: _get("RERANK_API_URL", "https://api.cohere.com/v1/rerank"))
    rerank_api_model: str = field(default_factory=lambda: _get("RERANK_API_MODEL", "rerank-multilingual-v3.0"))
    local_rerank_model: str = field(default_factory=lambda: _get("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-base"))
    # 粗排多召回 rerank_top_k，精排后取 rerank_top_n 送给 LLM
    rerank_top_k: int = field(default_factory=lambda: int(_get("RERANK_TOP_K", "12")))
    rerank_top_n: int = field(default_factory=lambda: int(_get("RERANK_TOP_N", "3")))

    # ---------- 数据与服务 ----------
    docs_dir: str = field(default_factory=lambda: _get("DOCS_DIR", "./data/docs"))
    max_agent_iters: int = field(default_factory=lambda: int(_get("MAX_AGENT_ITERS", "5")))
    request_timeout: int = field(default_factory=lambda: int(_get("REQUEST_TIMEOUT", "60")))


settings = Settings()
