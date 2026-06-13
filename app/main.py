"""FastAPI 入口。

提供四类接口：
- POST /api/chat   ：Agent 模式问答（自主工具调用），返回答案 + 来源 + 工具轨迹。
- POST /api/rag    ：经典 RAG 问答，支持流式（SSE）输出，用于与 Agent 模式对照。
- POST /api/ingest ：触发文档索引（也可用 scripts/ingest_docs.py 在命令行做）。
- GET  /api/health ：健康检查 + 向量库规模。
另外 GET / 返回内置的极简聊天前端。
"""
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .schemas import (
    ChatRequest, ChatResponse, IngestRequest, IngestResponse,
)
from . import ingest as ingest_mod
from .agent import run_agent
from .rag import answer_with_rag
from .vectorstore import get_store

app = FastAPI(title="企业知识库智能助手 (RAG + Agent)", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")


@app.get("/")
def index():
    page = os.path.join(_WEB_DIR, "index.html")
    if os.path.exists(page):
        return FileResponse(page)
    return JSONResponse({"message": "前端页面缺失，请直接调用 /api/chat。"})


@app.get("/api/health")
def health():
    try:
        n = get_store().count()
    except Exception as e:
        return {"status": "degraded", "error": str(e)}
    return {"status": "ok", "model": settings.llm_model, "chunks_in_store": n}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Agent 模式：模型自主决定调用知识库检索 / 计算器等工具。"""
    history = [m.model_dump() for m in req.history] if req.history else None
    try:
        result = run_agent(req.question, history=history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/api/rag")
def rag_endpoint(req: ChatRequest):
    """经典 RAG（检索→生成），以 SSE 流式返回答案 token，结束时附带来源。"""
    try:
        out = answer_with_rag(req.question, k=req.top_k, stream=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    def event_stream():
        for token in out["stream"]:
            yield f"data: {json.dumps({'delta': token}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'sources': out['sources'], 'done': True}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest):
    try:
        n = ingest_mod.ingest(path=req.path, reset=req.reset)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"indexed_chunks": n, "total_chunks_in_store": get_store().count()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
