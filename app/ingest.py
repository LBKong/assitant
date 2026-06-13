"""文档加载、切分与索引。

流程：读取 data/docs 下的 .md/.txt/.pdf → 按「段落优先 + 字符窗口」切分（带 overlap）
→ 批量向量化 → 写入向量库。

切分策略说明（面试常问）：
- 先按空行/换行把文本拆成自然段，尽量保持语义完整；
- 再用滑动窗口把过长段落切成 ~chunk_size 字的块，相邻块保留 chunk_overlap 的重叠，
  避免答案正好被切在两块边界而检索不到。
"""
import os
import glob
import hashlib
from typing import List, Tuple, Optional

from .config import settings
from .embeddings import get_embedder
from .vectorstore import get_store

_SUPPORTED = (".md", ".txt", ".pdf")


def _read_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def load_documents(path: str) -> List[Tuple[str, str]]:
    """返回 [(全文文本, 文件名), ...]。"""
    docs: List[Tuple[str, str]] = []
    for fp in sorted(glob.glob(os.path.join(path, "**", "*"), recursive=True)):
        if os.path.isdir(fp):
            continue
        ext = os.path.splitext(fp)[1].lower()
        if ext not in _SUPPORTED:
            continue
        try:
            if ext == ".pdf":
                text = _read_pdf(fp)
            else:
                with open(fp, encoding="utf-8") as f:
                    text = f.read()
        except Exception as e:  # 单个文件失败不影响整体
            print(f"[ingest] 跳过 {fp}: {e}")
            continue
        if text.strip():
            docs.append((text, os.path.relpath(fp, path)))
    return docs


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """段落优先 + 字符窗口切分。"""
    # 1) 归一化空白，按空行切成段落
    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]

    chunks: List[str] = []
    buf = ""
    for para in paragraphs:
        # 段落本身就超长 → 先把缓冲区落盘，再对长段落做滑窗
        if len(para) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            start = 0
            while start < len(para):
                chunks.append(para[start : start + size])
                start += max(1, size - overlap)
            continue
        # 累积到接近 size 就落盘一个块
        if len(buf) + len(para) + 1 > size:
            if buf:
                chunks.append(buf)
            # 用上一块的尾部作为 overlap 起始，保持上下文连续
            buf = (buf[-overlap:] + "\n" + para) if (overlap and buf) else para
        else:
            buf = (buf + "\n" + para) if buf else para
    if buf:
        chunks.append(buf)
    return [c.strip() for c in chunks if c.strip()]


def ingest(path: Optional[str] = None, reset: bool = False) -> int:
    """把目录下的文档切分、向量化并写入向量库，返回新增 chunk 数。"""
    path = path or settings.docs_dir
    store = get_store()
    if reset:
        store.reset()

    embedder = get_embedder()
    docs = load_documents(path)
    if not docs:
        print(f"[ingest] 在 {path} 未找到可索引文档（支持 {_SUPPORTED}）。")
        return 0

    ids: List[str] = []
    texts: List[str] = []
    metas: List[dict] = []
    for full_text, source in docs:
        chunks = chunk_text(full_text, settings.chunk_size, settings.chunk_overlap)
        for i, chunk in enumerate(chunks):
            cid = hashlib.md5(f"{source}::{i}::{chunk[:48]}".encode("utf-8")).hexdigest()
            ids.append(cid)
            texts.append(chunk)
            metas.append({"source": source, "chunk_index": i})

    print(f"[ingest] {len(docs)} 个文档 → {len(texts)} 个 chunk，开始向量化…")
    embeddings = embedder.embed(texts)
    store.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
    print(f"[ingest] 完成。向量库现有 {store.count()} 个 chunk。")
    return len(texts)
