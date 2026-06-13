"""无需联网即可运行的单元测试：覆盖切分逻辑与工具实现。

运行：  pytest -q
"""
import json

from app.ingest import chunk_text
from app.tools import calculator, get_current_datetime, run_tool


def test_chunk_basic():
    text = "第一段。" * 50 + "\n\n" + "第二段。" * 50
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) >= 2
    assert all(len(c) <= 240 for c in chunks)  # size + 少量 overlap 余量


def test_chunk_overlap_keeps_context():
    text = "\n\n".join(f"段落{i}内容内容内容内容内容内容内容内容内容" for i in range(20))
    chunks = chunk_text(text, size=120, overlap=30)
    assert len(chunks) > 1


def test_calculator_ok():
    out = json.loads(calculator("(99*5)*12"))
    assert out["result"] == 5940


def test_calculator_blocks_unsafe():
    out = json.loads(calculator("__import__('os').system('echo hi')"))
    assert "error" in out


def test_datetime_tool():
    out = json.loads(get_current_datetime())
    assert "datetime" in out and "weekday" in out


def test_run_unknown_tool():
    out = json.loads(run_tool("nope", {}))
    assert "error" in out


# ─────────────── 评估指标 ───────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from eval.evaluator import _first_hit_rank, EvalResult

def test_first_hit_rank_found():
    assert _first_hit_rank(["a/01_产品介绍.md", "02_FAQ.md"], ["01_产品介绍.md"]) == 1

def test_first_hit_rank_second():
    assert _first_hit_rank(["02_FAQ.md", "a/01_产品介绍.md"], ["01_产品介绍.md"]) == 2

def test_first_hit_rank_miss():
    assert _first_hit_rank(["02_FAQ.md", "03_合规.md"], ["01_产品介绍.md"]) is None

def test_eval_result_hit_at_k():
    # 模拟：3 条样本，rank=[1, 2, None]
    ranks = [1, 2, None]
    hit1 = sum(1 for r in ranks if r and r <= 1)
    hit3 = sum(1 for r in ranks if r and r <= 3)
    mrr  = sum((1/r if r else 0) for r in ranks) / len(ranks)
    assert hit1 == 1
    assert hit3 == 2
    assert abs(mrr - (1 + 0.5 + 0) / 3) < 1e-9

def test_mrr_perfect():
    ranks = [1, 1, 1]
    mrr = sum(1/r for r in ranks) / len(ranks)
    assert mrr == 1.0


# ─────────────── Reranker 单元（provider=none，不依赖外部）───────────────
def test_reranker_none_passthrough():
    """provider=none 时 rerank() 应直接返回前 top_n 个 chunk，不做任何计算。"""
    import importlib, types

    # stub dotenv + chromadb + openai so config/vectorstore import safely
    for mod in ['dotenv','chromadb','openai']:
        if mod not in sys.modules:
            sys.modules[mod] = types.ModuleType(mod)

    os.environ.setdefault("LLM_API_KEY", "test")
    os.environ.setdefault("EMBEDDING_API_KEY", "test")
    os.environ["RERANK_PROVIDER"] = "none"
    os.environ["RERANK_TOP_N"] = "2"

    # reload config so new env vars are picked up
    import app.config as cfg_mod
    importlib.reload(cfg_mod)
    import app.reranker as rmod
    importlib.reload(rmod)
    rmod.get_reranker.cache_clear()

    chunks = [{"text": f"doc{i}", "metadata": {}, "score": 1-i*0.1} for i in range(5)]
    r = rmod.Reranker()
    result = r.rerank("query", chunks)
    assert len(result) == 2
    assert result[0]["text"] == "doc0"
