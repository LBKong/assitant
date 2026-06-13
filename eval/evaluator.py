"""检索效果评估引擎。

指标说明（面试常被问）：
  Hit@K  ：在 K 个检索结果里，只要有一个命中目标来源，就算成功。
           衡量「能不能找到」。
  MRR    ：Mean Reciprocal Rank，目标来源第一次出现位置的倒数均值。
           衡量「找到了排多靠前」。MRR=1.0 代表每次都排第一，MRR=0.5 代表平均排第二。

用法（两种方式均可）：
  # 方式1：命令行
  python -m eval.evaluator                      # 仅评估向量检索
  python -m eval.evaluator --rerank             # 仅评估向量+rerank
  python -m eval.evaluator --compare            # 并排对比两者（推荐放 README）
  python -m eval.evaluator --compare --k 3 5   # 自定义 K 值

  # 方式2：作为模块调用
  from eval.evaluator import run_eval
  report = run_eval(use_rerank=True, k_list=[1,3,5])
"""
import json
import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# Allow running as `python -m eval.evaluator` from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


@dataclass
class EvalResult:
    use_rerank: bool
    k_list: List[int]
    hit_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    avg_latency_ms: float = 0.0
    n_queries: int = 0
    failed: int = 0

    def label(self) -> str:
        return "向量检索 + Rerank" if self.use_rerank else "纯向量检索"


def _first_hit_rank(retrieved_sources: List[str], relevant: List[str]) -> Optional[int]:
    """返回第一个命中的 1-based rank，未命中返回 None。"""
    for rank, src in enumerate(retrieved_sources, 1):
        # 文件名模糊匹配（允许带路径前缀）
        for rel in relevant:
            if rel in src or src in rel:
                return rank
    return None


def run_eval(
    test_set_path: str = "eval/test_set.json",
    use_rerank: bool = False,
    k_list: Optional[List[int]] = None,
    fetch_k: Optional[int] = None,
) -> EvalResult:
    """对 test_set 中的每条问题跑检索，计算 Hit@K 和 MRR。"""
    k_list = k_list or [1, 3, 5]
    max_k = max(k_list)

    # 懒加载，避免在 import 时就触发向量库初始化
    from app.rag import retrieve
    from app.config import settings

    with open(test_set_path, encoding="utf-8") as f:
        test_set = json.load(f)

    hit_counts = {k: 0 for k in k_list}
    rr_sum = 0.0
    total_ms = 0.0
    failed = 0

    for item in test_set:
        question = item["question"]
        relevant = item["relevant_sources"]
        try:
            t0 = time.perf_counter()
            chunks = retrieve(
                question,
                k=max(max_k, fetch_k or settings.rerank_top_k),
                rerank=use_rerank,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            total_ms += elapsed_ms

            sources = [c["metadata"].get("source", "") for c in chunks]
            rank = _first_hit_rank(sources, relevant)

            for k in k_list:
                if rank is not None and rank <= k:
                    hit_counts[k] += 1
            rr_sum += (1.0 / rank) if rank is not None else 0.0

        except Exception as e:
            print(f"  [warn] 评估跳过：{question[:30]}… → {e}")
            failed += 1

    n = len(test_set)
    n_ok = n - failed
    result = EvalResult(use_rerank=use_rerank, k_list=k_list, n_queries=n, failed=failed)
    if n_ok > 0:
        result.hit_at_k = {k: round(hit_counts[k] / n_ok, 4) for k in k_list}
        result.mrr = round(rr_sum / n_ok, 4)
        result.avg_latency_ms = round(total_ms / n_ok, 1)
    return result


def _print_result(r: EvalResult) -> None:
    print(f"\n{'─'*44}")
    print(f"  {r.label()}")
    print(f"{'─'*44}")
    for k in r.k_list:
        bar = "█" * int(r.hit_at_k.get(k, 0) * 20)
        print(f"  Hit@{k:<2}  {r.hit_at_k.get(k, 0):.2%}  {bar}")
    print(f"  MRR     {r.mrr:.4f}")
    print(f"  平均耗时 {r.avg_latency_ms} ms / 条")
    print(f"  样本数   {r.n_queries - r.failed} 条（跳过 {r.failed} 条）")


def _print_compare(base: EvalResult, rerank: EvalResult) -> None:
    print("\n" + "═" * 52)
    print("  检索效果对照：纯向量  vs  向量 + Rerank")
    print("═" * 52)
    print(f"  {'指标':<10}{'纯向量':>12}{'+ Rerank':>12}{'提升':>10}")
    print(f"  {'─'*44}")
    for k in base.k_list:
        b = base.hit_at_k.get(k, 0)
        r = rerank.hit_at_k.get(k, 0)
        delta = r - b
        sign = "+" if delta >= 0 else ""
        print(f"  Hit@{k:<6}{b:>11.2%}{r:>12.2%}{sign+f'{delta:.2%}':>10}")
    b, r = base.mrr, rerank.mrr
    delta = r - b
    sign = "+" if delta >= 0 else ""
    print(f"  {'MRR':<10}{b:>11.4f}{r:>12.4f}{sign+f'{delta:.4f}':>10}")
    print(f"  {'耗时(ms)':<10}{base.avg_latency_ms:>11.1f}{rerank.avg_latency_ms:>12.1f}")
    print("═" * 52)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 RAG 检索效果（Hit@K / MRR）")
    parser.add_argument("--rerank", action="store_true", help="启用 Rerank（需在 .env 中配置 RERANK_PROVIDER）")
    parser.add_argument("--compare", action="store_true", help="并排对比：纯向量 vs 向量+Rerank")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5], help="Hit@K 的 K 值，默认 1 3 5")
    parser.add_argument("--test-set", default="eval/test_set.json", help="测试集路径")
    args = parser.parse_args()

    if args.compare:
        print("正在评估【纯向量检索】…")
        base = run_eval(args.test_set, use_rerank=False, k_list=args.k)
        print("正在评估【向量 + Rerank】…（若 RERANK_PROVIDER=none 则与上方相同）")
        reranked = run_eval(args.test_set, use_rerank=True, k_list=args.k)
        _print_result(base)
        _print_result(reranked)
        _print_compare(base, reranked)
    else:
        print(f"正在评估【{'向量 + Rerank' if args.rerank else '纯向量检索'}】…")
        r = run_eval(args.test_set, use_rerank=args.rerank, k_list=args.k)
        _print_result(r)


if __name__ == "__main__":
    main()
