"""命令行文档索引脚本。

用法：
    python -m scripts.ingest_docs                # 索引 ./data/docs
    python -m scripts.ingest_docs --reset        # 先清空再索引
    python -m scripts.ingest_docs --path ./mydocs

需先在 .env 中配置好 Embedding 相关变量。
"""
import argparse

from app.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="把文档切分、向量化并写入向量库")
    parser.add_argument("--path", default=None, help="文档目录，默认 ./data/docs")
    parser.add_argument("--reset", action="store_true", help="索引前先清空已有集合")
    args = parser.parse_args()

    n = ingest(path=args.path, reset=args.reset)
    print(f"完成：新增/更新 {n} 个 chunk。")


if __name__ == "__main__":
    main()
