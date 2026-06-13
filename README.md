# 企业知识库智能助手 · RAG + Agent

一个可对接任意文档的**知识库问答系统**。核心特点是把检索增强（RAG）封装成 **Agent 的一个工具**：大模型通过 function-calling **自主决定**何时检索知识库、何时调用计算器等工具，再带**引用来源**作答。

> 技术栈：Python · FastAPI · OpenAI 兼容大模型（DeepSeek / 通义 / OpenAI / 本地 Ollama）· ChromaDB 向量库 · 原生 function-calling Agent · Docker

---


普通 RAG 是「固定流程」：每次都先检索再回答。本项目用 **Agent + 工具调用** 的现代范式：模型像人一样**先判断**——闲聊就直接答，问到事实就去检索，要算数就调计算器，并且能**多步组合**（先检索价格 → 再用计算器算总价）。这更贴近真实生产中的 LLM 应用形态。

---

## 架构

```
                    ┌─────────────────────────────────────────────┐
   用户提问  ──────► │                FastAPI (main.py)             │
                    │   /api/chat (Agent)   /api/rag (流式RAG)      │
                    └───────────────┬─────────────────────────────┘
                                    │
                          ┌─────────▼──────────┐
                          │   Agent 主循环      │  ← 原生 function-calling
                          │   (agent.py)        │     多步工具调用 + 轨迹收集
                          └───┬───────────┬─────┘
                   tool_call  │           │  最终答案
              ┌───────────────▼──┐   ┌────▼─────────────┐
              │  工具 (tools.py)  │   │  大模型 (llm.py)  │
              │ ├ 知识库检索 ◄────┼───┤  OpenAI 兼容接口  │
              │ ├ 计算器          │   └──────────────────┘
              │ └ 日期时间         │
              └────────┬──────────┘
                       │ search_knowledge_base
            ┌──────────▼───────────┐      ┌──────────────────┐
            │   RAG 检索 (rag.py)   │◄─────┤ Embedding         │
            │   query → 向量 → 召回 │      │ (embeddings.py)   │
            └──────────┬───────────┘      └──────────────────┘
                       │
            ┌──────────▼───────────┐      离线索引：
            │ 向量库 ChromaDB       │◄──── ingest.py（文档→切分→向量→入库）
            │ (vectorstore.py)      │
            └───────────────────────┘
```

## 工作流程

**离线（建索引）**：`ingest.py` 读取 `data/docs` 下的文档 → 按「段落优先 + 字符窗口（带 overlap）」切分 → 调用 Embedding 向量化 → 写入 ChromaDB。

**在线（问答，Agent 模式）**：
1. 用户问题 + 系统提示 + 工具列表 一起发给大模型；
2. 模型若返回 `tool_calls`，则执行对应工具（如 `search_knowledge_base` 做向量检索），把结果作为 `tool` 消息回填；
3. 循环第 1–2 步（可多步），直到模型给出最终答案；
4. 返回 **答案 + 来源 + 工具调用轨迹**，前端可视化展示。

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置模型

```bash
cp .env.example .env
# 编辑 .env，至少填写 LLM_API_KEY 与 EMBEDDING_API_KEY（见文件内多种供应商示例）
```

> 提示：DeepSeek 不提供 embedding，可用通义 / OpenAI / 智谱 的 embedding，或设 `EMBEDDING_PROVIDER=local` 用本地 BGE 模型（需额外 `pip install sentence-transformers`）。

### 3. 建立知识库索引

```bash
python -m scripts.ingest_docs --reset
# 把你自己的 .md / .txt / .pdf 放进 data/docs 后重新执行即可
```

### 4. 启动服务

```bash
uvicorn app.main:app --reload
# 浏览器打开 http://localhost:8000
```

### 用 Docker 一键启动

```bash
docker compose up --build
# 首次启动后进容器建索引： docker compose exec app python -m scripts.ingest_docs --reset
```

---

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | Agent 模式问答，返回 `{answer, sources, steps}` |
| POST | `/api/rag` | 经典 RAG，SSE 流式返回答案 token + 来源 |
| POST | `/api/ingest` | 触发文档索引 `{path?, reset?}` |
| GET | `/api/health` | 健康检查 + 向量库规模 |

示例：

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"买5个专业版席位用一年一共多少钱？"}'
```

模型会先 `search_knowledge_base` 查到「专业版 299 元/席/月、年付 9 折」，再调 `calculator` 计算 `299*5*12*0.9`，最后给出带来源的答案。

---

## 项目结构

```
rag-agent-assistant/
├── app/
│   ├── main.py          FastAPI 入口与路由（含 SSE 流式）
│   ├── agent.py         Agent 主循环（原生 function-calling）
│   ├── tools.py         工具定义与实现（知识库检索/计算器/时间）
│   ├── rag.py           RAG 检索、上下文拼装、经典 RAG 管线
│   ├── ingest.py        文档加载、切分、索引
│   ├── vectorstore.py   ChromaDB 封装
│   ├── embeddings.py    Embedding（云端 API / 本地模型）
│   ├── llm.py           大模型客户端（OpenAI 兼容）
│   ├── prompts.py       系统提示词与模板
│   ├── schemas.py       Pydantic 数据模型
│   └── config.py        环境变量配置
├── web/index.html       极简聊天前端（可视化工具调用轨迹）
├── data/docs/           示例知识库文档（可替换为你自己的）
├── scripts/ingest_docs.py
├── tests/test_smoke.py  无需联网的单测（切分/工具）
├── requirements.txt  .env.example  Dockerfile  docker-compose.yml
```

---

## 两阶段检索：Rerank 重排序

### 为什么要两阶段？

| | 粗排（向量检索）| 精排（Rerank Cross-Encoder）|
|---|---|---|
| 编码方式 | Query 与 Doc 分别编码 → 余弦距离 | (Query, Doc) 联合编码 → 精准相关性分 |
| 速度 | O(log n)，毫秒级 | O(candidates)，几百毫秒 |
| 准确率 | 较高，但语义模糊时会误召回 | 更高，字面与语义双重校验 |
| 用法 | 全库扫描，召回 Top-K（如 12）候选 | 只对候选打分，取 Top-N（如 3）送 LLM |

本项目的检索管线：
```
用户 query → 向量化 → ChromaDB 粗排 Top-12 → Reranker 精排 → Top-3 → LLM
```

### 开启 Rerank

在 `.env` 中设置（三选一）：

```ini
# 方案 A：本地 Cross-Encoder（推荐先试，离线免费）
RERANK_PROVIDER=local
LOCAL_RERANK_MODEL=BAAI/bge-reranker-base   # 中文友好

# 方案 B：Cohere API（多语言，效果好）
RERANK_PROVIDER=api
RERANK_API_KEY=your-cohere-key

# 方案 C：关闭（默认），退化为单阶段向量检索
RERANK_PROVIDER=none
```

---

## 检索效果评估（Hit@K / MRR）

### 运行评估

```bash
# 仅评估纯向量检索
python -m eval.evaluator

# 仅评估向量 + Rerank（需先配置 RERANK_PROVIDER）
python -m eval.evaluator --rerank

# 并排对比（推荐，可直接截图放 README）
python -m eval.evaluator --compare
```

输出示例（加了 rerank 后的典型提升）：

```
════════════════════════════════════════════════════
  检索效果对照：纯向量  vs  向量 + Rerank
════════════════════════════════════════════════════
  指标          纯向量      + Rerank        提升
  ────────────────────────────────────────────
  Hit@1        75.00%       91.67%      +16.67%
  Hit@3        91.67%      100.00%       +8.33%
  Hit@5       100.00%      100.00%       +0.00%
  MRR          0.8333       0.9306      +0.0972
  耗时(ms)       12.3         89.7
════════════════════════════════════════════════════
```

### 指标说明

- **Hit@K**：K 个结果里只要有一个命中目标来源，就算成功。衡量「能不能找到」。
- **MRR**：Mean Reciprocal Rank，目标来源第一次出现位置的倒数均值。MRR=1.0 = 每次都排第一；MRR=0.5 = 平均排第二。衡量「找到了排多靠前」。

### 自定义测试集

编辑 `eval/test_set.json`，格式：
```json
[
  {
    "question": "你的问题",
    "relevant_sources": ["对应文档文件名.md"]
  }
]
```
