FROM python:3.11-slim

WORKDIR /app

# 先装依赖，利用层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝项目
COPY . .

EXPOSE 8000

# 启动前可在容器内执行：python -m scripts.ingest_docs
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
