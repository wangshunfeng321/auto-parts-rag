# 1. 选择轻量级官方 Python 3.12 镜像（比完整版体积小 70% 以上）
FROM python:3.12-slim

# 2. 设置容器内部的工作目录
WORKDIR /app

# 3. 让 Python 日志实时输出到 docker compose logs，不产生 .pyc 垃圾文件
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 4. 【核心优化：利用 Docker 分层缓存】
# 先单独拷贝 requirements.txt 并安装依赖；以后只要依赖没变，改代码重新 build 只需 1~2 秒！
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. 拷贝项目源码与 knowledge/ 汽配知识库文档（.env 已被 .dockerignore 安全排除）
COPY . .

# 6. 声明容器内部监听 8000 端口，并用 uvicorn 启动 FastAPI 服务
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
