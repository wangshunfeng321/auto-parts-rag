"""
【跨境汽配销售 Hybrid RAG + Agent 云端服务入口 (FastAPI)】
"""

import hashlib
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from pydantic import BaseModel

from agent_engine import run_hybrid_agent
from db_init_and_ingest import EMBED_DIM, embed_texts_mrl, get_settings, init_database_and_ingest

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 容器编排启动时等待 PostgreSQL 就绪，并自动完成建表与增量向量化入库
    last_err = None
    for attempt in range(1, 16):
        try:
            summary = init_database_and_ingest()
            print(f"[启动就绪] PostgreSQL + pgvector 已同步: {summary}")
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            print(f"[等待数据库就绪 {attempt}/15] {exc}")
            time.sleep(2)
    if last_err is not None:
        print(f"[警告] 启动初始化未完全成功，请检查数据库或 API Key 配置: {last_err}")
    yield


app = FastAPI(title="Auto Parts Sales Hybrid RAG Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


class NewKnowledgeRequest(BaseModel):
    title: str
    content: str


@app.get("/")
def index_page():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status():
    cfg = get_settings()
    active_llm = (
        "deepseek-chat"
        if (cfg["DEEPSEEK_API_KEY"] and not cfg["DEEPSEEK_API_KEY"].startswith("sk-粘贴"))
        else ("gemini-2.5-flash" if cfg["GEMINI_API_KEY"] else "未配置")
    )
    with psycopg.connect(cfg["DATABASE_URL"], row_factory=dict_row) as conn:
        total_chunks = conn.execute("SELECT COUNT(*) AS cnt FROM knowledge_chunks;").fetchone()["cnt"]
        parts = conn.execute(
            """
            SELECT sku, category, part_name_cn, oe_number, vehicle_brand, vehicle_model,
                   year_from, year_to, stock_qty, moq,
                   price_10_usd::float AS price_10_usd,
                   price_100_usd::float AS price_100_usd,
                   price_500_usd::float AS price_500_usd
            FROM parts_catalog ORDER BY sku;
            """
        ).fetchall()

    return {
        "ok": True,
        "vector_dim": EMBED_DIM,
        "index_type": "pgvector HNSW (vector_cosine_ops)",
        "total_chunks": total_chunks,
        "total_parts": len(parts),
        "parts": parts,
        "active_llm": active_llm,
    }


@app.post("/api/chat")
async def api_chat(body: ChatRequest):
    msg = body.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="请输入客户咨询内容")
    try:
        return await run_hybrid_agent(msg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/knowledge")
def api_add_knowledge(body: NewKnowledgeRequest):
    title = body.title.strip()
    content = body.content.strip()
    if len(title) < 2 or len(content) < 10:
        raise HTTPException(status_code=400, detail="标题至少 2 个字，正文至少 10 个字")

    cfg = get_settings()
    full_card = f"【来源：在线新增知识 | 章节：{title}】\n{content}"
    chash = hashlib.sha256(full_card.encode("utf-8")).hexdigest()

    vec = embed_texts_mrl(
        [full_card],
        api_key=cfg["GEMINI_API_KEY"],
        task_type="RETRIEVAL_DOCUMENT",
        proxy_url=cfg["HTTPS_PROXY"],
    )[0]

    with psycopg.connect(cfg["DATABASE_URL"], autocommit=True, row_factory=dict_row) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_chunks (source, title, content, content_hash, embedding)
            VALUES (%s, %s, %s, %s, %s::vector)
            ON CONFLICT (content_hash) DO NOTHING;
            """,
            ("在线新增知识", title, full_card, chash, json.dumps(vec)),
        )
        total = conn.execute("SELECT COUNT(*) AS cnt FROM knowledge_chunks;").fetchone()["cnt"]

    return {"ok": True, "total_chunks": total}
