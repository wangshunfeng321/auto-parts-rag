"""
【跨境汽配销售 Hybrid RAG + Agent 云端服务入口 (v2.0 高阶版)】
支持：
1. 多轮对话上下文记忆 (/api/chat 接收 history)
2. 词干分词检索 + 两阶段 Hybrid Rerank 白盒追踪
3. PDF / Markdown 产品手册在线上传、按页切块、SHA-256 去重与 768 维永久入库 (/api/upload-doc)
"""

import hashlib
import io
import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from pydantic import BaseModel
from pypdf import PdfReader

from agent_engine import run_hybrid_agent
from db_init_and_ingest import EMBED_DIM, embed_texts_mrl, get_settings, init_database_and_ingest

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def split_text_paragraphs(text: str, max_chars: int = 550, overlap: int = 70) -> list[str]:
    """按自然段落与句号做语义友好切块，带滑动重叠窗口防止跨段截断"""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) + 2 <= max_chars:
            buf = f"{buf}\n{para}".strip() if buf else para
        else:
            if buf:
                chunks.append(buf)
            if len(para) <= max_chars:
                tail = buf[-overlap:] if buf and overlap > 0 else ""
                buf = f"{tail}\n{para}".strip() if tail else para
            else:
                # 超长单段按句号/换行二次切分
                for start in range(0, len(para), max_chars - overlap):
                    piece = para[start : start + max_chars].strip()
                    if len(piece) > 20:
                        chunks.append(piece)
                buf = ""
    if buf and len(buf) > 15:
        chunks.append(buf)
    return chunks


def extract_chunks_from_pdf_bytes(filename: str, raw_bytes: bytes) -> list[dict]:
    """逐页解析 PDF 文本并生成带精确页码溯源标签的知识卡片"""
    reader = PdfReader(io.BytesIO(raw_bytes))
    cards: list[dict] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if len(page_text) < 20:
            continue
        pieces = split_text_paragraphs(page_text)
        for part_no, body in enumerate(pieces, start=1):
            title = f"第 {page_idx} 页" if len(pieces) == 1 else f"第 {page_idx} 页 · 片段 {part_no}"
            cards.append(
                {
                    "source": filename,
                    "title": title,
                    "content": f"【来源：{filename} | 章节：{title}】\n{body}",
                }
            )
    return cards


@asynccontextmanager
async def lifespan(app: FastAPI):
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
        print(f"[警告] 启动初始化未完全成功: {last_err}")
    yield


app = FastAPI(title="Auto Parts Sales Hybrid RAG Agent v2.0", lifespan=lifespan)


class HistoryTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryTurn] = []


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
        sources = conn.execute(
            "SELECT source, COUNT(*) AS cnt FROM knowledge_chunks GROUP BY source ORDER BY source;"
        ).fetchall()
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
        "version": "2.0",
        "vector_dim": EMBED_DIM,
        "index_type": "pgvector HNSW + Hybrid Rerank",
        "total_chunks": total_chunks,
        "sources": sources,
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
        hist_dicts = [{"role": h.role, "content": h.content} for h in body.history]
        return await run_hybrid_agent(msg, history=hist_dicts)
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


@app.post("/api/upload-doc")
async def api_upload_document(file: UploadFile = File(...)):
    """解析上传的 PDF 或 Markdown/TXT 手册，按页/段落切块后基于 SHA-256 增量写入云端 pgvector"""
    filename = (file.filename or "uploaded_doc").strip()
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".md", ".txt"):
        raise HTTPException(status_code=400, detail="仅支持上传 .pdf、.md 或 .txt 格式文档")

    raw_bytes = await file.read()
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="单个文档请勿超过 10 MB")

    try:
        if ext == ".pdf":
            cards = extract_chunks_from_pdf_bytes(filename, raw_bytes)
        else:
            text = raw_bytes.decode("utf-8", errors="replace")
            pieces = split_text_paragraphs(text)
            cards = [
                {
                    "source": filename,
                    "title": f"段落 {idx}",
                    "content": f"【来源：{filename} | 章节：段落 {idx}】\n{body}",
                }
                for idx, body in enumerate(pieces, start=1)
            ]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"文档解析失败: {exc}") from exc

    if not cards:
        raise HTTPException(status_code=400, detail="未能从文档中提取到有效文字（请确认不是纯扫描图片 PDF）")

    cfg = get_settings()
    with psycopg.connect(cfg["DATABASE_URL"], autocommit=True, row_factory=dict_row) as conn:
        existing_hashes = {
            r["content_hash"]
            for r in conn.execute("SELECT content_hash FROM knowledge_chunks;").fetchall()
        }

        new_cards = []
        for c in cards:
            chash = hashlib.sha256(c["content"].encode("utf-8")).hexdigest()
            if chash not in existing_hashes:
                c["content_hash"] = chash
                new_cards.append(c)
                existing_hashes.add(chash)

        if new_cards:
            vectors = embed_texts_mrl(
                [c["content"] for c in new_cards],
                api_key=cfg["GEMINI_API_KEY"],
                task_type="RETRIEVAL_DOCUMENT",
                proxy_url=cfg["HTTPS_PROXY"],
            )
            for c, vec in zip(new_cards, vectors):
                conn.execute(
                    """
                    INSERT INTO knowledge_chunks (source, title, content, content_hash, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT (content_hash) DO NOTHING;
                    """,
                    (c["source"], c["title"], c["content"], c["content_hash"], json.dumps(vec)),
                )

        total = conn.execute("SELECT COUNT(*) AS cnt FROM knowledge_chunks;").fetchone()["cnt"]

    return {
        "ok": True,
        "filename": filename,
        "parsed_chunks": len(cards),
        "inserted_new": len(new_cards),
        "skipped_duplicates": len(cards) - len(new_cards),
        "total_chunks": total,
    }
