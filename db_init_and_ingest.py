"""
【第 2 关核心模块 A：PostgreSQL + pgvector 混合数据库建表与增量向量入库】

核心工程亮点（也是简历与面试高频得分点）：
1. MRL 弹性维度裁剪 (768 维) + L2 归一化 + HNSW 高速向量图索引：
   - 相比原始 3072 维，存储体积减少 75%，且完美支持 pgvector 的 HNSW 近似最近邻索引；
   - 区分 RETRIEVAL_DOCUMENT（文档入库）与 RETRIEVAL_QUERY（用户提问）非对称编码。
2. 基于 SHA-256 指纹的增量幂等入库：
   - 每次启动自动对比文本哈希，未修改的知识卡片 0 API 消耗直接跳过，彻底告别重复算向量。
3. 同库混合架构（Hybrid Storage）：
   - knowledge_chunks 表（非结构化向量表）：存储产品资料、FAQ、海外销冠英文话术；
   - parts_catalog 表（结构化业务表）：存储真实汽配 SKU、OE 原厂零件号、车型年份与阶梯批发价。
"""

import hashlib
import json
import math
import os
from pathlib import Path

import httpx
import psycopg
from psycopg.rows import dict_row

from step1_rag_kernel import KNOWLEDGE_DIR, load_env, split_markdown_by_heading

BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 768
BATCH_EMBED_URL = f"https://generativelanguage.googleapis.com/v1beta/{EMBEDDING_MODEL}:batchEmbedContents"


def get_settings() -> dict[str, str]:
    file_env = load_env(BASE_DIR / ".env")
    # 注意：在云端 Docker 容器内 HTTPS_PROXY 会被显式设为空字符串 ""，此时绝不能回退读取本地 Windows 的 127.0.0.1 代理
    proxy_val = os.environ["HTTPS_PROXY"] if "HTTPS_PROXY" in os.environ else file_env.get("HTTPS_PROXY", "")
    return {
        "DATABASE_URL": os.environ.get("DATABASE_URL")
        or file_env.get("DATABASE_URL")
        or "postgresql://postgres:autoparts123@127.0.0.1:5432/postgres",
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY") or file_env.get("GEMINI_API_KEY", ""),
        "DEEPSEEK_API_KEY": os.environ.get("DEEPSEEK_API_KEY") or file_env.get("DEEPSEEK_API_KEY", ""),
        "HTTPS_PROXY": proxy_val,
    }


def _l2_normalize(vec: list[float]) -> list[float]:
    """MRL 裁剪到 768 维后执行标准 L2 单位向量归一化，确保余弦相似度精度"""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [round(x / norm, 6) for x in vec]


def embed_texts_mrl(
    texts: list[str],
    api_key: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
    proxy_url: str = "",
) -> list[list[float]]:
    """调用 Gemini Embedding 接口生成 768 维归一化向量（支持自动批量分片）"""
    if not api_key:
        raise RuntimeError("未配置 GEMINI_API_KEY，无法生成向量")

    all_vectors: list[list[float]] = []
    client_kwargs: dict = {"timeout": 25.0}
    if proxy_url:
        client_kwargs["proxy"] = proxy_url

    with httpx.Client(**client_kwargs) as client:
        for start in range(0, len(texts), 50):
            batch = texts[start : start + 50]
            payload = {
                "requests": [
                    {
                        "model": EMBEDDING_MODEL,
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                        "outputDimensionality": EMBED_DIM,
                    }
                    for t in batch
                ]
            }
            resp = client.post(
                BATCH_EMBED_URL,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Gemini Embedding HTTP {resp.status_code}: {resp.text}")
            data = resp.json()
            for item in data["embeddings"]:
                all_vectors.append(_l2_normalize(item["values"]))

    return all_vectors


SEED_PARTS = [
    (
        "LED-TOY-COR18-H11",
        "LED Headlight",
        "汽车高亮 LED 大灯（近光 H11 升级款）",
        "Automotive LED Headlight Bulb (Low Beam H11 Upgrade)",
        "81150-02E60-UPG",
        "Toyota",
        "Corolla",
        2014,
        2019,
        "H11 接口, 6000K 冷白光, 航空铝主动散热",
        1200,
        10,
        18.50,
        15.20,
        13.60,
        "2014-2019 卡罗拉分原车卤素灯碗(H11近光/9005远光)与原厂一体式LED总成两版，必须请客户提供原车灯泡型号或灯座照片核对，不可直接承诺100%通用。",
    ),
    (
        "LED-TOY-COR18-9005",
        "LED Headlight",
        "汽车高亮 LED 大灯（远光 9005/HB3 升级款）",
        "Automotive LED Headlight Bulb (High Beam 9005/HB3)",
        "81110-02E60-UPG",
        "Toyota",
        "Corolla",
        2014,
        2019,
        "9005/HB3 接口, 6000K 冷白光, 风扇散热",
        950,
        10,
        18.50,
        15.20,
        13.60,
        "适配原车 9005/HB3 远光灯槽，需与客户确认远/近光需求及防尘盖空间。",
    ),
    (
        "LED-UNI-H4",
        "LED Headlight",
        "远近一体双光汽车 LED 大灯（H4 接口）",
        "Hi/Lo Dual Beam LED Headlight Bulb (H4/9003)",
        "UNI-LED-H4-6000K",
        "Universal H4",
        "H4 Models (Hilux / Yaris / Fit)",
        2010,
        2024,
        "H4 三插脚远近一体, 低功耗散热设计",
        2500,
        20,
        16.80,
        13.90,
        12.10,
        "仅限原车为 H4 卤素三插脚灯泡的车型替换安装，必须核对具体车型年份与原车灯泡规格。",
    ),
    (
        "BP-TOY-COR18-FR",
        "Brake Pads",
        "低粉尘静音陶瓷前刹车片",
        "Front Ceramic Brake Pads Set (Low Dust & Quiet)",
        "04465-02410",
        "Toyota",
        "Corolla",
        2014,
        2019,
        "前轮陶瓷耐磨配方 (适配 1.8L/2.0L)",
        860,
        20,
        14.20,
        11.80,
        9.90,
        "2018 款卡罗拉不同市场卡钳存在 04465-02410 与 04465-02390 两种 OE 规格，报价或发货前务必请客户核对原车刹车片 OE 号或车架号(VIN)。",
    ),
    (
        "BP-HON-CIV19-FR",
        "Brake Pads",
        "高性能陶瓷前刹车片",
        "Front Ceramic Brake Pads Set",
        "45022-TBA-A00",
        "Honda",
        "Civic",
        2016,
        2021,
        "前轮陶瓷低噪音配方 (适配 1.5T/2.0L)",
        640,
        20,
        15.00,
        12.40,
        10.50,
        "需向客户确认前轮还是后轮，并核对 OE 号 45022-TBA-A00 或原车照片。",
    ),
    (
        "OF-TOY-90915",
        "Oil Filter",
        "长效旋装式机油滤清器",
        "Spin-on Engine Oil Filter",
        "90915-YZZF2",
        "Toyota",
        "Corolla / Camry / RAV4",
        2012,
        2022,
        "铁壳旋装式合成纤维滤纸 (含硅胶止回阀)",
        5000,
        50,
        2.80,
        1.95,
        1.55,
        "卡罗拉部分年份使用纸芯式滤芯(04152-YZZA6)，部分使用铁壳式(90915-YZZF2)，务必请客户提供 OE 号或发动机型号确认。",
    ),
    (
        "AF-TOY-COR18-17801",
        "Air Filter",
        "发动机高效空气滤清器",
        "Engine Air Filter Element",
        "17801-0T030",
        "Toyota",
        "Corolla",
        2014,
        2019,
        "高密度阻尘无纺布滤芯 (燃油版)",
        3200,
        50,
        3.60,
        2.50,
        1.98,
        "燃油版与双擎混动版(Hybrid)空气滤芯尺寸不同，需请客户确认发动机排量及是否混动。",
    ),
    (
        "LED-FORD-F150-H13",
        "LED Headlight",
        "美规皮卡抗频闪 LED 大灯（H13/9008）",
        "CANBUS Ready LED Headlight Bulb (H13/9008)",
        "AL3Z-13008-A-UPG",
        "Ford",
        "F-150",
        2009,
        2014,
        "H13/9008 双光接口, 内置温控驱动",
        420,
        10,
        22.00,
        18.50,
        16.20,
        "原厂自带氙气(HID)高配版不通用，仅适用原厂卤素 H13 版本，请客户拍原车插头确认。",
    ),
    (
        "SP-TOY-CAM20-90919",
        "Spark Plug",
        "双铱金长寿命火花塞",
        "Double Iridium Spark Plug",
        "90919-01275",
        "Toyota",
        "Camry",
        2018,
        2023,
        "M12 螺纹双铱金电极 (适配 2.0L/2.5L 发动机)",
        1500,
        40,
        4.50,
        3.60,
        2.95,
        "2018-2023 凯美瑞 2.0L 与 2.5L/混动版火花塞热值存在差异，下单前务必请客户核对车架号(VIN)或原车火花塞 OE 号(90919-01275)。",
    ),
]


def init_database_and_ingest() -> dict:
    """初始化表结构、写入真实汽配零件表，并对 Markdown 知识卡片做增量向量化入库"""
    cfg = get_settings()
    with psycopg.connect(cfg["DATABASE_URL"], autocommit=True, row_factory=dict_row) as conn:
        # 1. 激活 pgvector 插件
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # 2. 创建非结构化向量知识表 + HNSW 向量索引
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id SERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                embedding VECTOR({EMBED_DIM}) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_hnsw
            ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);
        """)

        # 3. 创建结构化汽配零件与阶梯价格表
        conn.execute("""
            CREATE TABLE IF NOT EXISTS parts_catalog (
                sku TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                part_name_cn TEXT NOT NULL,
                part_name_en TEXT NOT NULL,
                oe_number TEXT NOT NULL,
                vehicle_brand TEXT NOT NULL,
                vehicle_model TEXT NOT NULL,
                year_from INT NOT NULL,
                year_to INT NOT NULL,
                connector_or_spec TEXT NOT NULL,
                stock_qty INT NOT NULL,
                moq INT NOT NULL,
                price_10_usd NUMERIC(10, 2) NOT NULL,
                price_100_usd NUMERIC(10, 2) NOT NULL,
                price_500_usd NUMERIC(10, 2) NOT NULL,
                fitment_note TEXT NOT NULL
            );
        """)

        # 4. 幂等初始化 8 款典型跨境汽配 SKU
        for part in SEED_PARTS:
            conn.execute(
                """
                INSERT INTO parts_catalog (
                    sku, category, part_name_cn, part_name_en, oe_number,
                    vehicle_brand, vehicle_model, year_from, year_to,
                    connector_or_spec, stock_qty, moq,
                    price_10_usd, price_100_usd, price_500_usd, fitment_note
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (sku) DO NOTHING;
                """,
                part,
            )

        # 5. 检查 knowledge/ 目录下的所有 Markdown 卡片，只对未入库的新卡片算向量
        existing_hashes = {
            r["content_hash"]
            for r in conn.execute("SELECT content_hash FROM knowledge_chunks;").fetchall()
        }

        pending_chunks: list[dict] = []
        for md_file in sorted(KNOWLEDGE_DIR.glob("*.md")):
            for chunk in split_markdown_by_heading(md_file):
                chash = hashlib.sha256(chunk["content"].encode("utf-8")).hexdigest()
                if chash not in existing_hashes:
                    chunk["content_hash"] = chash
                    pending_chunks.append(chunk)
                    existing_hashes.add(chash)

        inserted = 0
        if pending_chunks and cfg["GEMINI_API_KEY"] and "粘贴" not in cfg["GEMINI_API_KEY"]:
            vectors = embed_texts_mrl(
                [c["content"] for c in pending_chunks],
                api_key=cfg["GEMINI_API_KEY"],
                task_type="RETRIEVAL_DOCUMENT",
                proxy_url=cfg["HTTPS_PROXY"],
            )
            for chunk, vec in zip(pending_chunks, vectors):
                conn.execute(
                    """
                    INSERT INTO knowledge_chunks (source, title, content, content_hash, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT (content_hash) DO NOTHING;
                    """,
                    (chunk["source"], chunk["title"], chunk["content"], chunk["content_hash"], json.dumps(vec)),
                )
                inserted += 1

        total_chunks = conn.execute("SELECT COUNT(*) AS cnt FROM knowledge_chunks;").fetchone()["cnt"]
        total_parts = conn.execute("SELECT COUNT(*) AS cnt FROM parts_catalog;").fetchone()["cnt"]

    return {
        "inserted_new_chunks": inserted,
        "total_chunks": total_chunks,
        "total_parts": total_parts,
    }


if __name__ == "__main__":
    summary = init_database_and_ingest()
    print(f"[数据库初始化完成] 新增向量卡片={summary['inserted_new_chunks']} 张 | "
          f"库内总卡片={summary['total_chunks']} 张 | 汽配 SKU={summary['total_parts']} 款")
