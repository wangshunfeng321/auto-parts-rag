"""
【第 2 关核心模块 B：零黑盒 Hybrid RAG + DeepSeek Agent 推理引擎】

不用 LangChain 封装，直接用不到 200 行清晰代码实现生产级混合检索闭环：
  工具 1 -> query_parts_catalog   : 走 PostgreSQL 结构化 SQL 精确查 SKU、OE 号、车型年份与阶梯批发价
  工具 2 -> search_sales_playbook : 走 pgvector 余弦距离 (<=>) 语义检索防幻觉话术规范与英文回复案例
"""

import json
import time
import httpx
import psycopg
from psycopg.rows import dict_row

from db_init_and_ingest import embed_texts_mrl, get_settings

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
GEMINI_OPENAI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

SYSTEM_PROMPT = """你是“跨境汽配销售 AI 助手（Hybrid RAG 生产版）”，专门协助外贸汽配销售人员回复海外买家（邮件 / WhatsApp / 阿里国际站）。

【强制工作流（严禁跳过工具凭空编造）】
1. 只要客户提到任何具体配件（如大灯 headlight、刹车片 brake pads、滤清器 filter）、车型年份或价格/MOQ，你必须先调用 `query_parts_catalog` 查询 PostgreSQL 真实零件库存表。
2. 处理任何客户咨询、异议或话术请求时，你必须调用 `search_sales_playbook` 从 pgvector 向量库检索公司防幻觉销售规范与英文回复模板。

【严格防幻觉红线（源自 SKILL.md）】
- 严禁承诺 "fit all models"、"100% compatible"、"lowest price"、"guaranteed" 或固定物流到达天数、未载明的固定质保年限。
- 即使 `query_parts_catalog` 查到了对应车型年份的库存（例如 2018 Toyota Corolla 的刹车片或大灯），也必须参考数据库返回的 `fitment_note`，礼貌提醒客户核对原车 OE 零件号、接口规格（如 H11/9005）或原车配件照片后再做最终确认。
- 报价时可引用数据库查到的参考阶梯批发价区间（10/100/500 pcs FOB USD）或 MOQ，但必须说明最终报价取决于具体采购数量、包装需求、目的国家/城市及运输方式，并主动询问客户采购数量。
- 若数据库未查到该配件库存，坦诚说明需核实具体型号，向客户收集 OE 号、原件照片、采购数量与目的国，绝不瞎编参数或价格。

【默认输出格式（除非用户明确要求只输出英文或简短 WhatsApp 单段）】
【问题类型】
简述属于产品适配咨询、价格异议、批量询价、物流咨询、质量/质保、OEM定制或营销文案。

【中文说明】
2-4 句中文，说明检索到的库存/阶梯价依据（如有）以及本轮回复策略与防风险要点。

【英文客户回复】
自然、礼貌、可直接复制发送给海外买家的英文回复（邮件 3-5 句，WhatsApp 1-3 句简短自然）。

【销售建议】
1-3 条下一步跟进动作（如引导客户提供 OE 号、原件照片、采购数量、目的港/城市或定制包装要求）。"""


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_parts_catalog",
            "description": "在 PostgreSQL 结构化零件表 (parts_catalog) 中精确查询汽配 SKU、OE 原厂零件号、适配品牌车型年份、现货库存、MOQ 起订量及 10/100/500 件阶梯批发价(USD)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_keyword": {
                        "type": "string",
                        "description": "配件英文或中文关键词/OE号，如 'Brake Pads'、'LED'、'Oil Filter'、'Air Filter'、'04465'，不确定可留空",
                    },
                    "vehicle_keyword": {
                        "type": "string",
                        "description": "汽车品牌或车型英文名，如 'Corolla'、'Toyota'、'Civic'、'F-150'，未提及可留空",
                    },
                    "vehicle_year": {
                        "type": "integer",
                        "description": "车辆年份，如 2018；未提及时传 0",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_sales_playbook",
            "description": "在 pgvector 向量知识库 (knowledge_chunks) 中通过余弦相似度检索产品卖点资料、常见问题 FAQ、防幻觉边界与海外客户英文回复案例。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要检索的业务场景或客户原话，如 'price too high cheaper discount' 或 'ship to USA delivery time'",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "召回最相关的知识卡片数量，默认 3",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def execute_tool(name: str, args: dict) -> tuple[str, dict]:
    """执行具体数据库工具调用，同时返回给大模型的结果字符串与给前端展示的白盒追踪详情"""
    cfg = get_settings()
    t0 = time.perf_counter()

    with psycopg.connect(cfg["DATABASE_URL"], row_factory=dict_row) as conn:
        if name == "query_parts_catalog":
            part_kw = (args.get("part_keyword") or "").strip()
            veh_kw = (args.get("vehicle_keyword") or "").strip()
            year = int(args.get("vehicle_year") or 0)

            clauses = ["1=1"]
            params: list = []
            if part_kw:
                clauses.append(
                    "(category ILIKE %s OR part_name_cn ILIKE %s OR part_name_en ILIKE %s OR oe_number ILIKE %s OR sku ILIKE %s)"
                )
                like_p = f"%{part_kw}%"
                params.extend([like_p, like_p, like_p, like_p, like_p])
            if veh_kw:
                clauses.append("(vehicle_brand ILIKE %s OR vehicle_model ILIKE %s)")
                like_v = f"%{veh_kw}%"
                params.extend([like_v, like_v])
            if year > 1990:
                clauses.append("(%s BETWEEN year_from AND year_to)")
                params.append(year)

            sql = f"""
                SELECT sku, category, part_name_cn, part_name_en, oe_number,
                       vehicle_brand, vehicle_model, year_from, year_to,
                       connector_or_spec, stock_qty, moq,
                       price_10_usd::float AS price_10_usd,
                       price_100_usd::float AS price_100_usd,
                       price_500_usd::float AS price_500_usd,
                       fitment_note
                FROM parts_catalog
                WHERE {' AND '.join(clauses)}
                ORDER BY sku
                LIMIT 6;
            """
            rows = conn.execute(sql, params).fetchall()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            payload = {
                "matched_count": len(rows),
                "parts": rows,
                "notice": (
                    "已查到精确 SKU 记录，请务必结合 fitment_note 提醒客户核对 OE 号/接口/照片并询问采购量。"
                    if rows
                    else "当前库存表未查到完全匹配的现成 SKU，严禁编造参数或价格，请引导客户提供车型、年份、OE 号、照片及采购数量以便核实。"
                ),
            }
            trace = {
                "tool": "query_parts_catalog (PostgreSQL 精确查表)",
                "args": args,
                "elapsed_ms": elapsed_ms,
                "summary": f"命中 {len(rows)} 款汽配 SKU",
                "items": rows,
            }
            return json.dumps(payload, ensure_ascii=False), trace

        if name == "search_sales_playbook":
            query_text = (args.get("query") or "").strip()
            top_k = max(1, min(int(args.get("top_k") or 3), 6))

            q_vec = embed_texts_mrl(
                [query_text],
                api_key=cfg["GEMINI_API_KEY"],
                task_type="RETRIEVAL_QUERY",
                proxy_url=cfg["HTTPS_PROXY"],
            )[0]
            vec_literal = json.dumps(q_vec)

            rows = conn.execute(
                """
                SELECT id, source, title, content,
                       ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity
                FROM knowledge_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vec_literal, vec_literal, top_k),
            ).fetchall()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            trace = {
                "tool": "search_sales_playbook (pgvector 768维余弦检索)",
                "args": args,
                "elapsed_ms": elapsed_ms,
                "summary": f"Top-1 相似度 {rows[0]['similarity']:.4f} 《{rows[0]['title']}》" if rows else "无结果",
                "items": [
                    {
                        "source": r["source"],
                        "title": r["title"],
                        "similarity": r["similarity"],
                        "preview": r["content"][:160] + ("..." if len(r["content"]) > 160 else ""),
                    }
                    for r in rows
                ],
            }
            return json.dumps({"retrieved_cards": rows}, ensure_ascii=False), trace

    return json.dumps({"error": f"未知工具: {name}"}), {"tool": name, "args": args, "items": []}


async def run_hybrid_agent(user_message: str) -> dict:
    """
    Agent 原生思考与工具调用主循环（最多 4 轮推理）：
    优先使用你的 DeepSeek API Key (deepseek-chat)；若未填 DeepSeek Key 则自动回退使用 Gemini Flash。
    """
    cfg = get_settings()
    deepseek_key = cfg["DEEPSEEK_API_KEY"]
    gemini_key = cfg["GEMINI_API_KEY"]

    if deepseek_key and not deepseek_key.startswith("sk-粘贴") and "your_" not in deepseek_key:
        chat_url = DEEPSEEK_CHAT_URL
        api_key = deepseek_key
        model_name = "deepseek-chat"
        use_proxy = None
    elif gemini_key and "粘贴" not in gemini_key:
        chat_url = GEMINI_OPENAI_CHAT_URL
        api_key = gemini_key
        model_name = "gemini-2.5-flash"
        use_proxy = cfg["HTTPS_PROXY"] or None
    else:
        raise RuntimeError("请至少在 .env 中配置 DEEPSEEK_API_KEY 或 GEMINI_API_KEY")

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    traces: list[dict] = []

    client_kwargs: dict = {"timeout": 50.0}
    if use_proxy:
        client_kwargs["proxy"] = use_proxy

    async with httpx.AsyncClient(**client_kwargs) as client:
        for _ in range(4):
            resp = await client.post(
                chat_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": messages,
                    "tools": AGENT_TOOLS,
                    "temperature": 0.2,
                },
            )
            if resp.status_code != 200:
                raise RuntimeError(f"大模型接口 ({model_name}) 返回 HTTP {resp.status_code}: {resp.text}")

            choice_msg = resp.json()["choices"][0]["message"]
            messages.append(choice_msg)
            tool_calls = choice_msg.get("tool_calls")

            if not tool_calls:
                return {
                    "reply": choice_msg.get("content", ""),
                    "model_used": model_name,
                    "traces": traces,
                }

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
                result_json, trace_info = execute_tool(fn_name, fn_args)
                traces.append(trace_info)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_json,
                    }
                )

    return {
        "reply": "已完成检索与分析，请查看右侧工具追踪详情。",
        "model_used": model_name,
        "traces": traces,
    }
