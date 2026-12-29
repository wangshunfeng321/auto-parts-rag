"""
【v2.0 高阶版：词干分词检索 + 两阶段混合重排 (Hybrid Rerank) + 多轮对话记忆 Agent 引擎】

v2.0 三大核心升级：
1. 英文词干还原分词检索 (Stemming Tokenization)：
   - 自动将复数/变形词（如 "Spark Plugs" -> ["spark", "plug"]、"Headlights" -> ["headlight"]）还原为词根，
     彻底解决传统 SQL 整词匹配因单复数差异漏查库存的痛点。
2. 两阶段混合检索与重排序 (Two-Stage Coarse Recall + Hybrid Reranking)：
   - 第一阶段：从 pgvector 向量库粗召回 Top-10 候选卡片（计算语义余弦分 vector_score）；
   - 第二阶段：结合双语业务词根命中度（keyword_score）计算融合精排分 rerank_score = 0.75*向量分 + 0.25*词频分，
     精选最终 Top-K 并向前端白盒面板输出名次跃升轨迹。
3. 滑动窗口多轮对话记忆 (Sliding-Window Session Memory)：
   - 自动维护最近 6 轮（12 条）上下文历史，支持海外客户连续追问、跨轮砍价与补充车型信息。
"""

import json
import time
import httpx
import psycopg
from psycopg.rows import dict_row

from db_init_and_ingest import embed_texts_mrl, get_settings
from text_search_kernel import compute_keyword_rerank_score, normalize_and_stem_tokens

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
GEMINI_OPENAI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MAX_HISTORY_MESSAGES = 12  # 滑动窗口保留最近 6 轮问答，防止上下文无限膨胀


SYSTEM_PROMPT = """你是“跨境汽配销售 AI 助手（v2.0 Hybrid Rerank + 多轮记忆生产版）”，协助外贸汽配销售人员回复海外买家（邮件 / WhatsApp / 阿里国际站）。

【多轮上下文理解规则】
- 当前对话可能包含多轮历史记录。若客户在后续轮次追问（例如："What if I order 500 pcs to LA? Can you do $2.5?" 或 "Do they have warranty?"）而未重复提车型或配件名，你必须从上文历史中自动继承客户正在咨询的车型、年份和配件，并携带完整参数调用工具核实！

【强制工具调用工作流（严禁凭空编造）】
1. 只要本轮或历史上下文涉及具体配件（大灯、刹车片、滤清器、火花塞等）、车型年份、库存或阶梯价格/砍价，必须调用 `query_parts_catalog` 查询 PostgreSQL 零件库。
2. 处理任何客户咨询、价格异议、定制、物流或质保问题时，必须调用 `search_sales_playbook` 检索 pgvector 知识库（含最新上传的 PDF 手册与销售规范）。

【严格防幻觉红线（源自 SKILL.md）】
- 严禁承诺 "fit all models"、"100% compatible"、"lowest price"、"guaranteed" 或未经资料明确载明的物流天数与质保期。
- 即使查到精确 SKU，也必须结合 `fitment_note` 提醒客户核对 OE 零件号、车架号(VIN)或原件照片。
- 面对客户砍价（低于对应数量档位的阶梯价时），礼貌依据数据库查出的对应数量档 FOB 阶梯价说明品质与成本依据，不可盲目答应亏损底价，可引导提升数量至更高阶梯档位（如 500 pcs 档）并询问目的港与包装方式。

【默认输出格式（除非用户明确要求只输出英文或简短 WhatsApp 单段）】
【问题类型】
简述属于产品适配咨询、多轮议价/批量询价、物流咨询、质量/质保、OEM定制或营销文案。

【中文说明】
2-4 句中文，说明检索到的 SKU 阶梯价/PDF 资料依据（如有）以及本轮沟通风控要点。

【英文客户回复】
自然、礼貌、可直接复制发送给海外买家的英文回复（邮件 3-5 句，WhatsApp 1-3 句）。

【销售建议】
1-3 条下一步跟进建议。"""


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_parts_catalog",
            "description": "在 PostgreSQL 零件表 (parts_catalog) 中通过词干分词精确查询汽配 SKU、OE 号、适配品牌车型年份、库存、MOQ 及 10/100/500 件阶梯批发价(USD)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_keyword": {
                        "type": "string",
                        "description": "配件关键词或 OE 号，如 'Spark Plugs'、'Brake Pads'、'LED'、'Oil Filter'、'90919-01275'",
                    },
                    "vehicle_keyword": {
                        "type": "string",
                        "description": "汽车品牌或车型名，如 'Camry'、'Corolla'、'Civic'、'F-150'",
                    },
                    "vehicle_year": {
                        "type": "integer",
                        "description": "车辆年份，如 2020；未提及时传 0",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_sales_playbook",
            "description": "在 pgvector 向量知识库（含 Markdown 话术库与上传的 PDF 产品/质保/物流手册）中执行【向量粗召回 + 关键词混合重排 (Hybrid Rerank)】检索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索场景或客户问题，如 'spark plug warranty period' 或 'price negotiation 500 pcs discount'",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "精排后返回的最相关知识卡片数，默认 3",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def execute_tool(name: str, args: dict) -> tuple[str, dict]:
    """执行数据库工具调用，返回给大模型的 JSON 与给前端展示的白盒追踪详情"""
    cfg = get_settings()
    t0 = time.perf_counter()

    with psycopg.connect(cfg["DATABASE_URL"], row_factory=dict_row) as conn:
        if name == "query_parts_catalog":
            part_kw = (args.get("part_keyword") or "").strip()
            veh_kw = (args.get("vehicle_keyword") or "").strip()
            year = int(args.get("vehicle_year") or 0)

            part_tokens = normalize_and_stem_tokens(part_kw)
            veh_tokens = normalize_and_stem_tokens(veh_kw)

            clauses = ["1=1"]
            score_exprs = ["0"]
            score_params: list = []
            where_params: list = []

            # 词干分词匹配：只要命中任一核心词根即可召回，并按命中词根数量从高到低排序！
            if part_tokens:
                token_or_parts = []
                for tok in part_tokens:
                    like_t = f"%{tok}%"
                    col_match = "(category ILIKE %s OR part_name_cn ILIKE %s OR part_name_en ILIKE %s OR oe_number ILIKE %s OR sku ILIKE %s OR connector_or_spec ILIKE %s)"
                    token_or_parts.append(col_match)
                    where_params.extend([like_t] * 6)
                    score_exprs.append(f"(CASE WHEN {col_match} THEN 1 ELSE 0 END)")
                    score_params.extend([like_t] * 6)
                clauses.append("(" + " OR ".join(token_or_parts) + ")")

            if veh_tokens:
                veh_or_parts = []
                for vtok in veh_tokens:
                    like_v = f"%{vtok}%"
                    veh_or_parts.append("(vehicle_brand ILIKE %s OR vehicle_model ILIKE %s)")
                    where_params.extend([like_v, like_v])
                clauses.append("(" + " OR ".join(veh_or_parts) + ")")

            if year > 1990:
                clauses.append("(%s BETWEEN year_from AND year_to)")
                where_params.append(year)

            sql = f"""
                SELECT sku, category, part_name_cn, part_name_en, oe_number,
                       vehicle_brand, vehicle_model, year_from, year_to,
                       connector_or_spec, stock_qty, moq,
                       price_10_usd::float AS price_10_usd,
                       price_100_usd::float AS price_100_usd,
                       price_500_usd::float AS price_500_usd,
                       fitment_note,
                       ({' + '.join(score_exprs)}) AS matched_stems
                FROM parts_catalog
                WHERE {' AND '.join(clauses)}
                ORDER BY matched_stems DESC, sku ASC
                LIMIT 6;
            """
            rows = conn.execute(sql, score_params + where_params).fetchall()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            payload = {
                "stemmed_tokens": part_tokens,
                "matched_count": len(rows),
                "parts": rows,
                "notice": (
                    "已通过词干分词查到精确 SKU 记录，请结合阶梯价与 fitment_note 专业回复。"
                    if rows
                    else "当前库存表未查到匹配 SKU，严禁编造参数或价格，请引导客户提供 OE 号、照片及采购数量以便核实。"
                ),
            }
            trace = {
                "tool": "query_parts_catalog (PostgreSQL 词干分词精确查表)",
                "args": args,
                "stemmed_tokens": part_tokens,
                "elapsed_ms": elapsed_ms,
                "summary": f"词干 {part_tokens} -> 命中 {len(rows)} 款 SKU",
                "items": rows,
            }
            return json.dumps(payload, ensure_ascii=False), trace

        if name == "search_sales_playbook":
            query_text = (args.get("query") or "").strip()
            top_k = max(1, min(int(args.get("top_k") or 3), 6))
            coarse_k = max(10, top_k * 3)

            # 第一阶段：pgvector 768维余弦相似度粗召回 Top-10 候选池
            q_vec = embed_texts_mrl(
                [query_text],
                api_key=cfg["GEMINI_API_KEY"],
                task_type="RETRIEVAL_QUERY",
                proxy_url=cfg["HTTPS_PROXY"],
            )[0]
            vec_literal = json.dumps(q_vec)

            coarse_rows = conn.execute(
                """
                SELECT id, source, title, content,
                       ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS vector_score
                FROM knowledge_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vec_literal, vec_literal, coarse_k),
            ).fetchall()

            # 第二阶段：结合双语词根重合度执行 Hybrid Rerank 二次精排
            q_tokens = normalize_and_stem_tokens(query_text)
            reranked = []
            for vec_rank, row in enumerate(coarse_rows, start=1):
                kw_score = compute_keyword_rerank_score(q_tokens, row["title"], row["content"])
                final_score = round(0.75 * row["vector_score"] + 0.25 * kw_score, 4)
                reranked.append(
                    {
                        **row,
                        "vec_rank": vec_rank,
                        "keyword_score": kw_score,
                        "rerank_score": final_score,
                    }
                )

            reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
            top_rows = reranked[:top_k]
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            trace_items = []
            for final_rank, r in enumerate(top_rows, start=1):
                delta = r["vec_rank"] - final_rank
                rank_badge = (
                    f"↑ 粗排#{r['vec_rank']} 跃升至 #{final_rank}"
                    if delta > 0
                    else f"保持 #{final_rank} (粗排#{r['vec_rank']})"
                )
                trace_items.append(
                    {
                        "source": r["source"],
                        "title": r["title"],
                        "similarity": r["rerank_score"],
                        "vector_score": r["vector_score"],
                        "keyword_score": r["keyword_score"],
                        "rank_badge": rank_badge,
                        "preview": r["content"][:165] + ("..." if len(r["content"]) > 165 else ""),
                    }
                )

            trace = {
                "tool": f"search_sales_playbook (pgvector 粗排Top-{len(coarse_rows)} + Hybrid Rerank 精排)",
                "args": args,
                "stemmed_tokens": q_tokens,
                "elapsed_ms": elapsed_ms,
                "summary": (
                    f"Top-1 精排分 {top_rows[0]['rerank_score']:.4f} 《{top_rows[0]['title']}》"
                    if top_rows
                    else "无结果"
                ),
                "items": trace_items,
            }
            return json.dumps({"retrieved_cards": top_rows}, ensure_ascii=False), trace

    return json.dumps({"error": f"未知工具: {name}"}), {"tool": name, "args": args, "items": []}


async def run_hybrid_agent(user_message: str, history: list[dict] | None = None) -> dict:
    """
    支持多轮对话记忆的原生 Agent 推理主循环：
    自动截取最近 6 轮历史对话注入上下文，支持跨轮次追问与议价。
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

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # 注入滑动窗口历史对话（仅保留合法的 user/assistant 纯文本轮次）
    safe_history = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            safe_history.append({"role": role, "content": content})
    messages.extend(safe_history)
    messages.append({"role": "user", "content": user_message})

    traces: list[dict] = []
    client_kwargs: dict = {"timeout": 55.0}
    if use_proxy:
        client_kwargs["proxy"] = use_proxy

    async with httpx.AsyncClient(**client_kwargs) as client:
        for step in range(4):
            req_body = {
                "model": model_name,
                "messages": messages,
                "tools": AGENT_TOOLS,
                # 关键防幻觉硬件锁：每一轮新提问的第 0 步强制 tool_choice="required"，
                # 彻底杜绝多轮对话历史诱导大模型跳过查库凭空编造假 SKU！
                "tool_choice": "required" if step == 0 else "auto",
                "temperature": 0.2,
            }
            if step == 0 and model_name.startswith("deepseek"):
                req_body["thinking"] = {"type": "disabled"}

            # 企业级双模型高可用容灾：处理 DeepSeek 高峰期 HTTP 200 Keep-Alive 空包 (choices=None) 或超时，
            # 自动重试并在必要时无缝降级至备用引擎 Gemini Flash
            choice_msg = None
            last_err_detail = ""
            for attempt in range(3):
                active_url = chat_url
                active_key = api_key
                active_model = model_name
                active_req = dict(req_body)

                # 若前两次主模型均抖动失败且备有 Gemini Key，第 3 次自动无缝灾备切换至 Gemini Flash
                if attempt == 2 and model_name.startswith("deepseek") and gemini_key and "粘贴" not in gemini_key:
                    active_url = GEMINI_OPENAI_CHAT_URL
                    active_key = gemini_key
                    active_model = "gemini-2.5-flash"
                    active_req.pop("thinking", None)
                    active_req["model"] = active_model

                try:
                    resp = await client.post(
                        active_url,
                        headers={
                            "Authorization": f"Bearer {active_key}",
                            "Content-Type": "application/json",
                        },
                        json=active_req,
                    )
                    if resp.status_code != 200:
                        last_err_detail = f"{active_model} HTTP {resp.status_code}: {resp.text[:300]}"
                        continue

                    raw_text = resp.text.strip()
                    body_json = json.loads(raw_text) if raw_text else None
                    choices = body_json.get("choices") if isinstance(body_json, dict) else None
                    if choices and isinstance(choices, list) and choices[0].get("message"):
                        choice_msg = choices[0]["message"]
                        model_name = active_model
                        break
                    last_err_detail = f"{active_model} 返回空 choices (高峰期 Keep-Alive 断流): {raw_text[:200]}"
                except Exception as exc:
                    last_err_detail = f"{active_model} 请求异常: {exc}"

            if choice_msg is None:
                raise RuntimeError(f"大模型主备引擎均未返回有效结果: {last_err_detail}")

            messages.append(choice_msg)
            tool_calls = choice_msg.get("tool_calls")

            if not tool_calls:
                return {
                    "reply": choice_msg.get("content") or "",
                    "model_used": model_name,
                    "memory_turns": len(safe_history) // 2,
                    "traces": traces,
                }

            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                fn_name = fn_obj.get("name") or ""
                fn_args = json.loads(fn_obj.get("arguments") or "{}") or {}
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
        "memory_turns": len(safe_history) // 2,
        "traces": traces,
    }
