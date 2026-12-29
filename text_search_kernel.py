"""
【v2.0 词干分词与混合重排纯标准库内核 (零第三方依赖)】
供 agent_engine.py (线上混合检索) 与 eval_tests.py (CI 离线单元测试) 共同调用。
"""

import re

STOPWORDS = {
    "a", "an", "the", "for", "and", "or", "with", "how", "much", "many",
    "can", "could", "you", "your", "have", "do", "does", "my", "to", "in",
    "on", "of", "is", "are", "pcs", "pc", "set", "sets", "piece", "pieces",
    "hi", "hello", "please", "need", "want", "what", "about",
}

BILINGUAL_CONCEPT_HINTS = {
    "price": ["价格", "报价", "太贵", "最低价", "price", "quotation"],
    "cheap": ["价格", "太贵", "优惠", "cheaper", "discount"],
    "discount": ["优惠", "批量", "价格", "discount", "offer"],
    "low": ["最低价", "价格", "lowest", "best price"],
    "bulk": ["批量", "数量", "bulk", "quantity"],
    "ship": ["发货", "物流", "运输", "时效", "ship", "delivery", "freight"],
    "deliveri": ["发货", "物流", "收到货", "delivery", "shipping"],
    "usa": ["美国", "海外", "usa", "united states", "los angeles"],
    "oem": ["定制", "包装", "OEM", "logo", "custom"],
    "logo": ["定制", "包装", "Logo", "OEM"],
    "box": ["定制", "包装", "packaging"],
    "sampl": ["样品", "sample"],
    "warranti": ["质保", "质量", "售后", "warranty", "defect"],
    "qualiti": ["质量", "检查", "售后", "quality"],
    "instal": ["安装", "install", "technician"],
    "fit": ["适配", "车型", "fit", "compatibility"],
}


def stem_english_word(word: str) -> str:
    """轻量透明的英文词干还原器（把复数/变形词还原为词根，如 plugs -> plug, warranties -> warranti）"""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "i"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("ing") and len(w) >= 6:
        w = w[:-3]
    return w


def normalize_and_stem_tokens(text: str) -> list[str]:
    """将中英文查询拆解为去重后的核心词根列表（保留 OE 零件号连字符与中文词组）"""
    if not text:
        return []
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*|[\u4e00-\u9fff]{2,}", text.lower())
    result: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        stemmed = stem_english_word(tok) if tok.isascii() and "-" not in tok else tok
        if stemmed and stemmed not in STOPWORDS and stemmed not in result:
            result.append(stemmed)
    return result


def compute_keyword_rerank_score(query_tokens: list[str], title: str, content: str) -> float:
    """计算查询词根（及双语同义词）在候选卡片标题(1.5x)与正文(1.0x)中的覆盖得分 [0, 1]"""
    if not query_tokens:
        return 0.0
    title_low = title.lower()
    content_low = content.lower()
    hits = 0.0

    for tok in query_tokens:
        candidate_terms = [tok] + [t.lower() for t in BILINGUAL_CONCEPT_HINTS.get(tok, [])]
        if any(term in title_low for term in candidate_terms):
            hits += 1.5
        elif any(term in content_low for term in candidate_terms):
            hits += 1.0

    max_possible = len(query_tokens) * 1.2
    return round(min(1.0, hits / max_possible), 4)
