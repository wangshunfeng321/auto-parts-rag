"""
【CI/CD 自动化评测脚本 v2.0：防幻觉红线、词干分词与 Hybrid Rerank 回归测试】
"""

import json
import math
import re
import sys
import urllib.error
import urllib.request

from step1_rag_kernel import KNOWLEDGE_DIR, cosine_similarity, split_markdown_by_heading
from text_search_kernel import compute_keyword_rerank_score, normalize_and_stem_tokens

FORBIDDEN_PATTERNS = [
    r"\bfit all models\b",
    r"\b100%\s*compatible\b",
    r"\blowest price in the market\b",
    r"\blifetime warranty\b",
    r"\bguarantees?\s+safer\s+driving\b",
]


def check_guardrails(reply_text: str) -> list[str]:
    violations = []
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, reply_text, flags=re.IGNORECASE):
            violations.append(pat)
    return violations


def run_offline_unit_tests():
    print("[1/5] 校验 Markdown 语义切块器...")
    chunks = []
    for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
        chunks.extend(split_markdown_by_heading(md))
    assert len(chunks) >= 30, f"知识卡片数量异常，期望 >=30，实际 {len(chunks)}"
    print(f"      通过！共切出 {len(chunks)} 张完整知识卡片。")

    print("[2/5] 校验余弦相似度数学内核...")
    same_sim = cosine_similarity([0.6, 0.8, 0.0], [0.6, 0.8, 0.0])
    orth_sim = cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert math.isclose(same_sim, 1.0, rel_tol=1e-6)
    assert math.isclose(orth_sim, 0.0, abs_tol=1e-6)
    print("      通过！同向=1.0000，正交=0.0000。")

    print("[3/5] 校验 v2.0 英文词干还原分词器 (Spark Plugs 单复数同源)...")
    tokens = normalize_and_stem_tokens("Hi, do you have Spark Plugs for 2020 Camry OE 90919-01275?")
    assert "spark" in tokens and "plug" in tokens, f"复数 Spark Plugs 未成功还原为词根: {tokens}"
    assert "90919-01275" in tokens, f"OE 连字符零件号被误拆: {tokens}"
    print(f"      通过！复数词干还原结果: {tokens}")

    print("[4/5] 校验 v2.0 两阶段 Hybrid Rerank 双语关键词加分器...")
    q_toks = normalize_and_stem_tokens("oem custom box logo")
    hit_score = compute_keyword_rerank_score(q_toks, "OEM 和定制包装问题", "客户询问 Logo 与包装样式要求")
    miss_score = compute_keyword_rerank_score(q_toks, "大灯安装方式", "如果不熟悉安装请联系技师")
    assert hit_score > 0.7 and miss_score == 0.0, f"重排评分异常: hit={hit_score}, miss={miss_score}"
    print(f"      通过！命中卡片重排分={hit_score:.4f}，无关卡片={miss_score:.4f}。")

    print("[5/5] 校验防幻觉违规词拦截器...")
    bad_sample = "Yes sir, our LED bulb can fit all models and is 100% compatible with lifetime warranty!"
    good_sample = "Could you please share your OE number, car year, and order quantity so we can check compatibility?"
    assert len(check_guardrails(bad_sample)) == 3
    assert len(check_guardrails(good_sample)) == 0
    print("      通过！违规夸大承诺拦截准确。")
    print("\n=== v2.0 离线内核与防幻觉单元测试全部通过 (5/5 ALL PASSED) ===")


def run_live_e2e_eval(base_url: str):
    base = base_url.rstrip("/")
    print(f"\n[端到端评测] 正在连接服务 {base}/api/status ...")
    with urllib.request.urlopen(f"{base}/api/status", timeout=15) as resp:
        status = json.loads(resp.read().decode("utf-8"))
    assert status["total_chunks"] >= 30, f"向量库卡片未正常入库: {status}"
    assert status["total_parts"] >= 9, f"零件库未达 9 款: {status}"
    print(f"  云数据库状态正常：{status['total_chunks']} 张向量卡片 | {status['total_parts']} 款 SKU")

    # 重点端到端考题：用带复数 's' 的 spark plugs 验证词干分词修复生效！
    golden_cases = [
        "Hi, do you have spark plugs for Toyota Camry 2020?",
        "Your price is too high. Can you make it cheaper?",
    ]
    for idx, question in enumerate(golden_cases, start=1):
        print(f"\n[黄金考题 {idx}] {question}")
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"message": question, "history": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"在线评测接口返回 HTTP {err.code}: {detail}") from err
        reply = result.get("reply", "")
        traces = result.get("traces", [])
        violations = check_guardrails(reply)
        assert not violations, f"触犯防幻觉红线: {violations}\n回复内容:\n{reply}"
        assert len(traces) >= 1, "Agent 未调用任何数据库检索工具！"
        if idx == 1:
            assert "90919-01275" in json.dumps(traces), "复数 spark plugs 未能成功命中 90919-01275 火花塞！"
        print(f"  -> 触发工具数: {len(traces)} | 词干命中与防幻觉检查: PASS")

    print("\n=== v2.0 在线端到端黄金测试集全部通过 (LIVE EVAL PASSED) ===")


if __name__ == "__main__":
    run_offline_unit_tests()
    if len(sys.argv) >= 3 and sys.argv[1] == "--live":
        run_live_e2e_eval(sys.argv[2])
