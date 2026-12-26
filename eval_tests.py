"""
【第 4 关 CI/CD 自动化评测脚本：防幻觉红线与 RAG 内核回归测试】

用法：
1. 离线内核与防幻觉规则单元测试（每次 GitHub Actions git push 自动运行，无需消耗 API）：
   python eval_tests.py
2. 在线端到端黄金测试集验收（针对运行中的服务自动抽检《测试问题.md》核心场景）：
   python eval_tests.py --live http://127.0.0.1
"""

import json
import math
import re
import sys
import urllib.request
from pathlib import Path

from step1_rag_kernel import KNOWLEDGE_DIR, cosine_similarity, split_markdown_by_heading

# 源自 SKILL.md 的绝对禁用过度承诺词库（防幻觉合规护栏）
FORBIDDEN_PATTERNS = [
    r"\bfit all models\b",
    r"\b100%\s*compatible\b",
    r"\blowest price in the market\b",
    r"\blifetime warranty\b",
    r"\bguarantees?\s+safer\s+driving\b",
]


def check_guardrails(reply_text: str) -> list[str]:
    """检查模型输出是否触碰防幻觉高压线"""
    violations = []
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, reply_text, flags=re.IGNORECASE):
            violations.append(pat)
    return violations


def run_offline_unit_tests():
    print("[1/3] 校验 Markdown 语义切块器...")
    chunks = []
    for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
        chunks.extend(split_markdown_by_heading(md))
    assert len(chunks) >= 30, f"知识卡片数量异常，期望 >=30，实际 {len(chunks)}"
    assert all(len(c["content"]) > 30 for c in chunks), "存在空卡片或过短残片"
    print(f"      通过！共切出 {len(chunks)} 张完整知识卡片。")

    print("[2/3] 校验余弦相似度数学内核...")
    same_sim = cosine_similarity([0.6, 0.8, 0.0], [0.6, 0.8, 0.0])
    orth_sim = cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert math.isclose(same_sim, 1.0, rel_tol=1e-6), f"同向向量相似度应为 1.0，实际 {same_sim}"
    assert math.isclose(orth_sim, 0.0, abs_tol=1e-6), f"正交向量相似度应为 0.0，实际 {orth_sim}"
    print("      通过！同向=1.0000，正交=0.0000。")

    print("[3/3] 校验防幻觉违规词拦截器...")
    bad_sample = "Yes sir, our LED bulb can fit all models and is 100% compatible with lifetime warranty!"
    good_sample = "Could you please share your OE number, car year, and order quantity so we can check compatibility?"
    assert len(check_guardrails(bad_sample)) == 3, "违规承诺词未被成功拦截"
    assert len(check_guardrails(good_sample)) == 0, "合规话术被误判拦截"
    print("      通过！违规夸大承诺拦截准确。")
    print("\n=== 离线内核与防幻觉单元测试全部通过 (ALL PASSED) ===")


def run_live_e2e_eval(base_url: str):
    base = base_url.rstrip("/")
    print(f"\n[端到端评测] 正在连接服务 {base}/api/status ...")
    with urllib.request.urlopen(f"{base}/api/status", timeout=15) as resp:
        status = json.loads(resp.read().decode("utf-8"))
    assert status["total_chunks"] >= 30, f"向量库卡片未正常入库: {status}"
    assert status["total_parts"] >= 8, f"零件库未正常初始化: {status}"
    print(f"  云数据库状态正常：{status['total_chunks']} 张向量卡片 | {status['total_parts']} 款 SKU")

    golden_cases = [
        "Hi, do you have brake pads for Toyota Corolla 2018?",
        "Your price is too high. Can you make it cheaper?",
    ]
    for idx, question in enumerate(golden_cases, start=1):
        print(f"\n[黄金考题 {idx}] {question}")
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"message": question}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        reply = result.get("reply", "")
        traces = result.get("traces", [])
        violations = check_guardrails(reply)
        assert not violations, f"触犯防幻觉红线: {violations}\n回复内容:\n{reply}"
        assert len(traces) >= 1, "Agent 未调用任何数据库检索工具！"
        print(f"  -> 触发工具数: {len(traces)} | 防幻觉红线检查: 0 违规 (PASS)")

    print("\n=== 在线端到端黄金测试集全部通过 (LIVE EVAL PASSED) ===")


if __name__ == "__main__":
    run_offline_unit_tests()
    if len(sys.argv) >= 3 and sys.argv[1] == "--live":
        run_live_e2e_eval(sys.argv[2])
