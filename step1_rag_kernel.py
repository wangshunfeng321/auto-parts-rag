"""
【第 1 关：手搓 RAG 向量检索内核（零第三方黑盒依赖）】

本脚本不依赖 LangChain / LlamaIndex 等任何黑盒框架，仅用 Python 自带标准库，
带你亲眼看懂所有企业级 RAG 系统的 3 个最底层原子动作：
  1. 语义切块 (Chunking)      : 按 Markdown 二级标题把长文档切成语义完整的知识卡片
  2. 向量化 (Embedding)       : 调 Gemini Embedding 接口，把文字变成一串高维浮点数坐标
  3. 余弦相似度 (Cosine Sim)  : 用 5 行数学公式算出“客户提问”与哪张知识卡片夹角最近
"""

import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
ENV_FILE = BASE_DIR / ".env"

# 使用 Google 最新一代通用向量模型（由你 AI Studio 的每月 Pro 赠金免费覆盖）
EMBEDDING_MODEL = "models/gemini-embedding-001"
BATCH_EMBED_URL = f"https://generativelanguage.googleapis.com/v1beta/{EMBEDDING_MODEL}:batchEmbedContents"


def load_env(env_path: Path) -> dict[str, str]:
    """极简 .env 读取器：让你看清所谓 dotenv 库底层其实只是按 '=' 读文本"""
    config: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            config[k.strip()] = v.strip().strip('"').strip("'")
    return config


# ==================== 内核动作 1：语义切块 (Chunking) ====================

def split_markdown_by_heading(md_path: Path) -> list[dict]:
    """
    为什么不用网上教程那种“每 500 字强行切一刀”？
    因为硬切会把【客户问题】和下面的【英文回复模板】劈成两半！
    按 Markdown 的 '## ' 二级标题切分，能保证每一块都是一张语义完整的知识卡片。
    """
    text = md_path.read_text(encoding="utf-8")
    chunks: list[dict] = []
    current_title = md_path.stem
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.strip().startswith("## "):
            body = "\n".join(current_lines).strip()
            if body and len(body) > 20:
                chunks.append({
                    "source": md_path.name,
                    "title": current_title,
                    "content": f"【来源：{md_path.name} | 章节：{current_title}】\n{body}",
                })
            current_title = line.strip().lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)

    # 收尾最后一块
    body = "\n".join(current_lines).strip()
    if body and len(body) > 20:
        chunks.append({
            "source": md_path.name,
            "title": current_title,
            "content": f"【来源：{md_path.name} | 章节：{current_title}】\n{body}",
        })
    return chunks


# ==================== 内核动作 2：文本转向量 (Embedding) ====================

def embed_texts(texts: list[str], api_key: str, proxy_url: str = "") -> list[list[float]]:
    """
    一次性把多段文本发给 Gemini Embedding 接口，换回对应的浮点数向量列表。
    """
    payload = {
        "requests": [
            {
                "model": EMBEDDING_MODEL,
                "content": {"parts": [{"text": t}]},
            }
            for t in texts
        ]
    }
    req = urllib.request.Request(
        url=BATCH_EMBED_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    def _send(use_proxy: str) -> list[list[float]]:
        handlers = []
        if use_proxy:
            handlers.append(urllib.request.ProxyHandler({"http": use_proxy, "https": use_proxy}))
        opener = urllib.request.build_opener(*handlers)
        with opener.open(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return [item["values"] for item in result["embeddings"]]

    try:
        return _send(proxy_url)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini 接口返回 HTTP {e.code} 错误:\n{err_body}") from e
    except urllib.error.URLError as e:
        # 如果填的本地代理端口根本没开 (WinError 10061 拒绝连接)，自动退回直连试一次（兼容已开 TUN 模式的情况）
        if proxy_url and "10061" in str(e):
            print(f"  [提示] 你在 .env 填的代理端口 ({proxy_url}) 未开启，正在自动尝试 TUN 直连...")
            try:
                return _send("")
            except Exception as direct_err:
                raise RuntimeError(
                    f"代理端口 {proxy_url} 未开启，且直连 Google 超时 ({direct_err})。\n"
                    "-> 原因定位：你的代理软件用的不是 10809 端口！\n"
                    "-> 解决办法：打开你的代理软件界面查看真实的本地端口号（例如 Clash Verge 常为 7897，Clash 常为 7890），\n"
                    "   修改 .env 里的 HTTPS_PROXY 端口号并保存后重试。"
                ) from direct_err
        raise RuntimeError(
            f"网络连接 Google 接口失败 ({e})。\n"
            "-> 解决办法：请打开 .env 检查 HTTPS_PROXY 的端口号是否与你当前运行的代理软件一致（常见如 7897、7890、10809），或开启代理软件的 TUN 模式。"
        ) from e


# ==================== 内核动作 3：余弦相似度 (Cosine Similarity) ====================

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    所有向量数据库（FAISS / Milvus / pgvector）最核心的检索公式就这 5 行：
    计算两个高维向量箭头之间的夹角余弦值，范围 [-1, 1]，越接近 1 代表语义越相近！
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def main():
    print("=" * 68)
    print("  第 1 关：手搓 RAG 向量检索内核（纯 Python 零黑盒解剖实验）")
    print("=" * 68)

    # 1. 加载所有 Markdown 知识文档并按章节切块
    all_chunks: list[dict] = []
    for md_file in sorted(KNOWLEDGE_DIR.glob("*.md")):
        file_chunks = split_markdown_by_heading(md_file)
        all_chunks.extend(file_chunks)

    print(f"\n【步骤 1/3：语义切块完成】共从 3 份文档切出 {len(all_chunks)} 张独立知识卡片。")
    sample = all_chunks[0]
    preview = sample["content"].replace("\n", " ")[:90]
    print(f"  示例卡片 #1 -> {preview}...")

    # 2. 检查 API Key
    env = load_env(ENV_FILE)
    api_key = env.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
    proxy_url = env.get("HTTPS_PROXY") or os.environ.get("HTTPS_PROXY", "")

    if not api_key or "粘贴" in api_key or "your_" in api_key:
        print("\n[等待配置密钥] 还没有检测到你的真实 GEMINI_API_KEY！")
        print(f"请打开文件: {ENV_FILE}")
        print("把 GEMINI_API_KEY= 后面的文字替换成你的 Google AI Studio 密钥并保存，然后再运行一次本脚本。")
        return

    # 3. 批量把知识卡片变成向量
    print(f"\n【步骤 2/3：正在调用 {EMBEDDING_MODEL} 将 {len(all_chunks)} 张卡片转为数学向量...】")
    chunk_texts = [c["content"] for c in all_chunks]
    chunk_vectors = embed_texts(chunk_texts, api_key=api_key, proxy_url=proxy_url)

    dim = len(chunk_vectors[0])
    first_five = [round(x, 5) for x in chunk_vectors[0][:5]]
    print(f"  向量化成功！每张文字卡片都变成了一个 {dim} 维的浮点数坐标：")
    print(f"  卡片 #1 的前 5 个维度数值: {first_five} ...")

    # 4. 用真实海外买家提问做跨语言向量检索实验
    test_queries = (
        [sys.argv[1]]
        if len(sys.argv) > 1
        else [
            "Your price is way too expensive! Give me your lowest price right now.",
            "Hi, do you have brake pads for my 2018 Toyota Corolla?",
        ]
    )

    print("\n【步骤 3/3：跨语言余弦相似度检索实验】")
    query_vectors = embed_texts(test_queries, api_key=api_key, proxy_url=proxy_url)

    for q_text, q_vec in zip(test_queries, query_vectors):
        print("\n" + "-" * 68)
        print(f"海外客户提问: {q_text}")

        # 逐张卡片计算余弦相似度，从高到低排序
        scored = [
            (cosine_similarity(q_vec, c_vec), chunk)
            for chunk, c_vec in zip(all_chunks, chunk_vectors)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        print("最相关的 Top-3 知识卡片（注意看英文提问是如何跨语言命中中文规则的）：")
        for rank, (score, chunk) in enumerate(scored[:3], start=1):
            snippet = chunk["content"].splitlines()[1] if len(chunk["content"].splitlines()) > 1 else ""
            print(f"  [Top {rank}] 相似度={score:.4f} | {chunk['source']} -> 《{chunk['title']}》")
            print(f"          内容摘要: {snippet[:65]}...")

        print(f"  (对比最不相关的末位卡片: 相似度={scored[-1][0]:.4f} | {scored[-1][1]['source']} -> 《{scored[-1][1]['title']}》)")


if __name__ == "__main__":
    main()
