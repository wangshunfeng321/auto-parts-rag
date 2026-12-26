# 跨境汽配销售 AI 助手（Hybrid RAG + pgvector + Docker CI/CD 生产版）

面向跨境汽配外贸销售场景的 **混合检索增强生成（Hybrid RAG）与原生 Tool-Calling Agent** 云端系统。  
针对传统纯向量检索（Naive RAG）在汽配领域容易出现的**“车型年份近似误匹配、库存价格幻觉、过度承诺风险”**痛点，采用 **PostgreSQL 结构化零件查表 + `pgvector` HNSW 语义向量检索** 同库协同架构，并通过 Docker Compose 与 GitHub Actions CI/CD 部署于 Google Cloud。

## 核心工程架构与技术亮点

1. **零黑盒原生 RAG 与 MRL 弹性向量索引（`db_init_and_ingest.py`）**
   - 按 Markdown 业务章节进行语义完整切块（Semantic Heading Chunking），避免固定字数硬切破坏“问题-话术”上下文；
   - 采用 `gemini-embedding-001` 的 **Matryoshka 弹性维度裁剪（768 维 + L2 归一化）**，区分 `RETRIEVAL_DOCUMENT` 与 `RETRIEVAL_QUERY` 非对称编码，向量存储开销降低 75%，并在 PostgreSQL `pgvector` 上构建 **HNSW（`vector_cosine_ops`）** 近似最近邻索引；
   - 基于 `SHA-256` 内容指纹实现**增量幂等向量入库**，未变更文档 0 API 消耗秒级启动。

2. **同库混合检索 + 原生 Agent 工具调用（`agent_engine.py`）**
   - **精确数据走 SQL（`query_parts_catalog`）**：精确查询 SKU、原厂 OE 零件号、适配品牌车型年份区间、库存、MOQ 及 10/100/500 件阶梯 FOB 批发价；
   - **话术与合规边界走向量（`search_sales_playbook`）**：通过 `pgvector` 余弦距离（`<=>`）跨语言召回 FAQ、销售防幻觉规则与英文沟通模板；
   - **白盒内核透视工作台（`static/index.html`）**：前端实时可视化展示每一轮 SQL 零件命中详情、向量卡片余弦相似度得分与四段式双语回复。

3. **容器化编排与防幻觉 CI/CD 流水线（`Dockerfile` / `docker-compose.yml` / `eval_tests.py`）**
   - 使用 Docker Compose 编排 `pgvector:pg16`（带持久化数据卷与 `healthcheck`）和 FastAPI 应用容器；
   - GitHub Actions 在每次 `git push` 时自动运行切块内核测试与**防幻觉红线违规词拦截评测（`eval_tests.py`）**，通过后经 SSH 自动滚动更新 Google Cloud 容器并执行在线端到端冒烟验收。

## 快速启动（Docker Compose 一键部署）

```bash
cp .env.example .env
# 编辑 .env 填入 GEMINI_API_KEY 与 DEEPSEEK_API_KEY
docker compose up -d --build
```
