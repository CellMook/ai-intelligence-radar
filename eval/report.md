# 过滤与聚类质量评测报告

- 数据集：`eval/dataset.yaml`（117 篇：104 篇真实快照 + 13 篇构造跨源副本；标注为 104 相关 / 13 不相关）
- 事件组：14 组，其中 14 组为多成员；必须合并的同类对 18 对，禁止合并的困难负例 12 对
- 判定标准：相关 = LLM/智能体领域情报（基础设施、安全、评测、部署、模型发版）；不相关 = 非 LLM 的 ML（视觉、机器人、临床、VR/HCI）、闲聊、纯营销软文（标注人：agent 逐个判定（依据标题与模型生成的中文摘要），待人工复核）
- 生产配置：`MIN_RELEVANCE_SCORE=0.2`、`TITLE_CLUSTER_THRESHOLD=0.78`、`SEMANTIC_AUTO_THRESHOLD=0.98`、`SEMANTIC_REVIEW_THRESHOLD=0.65`
- 嵌入覆盖：117/117 篇有向量（全部命中缓存）

## 1. 关键词过滤（是否值得跟踪）

以「人工判定应跟踪」为正类，`relevance_score >= 阈值` 为预测正类：

| 阈值 | 保留 | 精确率 | 召回率 | F1 | 误留 | 漏掉 |
|---|---|---|---|---|---|---|
| 0.00 | 117 | 0.889 | 1.000 | 0.941 | 13 | 0 |
| 0.10 | 117 | 0.889 | 1.000 | 0.941 | 13 | 0 |
| 0.20 **（生产）** | 117 | 0.889 | 1.000 | 0.941 | 13 | 0 |
| 0.30 | 83 | 0.892 | 0.712 | 0.791 | 9 | 30 |
| 0.40 | 83 | 0.892 | 0.712 | 0.791 | 9 | 30 |
| 0.50 | 62 | 0.968 | 0.577 | 0.723 | 2 | 44 |
| 0.70 | 26 | 0.962 | 0.240 | 0.385 | 1 | 79 |
| 0.90 | 19 | 0.947 | 0.173 | 0.293 | 1 | 86 |
| 1.00 | 13 | 0.923 | 0.115 | 0.205 | 1 | 92 |

生产阈值 0.2 处的具体错误：

- 漏掉的相关文章：0 篇
- 误留的不相关文章（13 篇）：
  - arxiv:cs.AI ｜ Patching Up Circuit Learning via Parameter Sharing ｜ 得分 0.40
  - hackernews:llm ｜ Building Super (LLM) Soldiers ｜ 得分 0.25
  - arxiv:cs.AI ｜ Clinical predictions using artificial intelligence in neuros ｜ 得分 0.40
  - arxiv:cs.AI ｜ 2D Gum-Net: Unsupervised Dense Elastic Image Registration vi ｜ 得分 0.40
  - hackernews:ai-agent ｜ Ask HN: Do you have daily voice conversations with AI? ｜ 得分 0.25
  - arxiv:cs.AI ｜ $Σ$-LeWM: Learning World Models via S-Information for Robot  ｜ 得分 0.40
  - hackernews:llm ｜ Show HN: Brick Atlas: Explore 1000+ LEGO sets on one zoomabl ｜ 得分 0.25
  - hackernews:ai-agent ｜ Toptal AI – Full-Stack AI Services Company in the World for  ｜ 得分 0.25
  - arxiv:cs.AI ｜ reComposer: Editable Planning for Controllable Image Generat ｜ 得分 0.40
  - arxiv:cs.AI ｜ LogCDM: Interpretable Log Anomaly Detection via Behavioral G ｜ 得分 1.00
  - arxiv:cs.AI ｜ dNaViT: Discrete Codes are General-Purpose Visual Representa ｜ 得分 0.65
  - arxiv:cs.AI ｜ Perceived Agency During Agent-Avatar Control Transitions in  ｜ 得分 0.40
  - arxiv:cs.AI ｜ DeepChronos: Temporal Neuro-Symbolic Reasoning for Multi-Ste ｜ 得分 0.40

## 2. 事件聚类 · 标题通道（阈值扫描）

成对判定：同一事件组内的两篇文章必须落在同一簇（正类 = 18 对），其余全部为负类（含相邻版本困难负例）。

| 标题阈值 | 精确率 | 召回率 | F1 | 误合并对 | 漏合并对 |
|---|---|---|---|---|---|
| 0.60 | 0.875 | 0.389 | 0.538 | 1 | 11 |
| 0.65 | 1.000 | 0.333 | 0.500 | 0 | 12 |
| 0.70 | 1.000 | 0.333 | 0.500 | 0 | 12 |
| 0.75 | 1.000 | 0.333 | 0.500 | 0 | 12 |
| 0.78 **（生产）** | 1.000 | 0.333 | 0.500 | 0 | 12 |
| 0.80 | 1.000 | 0.333 | 0.500 | 0 | 12 |
| 0.85 | 1.000 | 0.222 | 0.364 | 0 | 14 |
| 0.90 | 1.000 | 0.167 | 0.286 | 0 | 15 |
| 0.95 | 1.000 | 0.167 | 0.286 | 0 | 15 |

读法：标题通道的误合并几乎全部来自**相邻版本 / 兄弟包**（标题只差版本号），调高阈值只能少合并几对，却会同时丢掉跨源改写副本的合并——不是同一个文本表面问题。

## 3. 事件聚类 · 语义通道（自动阈值扫描）

下表含复核带 `[0.65, auto)` 的真实模型判定（本地 Qwen，每轮一次批量判定）。

| 自动阈值 | 链接轮数 | 自动链接 | 首轮复核带 | 询问模型 | 模型判定链接 | 模型否决 | 簇数 | 精确率 | 召回率 | F1 | 误合并对 | 漏合并对 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.80 | 2 | 17 | 7 | 16 | 0 | 16 | 94 | 0.486 | 1.000 | 0.655 | 19 | 0 |
| 0.85 | 2 | 17 | 7 | 16 | 0 | 16 | 94 | 0.486 | 1.000 | 0.655 | 19 | 0 |
| 0.90 | 2 | 12 | 11 | 21 | 2 | 19 | 97 | 0.692 | 1.000 | 0.818 | 8 | 0 |
| 0.95 | 2 | 2 | 20 | 33 | 8 | 25 | 101 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.98 **（生产）** | 2 | 0 | 21 | 35 | 10 | 25 | 101 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 1.01 | 2 | 0 | 21 | 35 | 10 | 25 | 101 | 1.000 | 1.000 | 1.000 | 0 | 0 |

### 生产配置端到端

- 标题 + 语义合并后：101 簇（语义链接 2 轮），成对精确率 **1.000**、召回率 **1.000**、F1 **1.000**（TP 18 / FP 0 / FN 0）

- 命中的困难负例：0 对
- 已正确合并的同事件对（18 对）：
  - langgraph==1.2.20 ⇄ langgraph==1.2.20
  - langgraph==1.2.20 ⇄ LangGraph 1.2.20 发布：每个 interrupt() 独立 id，新增 s
  - v5.22.0: Mistral Large 4 (Le Chonk) ⇄ Transformers v5.22.0 发布：支持 Mistral Large 4（Le
  - WorkflowArena: Benchmarking Executable Workfl ⇄ WorkflowArena benchmarks executable workflow 
  - MNN-Pocket-0.3B Technical Report ⇄ MNN-Pocket-0.3B：173MB 端侧模型，iPad 上可达 466 token
  - v0.33.0 ⇄ vLLM 发布 0.33.0：新增 Reflection 等模型，升级 PyTorch 2
  - v0.33.0 ⇄ vLLM v0.33.0 released with new models and CUD
  - langgraph-sdk==0.4.14 ⇄ langgraph-sdk==0.4.14
  - Show HN: Pizza Bot – An inbox for AI agents t ⇄ Pizza Bot gives background AI agents an inbox
  - Show HN: Vigilator – human-in-the-loop layer  ⇄ Vigilator：给 AI 智能体加上人工审批与中断层
  - Show HN: HarnessRouter: Unified interface for ⇄ HarnessRouter: one API for Codex, Claude Code
  - Say Shibboleth: Fingerprinting the LLMs and H ⇄ Say Shibboleth：从遥测指纹识别智能体攻击背后的 LLM 与 harness
  - langgraph-cli==0.4.42 ⇄ langgraph-cli==0.4.42
  - langgraph==1.2.20 ⇄ LangGraph 1.2.20 发布：每个 interrupt() 独立 id，新增 s
  - FlashStates proposes hybrid state management  ⇄ FlashStates Unlocking Flexible Hybrid State M
  - Sectr raises a serverless backend for AI agen ⇄ Show HN: Sectr – Serverless backend platform 
  - 检测影子 AI：企业终端上未授权的 LLM 智能体 ⇄ Detecting Shadow AI: Unsanctioned LLM Agents 
  - vLLM 发布 0.33.0：新增 Reflection 等模型，升级 PyTorch 2 ⇄ vLLM v0.33.0 released with new models and CUD
- 漏掉的同事件对：0 对

## 4. 跨运行事件接续（历史事件 → 当前运行）

- 切分：历史 17 篇 → 17 个事件；当前 21 篇；跨侧必须合并对 16 对
- 跨侧成对精确率 **1.000**、召回率 **1.000**、F1 **1.000**（TP 16 / FP 0 / FN 0）
- 历史链接观测：自动 3 对，模型复核后 11 对，向量检索 sqlite_vec；链接窗口放宽为 3650 天（评测集是固定快照，EVENT_LINK_DAYS 时效窗口只属于生产策略，测的是链接质量本身）

- 跨侧误合并：0 对
- 跨侧漏合并：0 对
