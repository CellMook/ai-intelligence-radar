# 过滤与聚类质量评测报告

- 数据集：`eval/dataset.yaml`（127 篇：114 篇真实快照 + 13 篇构造跨源副本；标注为 114 相关 / 13 不相关）
- 事件组：14 组，其中 14 组为多成员；必须合并的同类对 18 对，禁止合并的困难负例 12 对
- 判定标准：相关 = LLM/智能体领域情报（基础设施、安全、评测、部署、模型发版）；不相关 = 非 LLM 的 ML（视觉、机器人、临床、VR/HCI）、闲聊、纯营销软文（标注人：agent 逐个判定（依据标题与模型生成的中文摘要），待人工复核）
- 生产配置：`MIN_RELEVANCE_SCORE=0.2`、`TITLE_CLUSTER_THRESHOLD=0.78`、`SEMANTIC_AUTO_THRESHOLD=0.98`、`SEMANTIC_REVIEW_THRESHOLD=0.65`
- 嵌入覆盖：127/127 篇有向量（全部命中缓存）

## 1. 关键词过滤（是否值得跟踪）

以「人工判定应跟踪」为正类，`relevance_score >= 阈值` 为预测正类：

| 阈值 | 保留 | 精确率 | 召回率 | F1 | 误留 | 漏掉 |
|---|---|---|---|---|---|---|
| 0.00 | 127 | 0.898 | 1.000 | 0.946 | 13 | 0 |
| 0.10 | 127 | 0.898 | 1.000 | 0.946 | 13 | 0 |
| 0.20 **（生产）** | 127 | 0.898 | 1.000 | 0.946 | 13 | 0 |
| 0.30 | 90 | 0.900 | 0.711 | 0.794 | 9 | 33 |
| 0.40 | 90 | 0.900 | 0.711 | 0.794 | 9 | 33 |
| 0.50 | 68 | 0.971 | 0.579 | 0.725 | 2 | 48 |
| 0.70 | 26 | 0.962 | 0.219 | 0.357 | 1 | 89 |
| 0.90 | 19 | 0.947 | 0.158 | 0.271 | 1 | 96 |
| 1.00 | 13 | 0.923 | 0.105 | 0.189 | 1 | 102 |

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
| 0.80 | 2 | 9 | 7 | 15 | 0 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |
| 0.85 | 2 | 8 | 8 | 16 | 1 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |
| 0.90 | 2 | 6 | 12 | 18 | 3 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |
| 0.95 | 2 | 0 | 21 | 24 | 9 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |
| 0.98 **（生产）** | 2 | 0 | 22 | 24 | 9 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |
| 1.01 | 2 | 0 | 22 | 24 | 9 | 15 | 112 | 0.938 | 0.833 | 0.882 | 1 | 3 |

### 生产配置端到端

- 标题 + 语义合并后：112 簇（语义链接 2 轮），成对精确率 **0.938**、召回率 **0.833**、F1 **0.882**（TP 15 / FP 1 / FN 3）

- 命中的困难负例：0 对
- 其它被合并但未标注的对（1 对，即 FP 里除去困难负例的部分；要么是真误并，要么是标注缺了一条同事件对——两种都要人看一眼）：
  - 📰 California Sues OpenAI Over Hugging Face, O ⇄ California is suing OpenAI over its 'rogue' A
- 已正确合并的同事件对（15 对）：
  - langgraph==1.2.20 ⇄ langgraph==1.2.20
  - langgraph==1.2.20 ⇄ LangGraph 1.2.20 发布：每个 interrupt() 独立 id，新增 s
  - v5.22.0: Mistral Large 4 (Le Chonk) ⇄ Transformers v5.22.0 发布：支持 Mistral Large 4（Le
  - WorkflowArena: Benchmarking Executable Workfl ⇄ WorkflowArena benchmarks executable workflow 
  - MNN-Pocket-0.3B Technical Report ⇄ MNN-Pocket-0.3B：173MB 端侧模型，iPad 上可达 466 token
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
- 漏掉的同事件对（3 对）：
  - v0.33.0 ⇄ vLLM 发布 0.33.0：新增 Reflection 等模型，升级 PyTorch 2
  - v0.33.0 ⇄ vLLM v0.33.0 released with new models and CUD
  - vLLM 发布 0.33.0：新增 Reflection 等模型，升级 PyTorch 2 ⇄ vLLM v0.33.0 released with new models and CUD

## 4. 跨运行事件接续（历史事件 → 当前运行）

- 切分：历史 17 篇 → 17 个事件；当前 21 篇；跨侧必须合并对 16 对
- 跨侧成对精确率 **1.000**、召回率 **0.938**、F1 **0.968**（TP 15 / FP 0 / FN 1）
- 历史链接观测：自动 3 对，模型复核后 11 对，向量检索 sqlite_vec；链接窗口放宽为 3650 天（评测集是固定快照，EVENT_LINK_DAYS 时效窗口只属于生产策略，测的是链接质量本身）

- 跨侧误合并：0 对
- 跨侧漏合并（1 对）：
  - v0.33.0 ⇄ vLLM 发布 0.33.0：新增 Reflection 等模型，升级 PyTorch 2

## 5. 出处可信度分级（确定性规则）

- 标注文章：14 篇（标注人：agent 逐个判定（依据域名、正文外链与转述标记），待人工复核）；规则准确率 **1.000**（14/14）
- 判定标准：primary=官方一手；authoritative=权威媒体；social=社交转述；aggregator=聚合/农场；unknown=未收录域名（保守视为不可溯源）
- 读法：这是规则与人工标注的一致率，不是模型指标；错例通常意味着 `configs/publishers.yaml` 的名单需要补一条，或标注本身需要复核。

| 期望 \ 预测 | primary | authoritative | social | aggregator | unknown |
|---|---|---|---|---|---|
| primary | 5 | 0 | 0 | 0 | 0 |
| authoritative | 0 | 1 | 0 | 0 | 0 |
| social | 0 | 0 | 3 | 0 | 0 |
| aggregator | 0 | 0 | 0 | 4 | 0 |
| unknown | 0 | 0 | 0 | 0 | 1 |

- 错例：0 篇
