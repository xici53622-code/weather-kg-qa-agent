# 气象知识图谱与智能问答系统（真实观测数据版 v2.0）

从 0 构建的端到端气象领域 RAG + Agent 项目：真实站点逐日观测 → 本体库/知识词典 → 词嵌入检索 → RNN 次日天气现象分类 → GCN 天气关联挖掘 → RAG 问答 Agent → HTTP API / MCP 工具服务。

> **真实数据**：`data/raw/weather_raw.csv` 来自公开 GitHub 仓库 [Youcout/weather_prediction](https://github.com/Youcout/weather_prediction) 的 `datasets/weather.csv`，为 2013-01-01 ~ 2017-12-31 北京/上海/重庆 **58 个站点、102,655 条**逐日地面气象观测。清洗后 **102,123 条**用于全部实验。所有统计、模型与评测结果均由该真实数据实跑得出，代码与数据一并打包，可完整复现。

> **关于数据与权重**：为保持仓库轻量，两份大体积 CSV（原始 11 MB / 清洗后 10 MB）与 4 个 `.npz` 模型权重不入库，均由下面第 1–4 步脚本从公开数据源一键下载、清洗与训练生成。完整数据+权重打包见本地 `weather-kg-agent.zip`。

## 一键复现（从零开始）

```bash
cd weather-kg-agent
python scripts/download_dataset.py            # 1. 下载真实观测原始 CSV（已有可跳过）
python scripts/prepare_real_data.py           # 2. 清洗 + 生成 21 篇真实统计文档 + 15 题真实数据评测
python -m src.real_rnn                        # 3. 真实数据 RNN 次日天气现象分类
python -m src.real_gnn                        # 4. 真实数据 GCN 关联挖掘与链接预测
python -m src.real_eval                       # 5. 全量问答评测（50 题知识 + 15 题真实数据）
python demo_mcp.py                            # 6. MCP 真实数据调用演示（保存 JSON-RPC 会话）
WEATHER_LLM_API_KEY=sk-... python scripts/eval_llm.py  # 7. 可选：LLM 增强评测（三口径）
python scripts/generate_report.py             # 8. 由 artifacts/*.json 生成实验报告
python -m pytest                              # 9. 回归测试（6 passed）
```

日常使用：

```bash
python main.py build                          # 知识底座 + 模拟基线 RNN/GNN 指标
python main.py ask "真实观测中上海市的大雾出现率是多少？"
python main.py eval                           # 50 题知识问答评测
python main.py serve --port 8000              # HTTP API（默认 127.0.0.1）
python main.py mcp                            # MCP Server（stdio JSON-RPC）
```

## 真实实验数据（本机实跑，报告见 `artifacts/EXPERIMENT_REPORT.md`）

| 实验 | 指标 | 结果 |
|---|---|---|
| 真实观测清洗 | 原始 / 清洗后 / 站点 / 时间跨度 | 102,655 / 102,123 条 / 58 站 / 2013-01-01 ~ 2017-12-31 |
| 知识底座 | 实体 / 关系 / 文档（36 知识 + 21 真实统计） | 62 / 116 / 57 |
| 词嵌入检索 | 词表 / 维度 | 622 / 32（PPMI + SVD） |
| **RNN 次日天气现象 5 分类**（78,543 训练 / 19,727 测试，按时间切分） | 测试准确率 / Macro-F1 | **0.6363 / 0.5380** |
| └ 基线：多数类 / 持续性（前一天） | 准确率 | 0.3242 / 0.5413（RNN 较持续性 +9.50pp） |
| **GCN 天气关联挖掘**（72 节点 / 169 边，17 条留出测试边） | AUC / Hit@1 / MRR | **0.8558 / 0.5294 / 0.7255** |
| RAG 问答（50 题领域知识，离线） | 检索命中 / 要点覆盖 / 严格准确率 | 0.8800 / 0.9408 / 0.8400 |
| RAG 问答（15 题真实数据，离线） | 检索命中 / 要点覆盖 / 严格准确率 | 1.0000 / 1.0000 / 1.0000 |
| RAG 问答（50 题知识，DeepSeek LLM） | 要点覆盖 / 严格准确率（事实核对） | 0.9539 / 0.8800 |
| RAG 问答（15 题真实数据，DeepSeek LLM） | 要点覆盖 / 严格准确率（事实核对） | 1.0000 / 1.0000 |
| 回归测试 | pytest | 6 passed |

真实挖掘到的典型关联（Cohen's d）：能见度与大雾 **-1.411**（雾日 2,800.72 m vs 非雾日 11,274.12 m）、湿度与大雾 **+1.286**、湿度与降雨 **+1.159**、气压与雷暴 **-0.464**；北京站点霾出现率相对全局提升 **4.238×**（31.79% vs 7.50%）。

## 目录结构

```
data/raw/weather_raw.csv         真实观测原始 CSV（GitHub 下载）
data/real_observations.csv       清洗后 102,123 条逐日观测
data/weather_ontology.json       本体库：62 实体 + 116 三元组
data/weather_corpus.json         36 篇领域知识文档
data/real_corpus.json            21 篇由真实统计生成的可溯源文档
data/eval_questions.json         50 题领域知识评测
data/real_eval_questions.json    15 题真实数据评测（答案由数据计算）
scripts/download_dataset.py      原始数据下载（GitHub Contents API）
scripts/prepare_real_data.py     数据清洗、统计文档与评测题生成
scripts/eval_llm.py              LLM 模式 65 题三口径评测
scripts/generate_report.py       由 artifacts/*.json 生成实验报告
src/real_rnn.py                  真实观测 RNN 次日天气现象分类实验
src/real_gnn.py                  真实观测 GCN 关联挖掘实验
src/real_eval.py                 全量评测与汇总报告
src/real_data_tools.py           MCP/API 真实数据查询、统计、预测工具
src/embeddings.py                词典分词 + PPMI/SVD 词嵌入 + 意图路由检索
src/agent.py                     RAG Agent：检索 / 工具调用 / 上下文管理 / Prompt
src/llm.py                       可插拔 LLM 客户端（OpenAI 兼容）
src/api.py                       HTTP API（FastAPI 可用则自动升级，否则标准库）
mcp_server.py                    MCP Server：7 个工具
demo_mcp.py                      MCP 真实数据调用演示
evaluate.py / main.py            评测与统一 CLI
artifacts/                       全部实验报告、权重、MCP 会话记录
INTERVIEW_PREP.md                面试准备手册（讲解稿、Q&A、简历替换文案、演示脚本）
```

## MCP 工具（7 个）

`weather_search`、`weather_ask`、`kg_stats`、`real_observations_query`、`real_weather_stats`、`real_association_query`、`real_rnn_predict`。

完整会话记录见 `artifacts/mcp_demo_transcript.json`（含 initialize → tools/list → 5 次真实 tools/call）。

## 接入大模型（可选）

离线证据抽取模式不依赖大模型；配置有效 DeepSeek Key 后自动切换为 LLM 生成回答（**不要把密钥写进代码或提交到 Git**）：

```bash
# Windows PowerShell
$env:WEATHER_LLM_API_KEY="sk-你的DeepSeek官方密钥"
$env:WEATHER_LLM_BASE_URL="https://api.deepseek.com/v1"
$env:WEATHER_LLM_MODEL="deepseek-chat"

python main.py ask "清晨大雾是怎么形成的？"
python scripts/eval_llm.py   # LLM 模式 65 题三口径评测
```

已实测：官方 DeepSeek 兼容接口 `https://api.deepseek.com/v1/chat/completions` 可用，请求 `deepseek-chat` 时网关实际路由 `deepseek-flash`。第三方中转网关可通过 `WEATHER_LLM_BASE_URL` / `WEATHER_LLM_MODEL` 覆盖。

## 数据来源与引用

- Youcout/weather_prediction, `datasets/weather.csv`, https://github.com/Youcout/weather_prediction
- 原始观测字段与天气现象编码说明见该仓库 README；本项目仅删除 `999999.0` 缺测哨兵、重复日期站点及核心 4 要素缺测行，未改动任何有效观测值。

## 已知限制

- 数据覆盖北京/上海/重庆 2013–2017，不代表全国或实时天气；
- RNN 以 7 天观测预测次日天气现象，气象本身具有强随机性，63.63% 的准确率显著高于多数类与持续性基线，但不是业务级预报模型；
- 离线模式按检索证据句覆盖答案要点自动评分，不做多步推理；配置有效 LLM Key 后可切换为模型生成；
- `src/rnn_model.py` 与 `src/gnn_model.py` 内的 240 条模拟序列实验仅作为链路自检基线保留，**简历请引用上面的真实数据指标**。
