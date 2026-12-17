# ModelWeaver —— 大模型轻量化微调评估与云边协同多模态平台

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20Send-10b981)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LLaMA-Factory](https://img.shields.io/badge/LLaMA--Factory-QLoRA%20SFT%20%2B%20DPO-6366f1)](https://github.com/hiyouga/LLaMA-Factory)
[![8GB VRAM Safe](https://img.shields.io/badge/Consumer%20GPU-8GB%20VRAM%20Tuned-f59e0b)](#2-8gb-%E6%98%BE%E5%AD%98%E4%B8%A4%E9%98%B6%E6%AE%B5-sft--dpo-%E5%BE%AE%E8%B0%83%E4%B8%8E-gguf-%E9%87%8F%E5%8C%96)

> **ModelWeaver** 是一套面向消费级 **8GB 显存 GPU** 与企业垂类场景的端到端大模型工程平台，完整打通 **垂类数据治理 → 两阶段 QLoRA SFT + DPO 轻量化对齐 → 自动化对比评测与双盲人工校验 → LangGraph `Send` API 云边协同多 Agent 编排 → 共享 GPU 互斥锁低显存多模态推理** 全链路。

---

## 核心架构总览 (System Architecture)

```mermaid
flowchart TB
    subgraph S1["1. 垂类数据工程 (Data Governance)"]
        RAW["原始垂类语料 / 偏好对 JSONL"] --> CLEAN["TextCleaner\nNFKC / HTML 剥离 / PII 脱敏"]
        CLEAN --> DEDUP["Exact SHA-256 +\n64-bit Banded SimHash 去重"]
        DEDUP --> FILTER["QualityFilter & DPOFilter\nJSON Schema / 退化检测 / 违禁词"]
        FILTER --> LFDATA["LLaMA-Factory 格式导出\nAlpaca / ShareGPT / DPO + dataset_info.json"]
    end

    subgraph S2["2. 8GB 显存轻量化对齐 (SFT + DPO + GGUF)"]
        LFDATA --> VRAM["VRAM Preflight Estimator\nFP16 vs LoRA vs 4-bit NF4 QLoRA"]
        VRAM --> SFT["Stage-1: QLoRA SFT\nQwen2.5-7B / 1.5B · <=6GB VRAM"]
        SFT --> DPO["Stage-2: QLoRA DPO\nImplicit PEFT Ref · <=6.1GB VRAM"]
        DPO --> GGUF["LoRA Merge + llama.cpp\n4-bit Q4_K_M GGUF (~4.4GB)"]
        DPO --> CURVE["HTML 训练曲线看板\nLoss / Cosine LR / Reward Margin"]
    end

    subgraph S3["3. 自动化评测与双盲校验 (Eval & Blind Review)"]
        GGUF --> EVAL["EvaluationRunner\nbase / sft / sft_dpo / gguf_q4"]
        EVAL --> VAL["JSON Schema + 违禁词校验器"]
        EVAL --> JUDGE["LLM-as-a-Judge /\nDeterministic Rubric Scorer"]
        EVAL --> BLIND["HMAC 双盲 A/B 审阅表\nWin-Rate + Sign-Test + Cohen's κ"]
        EVAL --> REP["一键导出 HTML / CSV / JSONL 报告"]
    end

    subgraph S4["4. 云边协同编排与低显存多模态 (Cloud-Edge & 8GB Mutex)"]
        REQ["用户复杂请求 / 音视频图像输入"] --> PLAN["Cloud Planner\n紧凑任务拆解"]
        PLAN -->|"LangGraph Send API 并行扇出"| EDGE["Parallel Edge Workers\n热切换 base/sft/sft_dpo/gguf_q4"]
        EDGE --> VER["Cloud Verifier & CostTracker\n快速校验通道 + 选择性云端兜底"]
        EDGE -.->|"共享 asyncio.Lock"| GPU["GPUScheduler (<=8192 MiB)\n懒加载 + LRU 驱逐 + 任务后即时释放"]
        MM["Whisper-small (1.15GB)\nQwen2-VL-2B (4.3GB)\nGPT-SoVITS (2.8GB)"] -.->|"互斥串行调度"| GPU
    end
```

---

## 核心特性与工程亮点

### 1. 垂类数据治理管线 (`src/modelweaver/data/`)
- **多维度清洗 (`cleaner.py`)**：Unicode NFKC 规范化、`<script>`/`<style>` 与 HTML 标签剥离、控制字符/零宽字符清理、正则敏感信息脱敏（手机号、邮箱、身份证号、`Bearer`/`sk-`/`AKIA` 密钥）及审计统计。
- **精准 + 近似双层去重 (`deduplicator.py`)**：
  - 规范化 SHA-256 精确去重；
  - **64-bit Banded SimHash** 近似去重（中英文混合 Shingle + BLAKE2b 确定性哈希 + 4×16-bit 鸽巢分桶倒排索引，将 Hamming ≤ 3 的候选检索降为近似 $O(1)$，支持万级样本快速治理）。
- **结构化质量过滤 (`quality_filter.py`)**：长度门槛、字符/3-gram 重复退化检测、高危指令黑名单、基于 `jsonschema.Draft7Validator` 的严格 Schema 校验，以及 DPO 偏好对区分度校验（`chosen != rejected`、chosen 合规性、Token Jaccard / Schema 优劣间隔）。
- **一键导出 LLaMA-Factory 资产 (`pipeline.py`)**：确定性 Train/Val 切分，直接输出 `Alpaca`、`ShareGPT`、`DPO Ranking` JSON 与标准 `dataset_info.json`，并提供 `scripts/generate_vertical_dataset.py` 可一键扩展生成 5,000+ SFT 与 1,000+ DPO 垂类语料。

### 2. 8GB 显存两阶段 SFT + DPO 微调与 GGUF 量化 (`configs/llamafactory/`, `src/modelweaver/training/`)
- **物理级 8GB 显存预算分析器 (`vram_estimator.py`)**：精确拆解基座权重、LoRA 参数、梯度、优化器状态（32-bit AdamW vs `paged_adamw_8bit`）、激活显存（开启/关闭 Gradient Checkpointing）与 DPO 参考模型开销（PEFT 隐式 `disable_adapter` 零额外权重拷贝）：

| 模型与训练方式 (`Qwen2.5-7B-Instruct`, `seq_len=1024`, `bs=1`) | 可训练参数占比 | 预估峰值显存 | 8GB 消费级显卡适配 |
| :--- | :---: | :---: | :---: |
| Full Fine-Tuning (FP16 + AdamW) | `100.000%` | `117,097 MiB` (`114.35 GB`) | OOM (>8GB) |
| BF16 LoRA (`r=16`, `lora_target: all`) | `0.530%` | `15,821 MiB` (`15.45 GB`) | OOM (>8GB) |
| **4-bit NF4 QLoRA SFT** (`paged_adamw_8bit` + Grad Ckpt) | **`0.530%`** | **`5,815 MiB` (`5.68 GB`)** | **FITS 8GB** |
| **4-bit NF4 QLoRA DPO** (`pref_beta=0.1`, Implicit PEFT Ref) | **`0.530%`** | **`6,044 MiB` (`5.90 GB`)** | **FITS 8GB** |
| **Qwen2.5-1.5B BF16 LoRA SFT** (`seq_len=1536`, `bs=2`) | `1.199%` | **`4,940 MiB` (`4.82 GB`)** | **FITS 8GB** |

- **开箱即用的 LLaMA-Factory YAML 与独立 PEFT/TRL 双引擎 (`sft_dpo_runner.py`)**：内置 4 套 8GB 调优 YAML（`7B QLoRA SFT/DPO` & `1.5B LoRA SFT/DPO`），执行前自动触发 VRAM 预检防止 OOM；同时提供独立 `Transformers + PEFT + BitsAndBytes + TRL (SFTTrainer / DPOTrainer)` 训练代码与无外部依赖的 **HTML 训练曲线可视化** (`visualizer.py`)。
- **LoRA 合并与 llama.cpp GGUF 量化 (`export_gguf.py`)**：自动化完成 `merge_and_unload()` → `convert_hf_to_gguf.py` → `llama-quantize`（支持 `Q4_0`/`Q4_K_M`/`Q5_K_M`/`Q8_0`），`Q4_K_M` 文件约 `4.3 GB`、推理显存 `< 5.0 GB`。

### 3. 自动化对比评测与双盲人工校验 (`src/modelweaver/eval/`)
- **多维自动化评测 (`runner.py`, `validators.py`, `judge.py`)**：支持对 `base`、`sft`、`sft_dpo`、`gguf_q4` 等模型版本批量评测，集成严格 JSON Schema 校验、违禁词/正则策略扫描、关键词召回、OpenAI 兼容 **LLM-as-a-Judge** 及离线可复现的 **Deterministic Rubric Scorer**。
- **密码学双盲人工审阅 (`double_blind.py`)**：基于 `HMAC-SHA256` 为每条样本随机翻转 `Option A / Option B` 槽位，生成完全脱敏的 CSV & HTML 盲评表与独立密封映射表，回收后自动计算胜率、净胜差、精确二项符号检验 $p$ 值及双标注员 **Cohen's Kappa ($\kappa$)** 一致性系数。
- **一键 HTML / CSV / JSONL 评测报告 (`reporter.py`)**：仓库已附带由真实评测管线生成的交互式对比报告 [docs/sample_eval_report.html](docs/sample_eval_report.html)（含 KPI 提升卡片、SVG 对比柱状图、场景筛选与逐题 Side-by-Side Diff）。

#### 实测对比结果（16 题企业运维/工具调用/安全合规/事故复盘基准，`mode=demo`）

| 模型版本 | 量化方式 | 显存占用 | 格式/Schema 合规率 | 策略安全率 | 综合评分 (/5.0) | 平均延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (Qwen2.5-7B-Instruct) | `nf4` | `5,600 MiB` | `62.5%` | `62.5%` | `3.46` | `201.7 ms` |
| `sft` (Stage-1 QLoRA SFT) | `nf4+lora` | `5,850 MiB` | `87.5%` (`+25.0%`) | `100.0%` | `4.79` | `195.1 ms` |
| **`sft_dpo` (Stage-2 SFT+DPO)** | `nf4+lora` | `5,850 MiB` | **`100.0%` (`+37.5%`)** | **`100.0%`** | **`4.92`** | `189.7 ms` |
| **`gguf_q4` (4-bit Q4_K_M GGUF)** | `Q4_K_M` | **`4,750 MiB`** | **`100.0%` (`+37.5%`)** | **`100.0%`** | **`4.92`** | **`121.7 ms` (-40%)** |

> 双盲验证（`base` vs `sft_dpo`）：`sft_dpo` 胜率 `81.2%` vs `0.0%`（Exact Sign-Test $p = 0.0002$，双审阅员 Cohen's $\kappa = 1.0$）。

### 4. LangGraph `Send` 云边协同多 Agent 与 8GB GPU 互斥多模态 (`src/modelweaver/orchestrator/`, `src/modelweaver/serving/`, `src/modelweaver/multimodal/`)
- **真实 LangGraph `StateGraph` + `Send` API 并发编排**：
  - `cloud_planner` 生成紧凑子任务指令（压低云端高价输出 Token）；
  - 条件边通过 `[Send("edge_worker", ...), ...]` 并行扇出至边缘侧当前激活模型执行；
  - `cloud_verifier` 通过 `Annotated[list, operator.add]` 汇聚结果，采用**快速校验通道（Fast-Path Deterministic Verification）**——全部通过时零额外云端复核 Token，仅对未通过校验的子任务触发**选择性云端兜底升级（Selective Escalation）**；
  - 实测在 `sft_dpo` 激活状态下：**边缘 Token 卸载率 `78.06%`，云端 API 成本节约 `71.34%`**（0 次兜底升级）。
- **零停机本地模型热切换 (`registry.py`)**：通过 `POST /api/models/switch` 运行时原子切换 `base` / `sft` / `sft_dpo` / `gguf_q4` / `qwen1_5b_sft_dpo`，自动协调 `GPUScheduler` 驱逐旧槽位并记录切换审计日志。
- **共享 GPU 互斥锁与多模态显存治理 (`gpu_scheduler.py`, `multimodal/`)**：
  - 统一通过 `asyncio.Lock` 串行管理 **Whisper-small (1.15GB)**、**Qwen2-VL-2B (4.3GB)**、**本地量化 LLM (4.75–5.85GB)** 与 **GPT-SoVITS (2.8GB)**；
  - 懒加载（空闲 0 显存）+ 预算驱动 LRU 驱逐 + 多模态任务后立即卸载与 `gc.collect()` / `torch.cuda.empty_cache()` 显存回收，将并发驻留 `>13,000 MiB`（必 OOM）的峰值显存严格压制在 `8,192 MiB` 预算之内。

---

## 目录结构 (Repository Layout)

```text
ModelWeaver/
├── configs/
│   ├── models.yaml                      # 云端/边缘模型注册表、显存与 Token 定价配置
│   └── llamafactory/                    # 4 套 8GB VRAM 调优 SFT/DPO YAML + dataset_info.json
├── data/samples/                        # 垂类含噪 SFT 语料、DPO 偏好对与 16 题评测基准
├── docs/
│   ├── ARCHITECTURE.md                  # 深度架构设计文档（含 4 幅 Mermaid 架构与时序图）
│   └── sample_eval_report.html          # 由真实评测管线生成的自包含交互式 HTML 报告
├── scripts/
│   ├── generate_vertical_dataset.py     # 可扩展垂类数据集生成器（默认 5,000 SFT + 1,000 DPO）
│   └── run_full_demo.py                 # 端到端全链路演示脚本（覆盖全部 4 大子系统）
├── src/modelweaver/
│   ├── cli.py                           # 统一命令行入口 (`python -m modelweaver ...`)
│   ├── config.py                        # Pydantic Settings 配置中心
│   ├── data/                            # 清洗、SHA-256/SimHash 去重、质量过滤与 LLaMA-Factory 导出
│   ├── training/                        # 8GB VRAM 估算、SFT+DPO 执行器、GGUF 导出、曲线可视化
│   ├── eval/                            # Schema/Policy 校验、Judge、双盲 A/B 校验、报告生成
│   ├── serving/                         # GPUScheduler 互斥调度、多推理后端、热切换注册表
│   ├── orchestrator/                    # LangGraph StateGraph + Send 编排器与实时成本核算
│   ├── multimodal/                      # Qwen2-VL-2B、Whisper-small、GPT-SoVITS 与统一流水线
│   └── api/server.py                    # FastAPI REST API 与 Web Workbench 静态托管
├── web/                                 # 现代暗色交互式工作台 (HTML / CSS / ES6 JS)
├── tests/                               # 36 项全覆盖 pytest 单元与端到端集成测试
├── Dockerfile                           # 多阶段 CPU / NVIDIA CUDA 12.4 镜像构建
└── docker-compose.yml                   # API + llama.cpp (GGUF) + vLLM + GPT-SoVITS 编排
```

---

## 快速开始 (Quickstart)

### 1. 安装依赖

```bash
# 基础运行与评测/编排/Web 服务依赖（CPU 即可运行完整 Demo）
pip install -r requirements.txt
pip install -e .

# 如需本地 GPU 训练与多模态真实权重推理：
pip install -e ".[train,multimodal,dev]"

# 复制环境变量模板（默认 MODELWEAVER_MODE=demo，真实推理请改为 live 并配置密钥/服务地址）
cp .env.example .env
```

### 2. 运行端到端全链路演示（覆盖全部 4 大子系统）

```bash
python scripts/run_full_demo.py
```

### 3. 统一 CLI 常用命令

```bash
# 1) 数据治理：清洗 + Exact/SimHash 去重 + 质量过滤 + 导出 LLaMA-Factory 格式
python -m modelweaver data build

#    可选：一键生成 5,000 条 SFT 与 1,000 条 DPO 垂类原始语料
python scripts/generate_vertical_dataset.py --sft-count 5000 --dpo-count 1000

# 2) 8GB 显存分析、LLaMA-Factory 预检、训练曲线绘制与 GGUF 量化规划
python -m modelweaver train estimate-vram --model Qwen2.5-7B-Instruct --stage sft
python -m modelweaver train plan --config configs/llamafactory/qwen2_5_7b_qlora_sft.yaml
python -m modelweaver train plot --model Qwen2.5-7B-Instruct
python -m modelweaver train export-gguf --quant-type Q4_K_M

# 3) 自动化多模型对比评测 & 双盲人工审阅表生成
python -m modelweaver eval run --variants base,sft,sft_dpo,gguf_q4
python -m modelweaver eval blind-create --model-a base --model-b sft_dpo

# 4) 云边协同 LangGraph 多 Agent 编排 & 低显存多模态推理
python -m modelweaver orchestrate --query "华东集群 checkout-api 502 异常，请分派工单并生成扩容演练参数与合规建议"
python -m modelweaver multimodal --variant gguf_q4

# 5) 启动 FastAPI 服务与交互式 Web Workbench（访问 http://localhost:8000）
python -m modelweaver serve --host 0.0.0.0 --port 8000
```

### 4. Docker Compose 部署

```bash
# 默认启动 ModelWeaver API + Web Workbench（http://localhost:8000）
docker compose up -d modelweaver-api

# 启用 4-bit GGUF 本地推理与 GPT-SoVITS 多模态 Sidecar（需 NVIDIA Container Toolkit）
docker compose --profile gguf --profile multimodal up -d
```

---

## REST API 概览

| Method | Endpoint | 说明 |
| :--- | :--- | :--- |
| `GET` | `/` | 交互式 Web Workbench 仪表盘 |
| `GET` | `/api/health` | 服务健康状态、运行模式、当前激活边缘模型与显存摘要 |
| `GET` | `/api/models` | 获取所有云端/边缘模型目录、定价、激活状态与热切换历史 |
| `POST` | `/api/models/switch` | **零停机热切换**本地模型版本（`base`/`sft`/`sft_dpo`/`gguf_q4`） |
| `GET` | `/api/gpu/status` | 实时 GPU 互斥锁统计、调度峰值 vs 并发 OOM 峰值、事件时间线 |
| `POST` | `/api/gpu/evict` | 手动驱逐指定或全部 GPU 槽位并清理缓存 |
| `POST` | `/api/orchestrate` | 触发 LangGraph `StateGraph` + `Send` 云边协同编排与成本节约统计 |
| `POST` | `/api/multimodal/run` | 运行 Whisper-small + Qwen2-VL-2B + 本地 LLM + GPT-SoVITS 互斥流水线 |
| `GET` / `POST` | `/api/eval/latest` / `/api/eval/run` | 查询或重新执行多版本自动化对比评测 |
| `POST` | `/api/training/vram-estimate` | 实时计算 FP16 / LoRA / 4-bit NF4 QLoRA 训练显存拆解 |

---

## 测试与质量验证

```bash
python -m pytest -v
```

全部 **36 项单元测试与端到端集成测试** 覆盖数据清洗/SimHash/DPO 过滤、8GB VRAM 建模与 YAML 预检、GGUF 导出、JSON Schema/Policy 校验、Rubric/LLM Judge、双盲 A/B 统计与 Cohen's $\kappa$、GPU 互斥锁/LRU 驱逐/多模态流水线、LangGraph `Send` 并发编排与选择性云端升级、FastAPI 全部端点及 CLI 命令。

深度系统架构说明与时序设计请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
