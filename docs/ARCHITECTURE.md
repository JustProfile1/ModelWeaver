# ModelWeaver Architecture & Engineering Design

本文档详细阐述 **ModelWeaver** 在 **8GB 消费级显存约束** 与 **企业云边协同降本增效** 两大核心目标下的系统架构、关键算法权衡与运行时生命周期设计。

---

## 1. 两阶段轻量化对齐与量化交付管线 (SFT + DPO → GGUF)

在 8GB 显存显卡（如 RTX 4060 / 3070 Laptop）上微调 7B 模型的核心瓶颈并非算力，而是**权重、优化器状态与反向传播激活显存的三重叠加**。ModelWeaver 采用严格的两阶段轻量化对齐流程：

```mermaid
flowchart LR
    A["Raw Enterprise Logs\n& Compliance Docs"] --> B["DataPipeline\nNFKC + PII Scrub +\nSHA-256 + 64-bit SimHash"]
    B --> C1["SFT Alpaca/ShareGPT\n(Strict JSON + Domain QA)"]
    B --> C2["DPO Ranking Pairs\n(Chosen vs Rejected)"]

    C1 --> D["Stage-1: 4-bit NF4 QLoRA SFT\nbase: Qwen2.5-7B-Instruct\nlora_target: all (r=16, alpha=32)\noptim: paged_adamw_8bit\nPeak VRAM ~ 5.68 GB"]
    D --> E["Stage-1 Adapter\n(High Schema Adherence)"]

    C2 --> F["Stage-2: 4-bit NF4 QLoRA DPO\nInit from Stage-1 Adapter\nImplicit PEFT Ref (disable_adapter)\npref_beta=0.1, lr=5e-6\nPeak VRAM ~ 5.90 GB"]
    E --> F
    F --> G["Stage-2 Aligned Adapter\n(Schema + Conciseness + Policy Safety)"]

    G --> H["PEFT merge_and_unload()\n+ llama.cpp convert_hf_to_gguf\n+ llama-quantize Q4_K_M"]
    H --> I["4-bit GGUF Artifact\n~4.30 GB Disk / ~4.75 GB VRAM"]
```

### 关键工程权衡 (Engineering Trade-offs)
1. **为什么选择两阶段 SFT → DPO，而不是单阶段 SFT？**
   - Stage-1 SFT 通过最大似然估计教会小模型垂类知识与 JSON Schema 骨架，但在边界场景下仍易出现冗余寒暄、字段越界或安全策略妥协。
   - Stage-2 DPO 以更小学习率（`5e-6` vs `1.5e-4`）配合 `pref_beta=0.1` 显式拉大 `chosen` 与 `rejected` 隐式奖励间隔，有效抑制违禁指令输出与格式漂移。
   - **关键显存优化**：借助 PEFT 隐式参考模型机制（前向关闭 LoRA adapter 即得参考模型 $\pi_{\text{ref}}$），彻底省去第二份 7B 基座权重拷贝，使 DPO 阶段同样稳定运行在 6GB 左右。
2. **为什么使用 4×16-bit 分桶 SimHash 做近似去重？**
   - 直接两两比对 $N$ 条样本的 Hamming 距离复杂度为 $O(N^2)$。
   - 当 Hamming 阈值 $k \le 3$ 时，将 64-bit 指纹均分为 4 段 16-bit Band，根据**鸽巢原理（Pigeonhole Principle）**，任何距离 $\le 3$ 的近似重复样本必定在至少一个 Band 上完全相等。通过倒排索引仅校验命中桶内候选，使万级语料去重耗时保持在毫秒至秒级。

---

## 2. LangGraph `StateGraph` + `Send` API 云边协同拓扑

为解决纯云端调用成本高、纯边缘小模型复杂规划弱的矛盾，ModelWeaver 在 `src/modelweaver/orchestrator/graph.py` 中基于真实的 **LangGraph `StateGraph` + `Send` API** 实现了分层协同拓扑：

```mermaid
flowchart TD
    START(("START")) --> PLAN["cloud_planner\n(Cloud Frontier LLM)\n输出紧凑子任务指令 JSON"]
    PLAN -->|"Conditional Edge:\n[Send('edge_worker', sub_i) ...]"| W1["edge_worker #1\n(ticket_triage)\nActive Edge Model · $0 API"]
    PLAN -->|"Send()"| W2["edge_worker #2\n(api_tool_call)\nActive Edge Model · $0 API"]
    PLAN -->|"Send()"| W3["edge_worker #3\n(compliance_qa)\nActive Edge Model · $0 API"]

    W1 -->|"Annotated[list, operator.add] Fan-In"| VER["cloud_verifier\n1) 确定性 JSON Schema + Policy 核验"]
    W2 --> VER
    W3 --> VER

    VER -->|"All Passed (Fast Path)\n0 Extra Cloud Tokens"| COST["CostTracker 汇总\n边缘卸载 ~78% · 成本节约 ~71%"]
    VER -->|"Subtask Failed\n(Selective Escalation)"| ESC["仅对失败子任务触发\nCloud Fallback 重算与复核"]
    ESC --> COST
    COST --> FINISH(("END"))
```

### 成本控制机制剖析
1. **紧凑规划指令 + 本地 Prompt 展开**：`cloud_planner` 仅返回极短的结构化任务指令（`subtask_id`, `kind`, `title`），而冗长的 JSON Schema 约束与领域 System Prompt 全部在边缘侧本地拼接展开，极大压缩昂贵的云端输出 Token（云端输出单价通常为输入的 4 倍）。
2. **快速确定性校验通道（Fast-Path Verification）**：当边缘微调模型（如 `sft_dpo` 或 `gguf_q4`）输出的全部子任务均通过 `Draft7Validator` 与违禁词规则扫描时，`cloud_verifier` 跳过冗余云端复核 LLM 调用；而当切换到未对齐的 `base` 模型导致部分子任务格式失败时，系统自动仅对失败子任务触发 **Selective Escalation**，兼顾 100% 交付可靠性与最小云端开销。
3. **零停机模型热切换**：`ModelRegistry` 维护原子 `asyncio.Lock` 保护的 `active_local_variant` 指针，并联动 `GPUScheduler` 驱逐旧本地槽位；调用 `POST /api/models/switch` 后下一条 LangGraph 请求立即生效，无需重启服务。

---

## 3. 8GB 显存 GPU 互斥调度与多模态生命周期 (OOM 防护)

若在 8GB 显卡上同时常驻 Whisper-small (`1,150 MiB`)、Qwen2-VL-2B (`4,300 MiB`)、本地 LLM (`4,750–5,850 MiB`) 与 GPT-SoVITS (`2,800 MiB`)，总显存需求高达 **13,000–14,100 MiB**，必然触发 `CUDA out of memory`。

`GPUScheduler` (`src/modelweaver/serving/gpu_scheduler.py`) 通过 **全局共享 `asyncio.Lock` 互斥锁 + 懒加载 + 预算驱逐 + 任务后即时释放** 将峰值显存严格锁定在 `<= 8,192 MiB`：

```mermaid
sequenceDiagram
    autonumber
    participant Client as MultimodalPipeline
    participant Sched as GPUScheduler (8192 MiB Lock)
    participant ASR as Whisper-small (1150 MiB)
    participant VL as Qwen2-VL-2B (4300 MiB)
    participant LLM as Local LLM (4750-5850 MiB)
    participant TTS as GPT-SoVITS (2800 MiB)

    Client->>Sched: run_exclusive("mm:whisper_small", evict_after=True)
    Sched->>ASR: Lazy Load (+1150 MiB, cur=1150)
    ASR-->>Sched: Transcript
    Sched->>ASR: Immediate Evict + gc.collect() + cuda.empty_cache() (cur=0)

    Client->>Sched: run_exclusive("mm:qwen2_vl_2b", evict_after=True)
    Sched->>VL: Lazy Load (+4300 MiB, cur=4300)
    VL-->>Sched: Visual Anomaly Extraction
    Sched->>VL: Immediate Evict + CUDA Cache Clear (cur=0)

    Client->>Sched: run_exclusive("llm:active_variant", evict_after=False)
    Sched->>LLM: Lazy Load (+5850 MiB, cur=5850 <= 8192)
    LLM-->>Sched: Strict JSON Dispatch

    Client->>Sched: run_exclusive("mm:gpt_sovits", evict_after=True)
    Note over Sched: 5850 + 2800 = 8650 > 8192 MiB!<br/>自动触发 Budget-Aware LRU 驱逐
    Sched->>LLM: Budget Evict (-5850 MiB, cur=0)
    Sched->>TTS: Lazy Load (+2800 MiB, cur=2800)
    TTS-->>Sched: PCM WAV Audio Reply
    Sched->>TTS: Immediate Evict + CUDA Cache Clear (cur=0)
    Sched-->>Client: Workflow Result + Telemetry (Peak=5850 <= 8192, OOM Prevented!)
```

---

## 4. 评测与双盲验证可信度保证

1. **双轨评测体系**：
   - **硬规则轨道 (`validators.py`)**：严格区分“纯 JSON 直出”与“带 Markdown/寒暄包裹 JSON”，逐字段定位 `Draft7Validator` 路径错误，支持静态违禁词与 `regex:` 正则策略。
   - **语义评分轨道 (`judge.py`)**：同时支持 OpenAI 兼容 `LLM-as-a-Judge`（结构化 4 维打分 JSON）与无外部依赖、完全确定性的 `DeterministicRubricJudge`（字段精确匹配 + Token F1 + 安全扣分 + 简洁度），便于 CI 回归。
2. **双盲人工校验 (`double_blind.py`)**：
   - 使用 `HMAC-SHA256(secret_key, case_id)` 生成无语义 `BLIND-XXXXXXXX` 编号与 50/50 槽位翻转位，彻底消除审阅员对模型名称及左右位置的认知偏差；
   - 回收后通过精确二项符号检验（Sign Test）评估统计显著性，并支持双标注员 **Cohen's Kappa ($\kappa$)** 检验标注信度。

---

## 5. Demo 模式与 Live 生产模式切换

| 组件 | `MODELWEAVER_MODE=demo`（默认，CPU/CI 零依赖可跑） | `MODELWEAVER_MODE=live`（生产 GPU / API 联调） |
| :--- | :--- | :--- |
| Cloud Planner / Verifier | `DeterministicDemoBackend(tier=cloud)` | `CloudOpenAIBackend` (OpenAI / DeepSeek / Qwen-Max) |
| Edge LLM (`sft` / `sft_dpo`) | `DeterministicDemoBackend`（复现真实精度阶梯） | `VLLMBackend` (Multi-LoRA) / `TransformersPEFTBackend` |
| Edge GGUF (`gguf_q4`) | `DeterministicDemoBackend`（低延迟低显存配置） | `LlamaCppBackend` (`/v1/chat/completions` + JSON Schema) |
| Vision / ASR / TTS | 真实读取图片/WAV 元数据并生成标准 PCM WAV，经同一 `GPUScheduler` 互斥锁 | `Qwen2VLForConditionalGeneration` / `Whisper` / `GPT-SoVITS HTTP Sidecar` |
