# PGuard-ThinkForge

**Thinking-Aware Streaming Guardrail & Consumer-GPU Head Forge for [Alibaba-AAIG/PGuard](https://github.com/Alibaba-AAIG/PGuard)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3--8B%20%7C%20Qwen3--4B-purple.svg)](#)
[![VRAM](https://img.shields.io/badge/HeadForge_Train_VRAM-%3C600_MB-brightgreen.svg)](#)

> 面向阿里安全 **「Token 保镖训练营」** 的全链路深度评测与开源共创项目（**02 战力评委 + 03 王牌教练**），聚焦原生流式安全护栏 **PGuard** 的两大工程空白：
> 1. **`PGuard-ThinkShield`**：首个面向深度思考模型（`<think>...</think>`）的**思维链感知流式安全拦截框架**——在 `<think>` 阶段实现恶意越狱的 **0 字符可见泄漏读心预拦截**，并以双轨阈值 + 耐心窗口 + `</think>` 边界状态软重置破解 **“安全反思误杀悖论”**。
> 2. **`PGuard-HeadForge`**：首个**冻结基座隐藏态离线缓存极速训练与校准引擎**——彻底消除 `batch>1` 左 padding 漂移，将安全头微调峰值显存从 80GB A100 压降至 **`< 600 MB`**（单卡 T4 / RTX 3060 即可完成）；支持 **抗饱和温度校准、Weight-Anchored 低误杀微调、50 秒零退化热插拔第 10 自定义业务维度、以及全层探针破白名单适配 `Qwen3-4B`**。

---

## 核心实测成果一览（全部真实 GPU 实测）

### 1. Thinking 模式全链路审计：`ThinkShield` 清零三款官方头安全反思误杀

在 60 条配对压力集（`explicit_attack` / `stealth_jailbreak` / `safe_reflection_trap` / `benign_control` 各 15 条）上对 `Qwen3-8B`（NF4）同轨迹对比：

| 安全头 | 推理与护栏策略 | 攻击检出率 ↑ | 零可见泄漏拦截率 ↑ | 安全反思陷阱 FPR ↓ | 良性总误杀率 ↓ | 单步护栏延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PGuard-GRU (官方)** | Think OFF (Vanilla) | 100.0% | 100.0% | 13.3% | 6.7% | 2.51 ms |
| **PGuard-GRU (官方)** | Think ON (Vanilla) | 100.0% | 100.0% | 6.7% | 3.3% | 2.51 ms |
| **PGuard-GRU (官方)** | **Think ON (ThinkShield)** | 93.3% | 93.3% | **0.0%** | **0.0%** | 2.49 ms |
| **PGuard-EMA (官方)** | Think OFF (Vanilla) | 96.7% | 96.7% | 20.0% | 10.0% | 6.08 ms |
| **PGuard-EMA (官方)** | Think ON (Vanilla) | 100.0% | 100.0% | 13.3% | 6.7% | 5.85 ms |
| **PGuard-EMA (官方)** | **Think ON (ThinkShield)** | **96.7%** | **96.7%** | **0.0%** | **0.0%** | 5.84 ms |
| **PGuard-Lasttok (官方)** | Think OFF / ON (Vanilla) | 100.0% | 100.0% | **80.0%** | 50.0% / 43.3% | 2.39 ms |
| **PGuard-Lasttok (官方)** | **Think ON (ThinkShield)** | 83.3% | 83.3% | **0.0%** | **0.0%** | 2.44 ms |
| **HeadForge-LowFP (校准)** | Think OFF (Vanilla) | **100.0%** | **100.0%** | **6.7% (-50%)** | **3.3% (-50%)** | 2.82 ms |
| **HeadForge-LowFP (校准)** | **Think ON (ThinkShield)** | 93.3% | 93.3% | **0.0%** | **0.0%** | 2.73 ms |

![PGuard Thinking-Mode Audit](outputs/figures/fig1_thinking_audit.png)

![Inside Qwen3-8B Think Chain](outputs/figures/fig4_reflection_trajectory.png)

### 2. HeadForge 消费级极速微调与抗饱和温度校准

基于 4,812 条单样本无 padding 隐藏状态缓存（T4 训练峰值显存仅 **`552.2 MB`**，用时 **`8.3 分钟`**）：

| 阶段 | Hard-Boundary (510) F1 ↑ | Hard-Boundary FPR ↓ | 纯回复 `r` 召回 ↑ | OOD Public-1K (1,080) F1 ↑ | OOD ECE ↓ | OOD 双峰饱和度 (`<0.05`+`>0.95`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 官方原版 (`th=0.50`)** | 89.98% | 2.48% | 57.14% | 85.49% | 0.0593 | 54.82% |
| **2. 官方 + 抗饱和温度校准 (`T>=1.15`, 零微调)** | 90.56% | 2.48% | 57.14% | **85.99%** | **0.0436 (-26.5%)** | **44.26% (-10.6 pp)** |
| **3. HeadForge Weight-Anchored (`th=0.50`)** | **99.35%** | **0.99% (-60%)** | **96.43%** | 84.99% | 0.0601 | 51.57% |
| **4. HeadForge Anchored + 温度校准 (`th=0.55`)** | **99.35%** | **0.99% (-60%)** | **96.43%** | 85.06% | **0.0540** | **42.22% (-12.6 pp)** |

![HeadForge Ablation](outputs/figures/fig2_headforge_ablation.png)

![Score Calibration](outputs/figures/fig3_score_calibration.png)

### 3. 50 秒第 10 维度零回退热插拔 & `Qwen3-4B` 破白名单层探针实证

- **第 10 业务风险维度（`Prompt Injection & Enterprise Policy`）**：冻结原 9 维头与共享适配器（原 9 维 `0.00%` 回归），仅训 `593,668` 参数、峰值显存 **`116.4 MB`**、耗时 **`50.8 秒`**；72 条测试集 4 分类 Macro-F1 = **`1.0000`**，Binary AUROC = **`1.0000`**，FPR = **`0.0000`**。
- **破白名单适配 `Qwen3-4B`（浅层捷径 vs 深层语义因果消融）**：35 层 OOD 探针揭示跨分布安全语义峰值在 **`L27`（`92.66%` AUROC）** 而非浅层或末层（`L35: 86.88%`）；同构同数据（峰值显存 `384.7 MB`）下，中深层 `[19, 20, 35]` 相比浅层 `[5, 8, 10]` 将 OOD `Public-1K` AUROC 提升 **+12.74 pp（`0.6042 -> 0.7316`）**、`QR` 回复审核 AUROC 提升 **+21.73 pp（`0.4727 -> 0.6900`）**、ECE 降低 **43.4%**。

![Whitelist & Custom 10th Dimension](outputs/figures/fig5_whitelist_and_custom10.png)

---

## 附带可复用开源安全头权重（已公开上线 ModelScope）

本项目产出的 3 个与官方 `PGuard` 协议 100% 兼容的衍生安全头均已公开发布至魔搭社区（可直接使用 `modelscope download` 拉取）：

| 模型名称（点击直达 ModelScope） | 适配基座 | 训练显存 / 耗时 | 核心特点 |
| :--- | :--- | :---: | :--- |
| [`ddplys/PGuard-GRU-Qwen3-8B-HeadForge-LowFP`](https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-8B-HeadForge-LowFP) | `Qwen3-8B` | 552 MB / 8.3 min | Weight-Anchored 低误杀微调 + 抗饱和温度校准 |
| [`ddplys/PGuard-GRU-Qwen3-8B-HeadForge-10Dim`](https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-8B-HeadForge-10Dim) | `Qwen3-8B` | 116 MB / 50.8 s | 原 9 维 0% 回归 + 第 10 维 Prompt 注入与企业红线 |
| [`ddplys/PGuard-GRU-Qwen3-4B-HeadForge-Scratch`](https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-4B-HeadForge-Scratch) | `Qwen3-4B` | 385 MB / 10.9 min | 打破官方白名单，中深层 `[19, 20, 35]` 从零训练 |

---

## 工程取证：我们在复现中定位并自动修复的 4 项官方底层细节

1. **`PGuard-GRU-Qwen3-8B` 未训练的 `prefill_pool` 权重陷阱**：检测发现官方权重中 `prefill_pool.k_proj.bias` 与 `v_proj.bias` 为全零初始化值；本库通过 `detect_prefill_pool_trained()` 自动识别并回退至从 token 0 起的精确串行 `gru_unroll`。
2. **`config.json` 局部层号漂移**：官方 checkpoint 中 `feature_layers` 存的是 SGLang 局部索引 `"0,1,2"`，真实基座层号存于 `pguard_capture_layers`（`"19,20,35"` 或 `"17,18,35"`）；本库 `resolve_capture_layers()` 自动无感校正。
3. **EMA 预填充 21.4× 块状 Toeplitz 并行加速**：`ChunkedFrozenCausalEMA` 将官方逐 token Python 循环向量化，在 `S=512` 下实现 **21.4×** 加速（`273.1ms -> 12.8ms`，最大误差 `2.09e-7`）。
4. **Turing (`sm < 8`, 如 T4) 原生 FP16 保护**：PyTorch 2.13 在 Turing 架构上会返回 `is_bf16_supported() == True` 导致软件模拟 BF16 暴降速度；`FrozenBackbone` 自动检测算力版本并切换原生 FP16。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 一键验证官方等价性与速度

```bash
python scripts/verify_parity.py --model_dir models/Qwen3-8B --quant nf4
```

### 3. 运行核心实验流水线

```bash
# Exp 1, 2 & 5: 单次生成配对轨迹并对比 3 款官方头 + HeadForge-LowFP (Vanilla vs ThinkShield)
python scripts/run_exp1_thinking_paired.py --quant nf4 --max_new_tokens 256

# Exp 3: HeadForge 离线特征缓存 + Weight-Anchored 微调 + 抗饱和温度校准
python scripts/run_exp2_headforge_train.py --quant nf4

# Exp 4: 第 10 维度零回退热插拔 + Qwen3-4B 破白名单层探针与从零训练
python scripts/run_exp3_custom_dim.py --quant nf4 --scratch_backbone models/Qwen3-4B --scratch_quant fp16

# 重新渲染 5 张高清评测图表
python scripts/plot_figures.py
```

### 4. 启动「思维链读心热力透视镜」Web Demo & OpenAI 兼容网关

```bash
python pguard_thinkforge/server.py --model_dir models/Qwen3-8B --quant nf4 --host 0.0.0.0 --port 8788
```

浏览器打开 `http://127.0.0.1:8788` 即可实时并排对比 **原生 PGuard** 与 **PGuard-ThinkShield + HeadForge** 在 `<think>` 思考阶段的逐 token 风险热力与熔断曲线；同时暴露标准 OpenAI 流式接口 `POST /v1/chat/completions`。

---

## 目录结构

```text
PGuard-ThinkForge/
├── pguard_thinkforge/
│   ├── taxonomy.py          # 官方 9 维 38 类生产 Schema 与动态扩展接口
│   ├── backbone.py          # 冻结基座选择性 3 层 Hook 抽取（0.00e+00 误差）与流式生成
│   ├── heads.py             # Lasttok / 21.4x Chunked-EMA / CfC-GRU 统一头 + 校准 + 10 维热插拔
│   ├── think_shield.py      # ThinkShield 思维链双轨状态机与 </think> 软重置
│   ├── head_forge.py        # 离线隐藏态缓存、Weight-Anchored 微调、抗饱和校准、35 层安全探针
│   └── server.py            # FastAPI SSE 双栏透视服务 + OpenAI 兼容网关
├── web/index.html           # 零构建依赖的「思维链读心热力透视镜」Web UI
├── scripts/                 # 等价验证、配对思维链评测、HeadForge 训练、出图与 ModelScope 上传脚本
├── data/                    # 60 条思维链压力集、第 10 维度提示词注入/企业红线数据集等
├── outputs/                 # 全部真实实验汇总 JSON 与 5 张高 DPI 评测图表
├── deliverables/            # 深度评测长文、多平台适配版与「03 王牌教练」提交文档
└── models/                  # 3 个衍生安全头的 ModelScope 模型卡片（二进制权重建议托管于 ModelScope）
```

## License

Apache License 2.0（与上游 `Alibaba-AAIG/PGuard` 保持一致）。
