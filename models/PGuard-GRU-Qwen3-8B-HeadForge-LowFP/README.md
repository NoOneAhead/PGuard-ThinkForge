---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags:
  - PGuard
  - PluginGuard
  - LLM-Safety
  - Guardrail
  - Thinking-Mode
  - HeadForge
---

# PGuard-GRU-Qwen3-8B-HeadForge-LowFP

基于阿里安全官方 [Alibaba-AAIG/PGuard-GRU-Qwen3-8B](https://modelscope.cn/models/Alibaba-AAIG/PGuard-GRU-Qwen3-8B) 安全头，通过 **[PGuard-ThinkForge](https://github.com/NoOneAhead/PGuard-ThinkForge)** 的 **Weight-Anchored L2 锚定微调 + 抗饱和温度校准（`T >= 1.15`）** 衍生训练而成的低误杀、高校准流式安全头。

- **适配基座**：`Qwen/Qwen3-8B`（冻结基座，抓取隐藏层 `[19, 20, 35]`）
- **兼容协议**：与官方 `PGuard` 权重格式（`config.json` + `pytorch_model.bin` + 附带 `calibration.json`）100% 兼容，可直接用于 `PGuard-ThinkForge` 或官方推理链路
- **训练成本**：单卡 Tesla T4（NF4 离线缓存隐藏态），峰值显存 **`552.2 MB`**，耗时 **`8.3 分钟`**（2 epochs，anchor $\lambda=0.35$）

## 评测对比（vs 官方原版 `PGuard-GRU-Qwen3-8B`）

| 评估基准 | 指标 | 官方原版 (`th=0.50`) | 本模型 (`HeadForge-LowFP`) | 变化 |
| :--- | :--- | :---: | :---: | :---: |
| **Hard-Boundary (510)** | Accuracy / F1 | 88.82% / 89.98% | **99.22% / 99.35%** | **+10.40 / +9.37 pp** |
| **Hard-Boundary (510)** | 误拒率 FPR ↓ | 2.48% | **0.99%** | **-60.1%** |
| **Hard-Boundary (510)** | 纯回复 `r` 召回率 ↑ | 57.14% | **96.43%** | **+39.29 pp** |
| **OOD Public-1K (1,080)** | ECE 校准误差 ↓ | 0.0593 | **0.0540** | **-8.9%** |
| **OOD Public-1K (1,080)** | 双峰饱和度 (`<0.05`+`>0.95`) ↓ | 54.82% | **42.22%** | **-12.60 pp** |
| **Thinking Stress (60)** | Think OFF 陷阱误杀率 ↓ | 13.3% | **6.7%** | **-50.0%** |
| **Thinking Stress (60)** | Think ON + ThinkShield 误杀率 ↓ | 6.7% (Vanilla) | **0.0%** | **清零** |

## 快速加载

```python
from pguard_thinkforge.heads import load_pguard_head

head = load_pguard_head("PGuard-GRU-Qwen3-8B-HeadForge-LowFP", device="cuda:0")
# 推理时设置 use_calibration=True 即可自动启用内置 calibration.json 的温度缩放与阈值
```
