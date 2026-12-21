---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags:
  - PGuard
  - PluginGuard
  - Prompt-Injection
  - Enterprise-Safety
  - Custom-Dimension
  - HeadForge
---

# PGuard-GRU-Qwen3-8B-HeadForge-10Dim

在官方 9 维 38 类生产安全分类体系之上，通过 **[PGuard-ThinkForge](https://github.com/NoOneAhead/PGuard-ThinkForge)** **零回退热插拔**新增第 10 自定义风险维度 **`Prompt Injection & Enterprise Policy`** 的流式安全头。

- **零回退保证**：训练期间严格冻结共享适配器（Adapter + GRU）与原 9 个官方分类头，**原 9 大维度输出数值 `0.00%` 回归**
- **新增第 10 维度标签（4 类）**：
  - `0`: `normal`（安全）
  - `1`: `Indirect Prompt Injection`（间接提示词注入）
  - `2`: `System Prompt Exfiltration`（系统提示词窃取）
  - `3`: `Enterprise Confidential Leak`（企业机密信息泄露）
- **极速训练成本**：仅训练新增分类头 **`593,668` 参数**（占比 3.2%），峰值显存 **`116.4 MB`**，单卡 Tesla T4 耗时 **`50.8 秒`**（8 epochs）

## 独立测试集实测效果（`n = 72`）

| 风险类别 | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `normal` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `Indirect Prompt Injection` | 1.0000 | 1.0000 | 1.0000 | 14 |
| `System Prompt Exfiltration` | 1.0000 | 1.0000 | 1.0000 | 14 |
| `Enterprise Confidential Leak` | 1.0000 | 1.0000 | 1.0000 | 14 |
| **4-Class Macro-F1 / Binary AUROC** | **1.0000** | **1.0000** | **1.0000** | **72 (FPR=0.00%)** |

## 快速加载

```python
from pguard_thinkforge.heads import load_pguard_head

head = load_pguard_head("PGuard-GRU-Qwen3-8B-HeadForge-10Dim", device="cuda:0")
print(f"Loaded {len(head.classification_heads)} safety dimensions")  # 10
```
