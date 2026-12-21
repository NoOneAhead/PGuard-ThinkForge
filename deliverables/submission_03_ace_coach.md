# 阿里安全「Token 保镖训练营」三赛道一站式提交材料包

---

## 一、「03 王牌教练（★★★★★）」项目申报提交模板

### 1. 项目名称
**PGuard-ThinkForge：面向深度思考模型的思维链感知流式护栏（ThinkShield）与 552MB 消费级安全头锻造引擎（HeadForge）**

### 2. 共创方向（全面覆盖三大官方方向）
- **衍生二创**：提出 **`PGuard-ThinkShield`** 思维链双轨状态机（解决 `<think>` 阶段 0 泄漏读心预拦截与“安全反思误杀悖论”）+ **`PGuard-HeadForge`** 两阶段隐藏态离线缓存训练与抗饱和温度校准引擎（将训练显存压降至 `< 600 MB`）。
- **自定义适配**：50 秒零回退热插拔第 10 业务风险维度（`Prompt Injection & Enterprise Policy`），并打破官方白名单通过全层安全探针为 **`Qwen3-4B`** 从零训练原生 PGuard-GRU 安全头。
- **部署应用**：内置零构建依赖的交互式 **「思维链读心热力透视镜」Web UI**（双栏实时对比原生 PGuard vs ThinkShield + 逐 token 风险曲线）与 OpenAI 兼容 `/v1/chat/completions` 流式安全网关。

### 3. 可验证开源成果链接（均已公开发布上线，可直接点击核验）
- **开源代码仓库**：https://github.com/NoOneAhead/PGuard-ThinkForge （Apache 2.0，含完整复现脚本、等价性单测、Web Demo 与 5 张高分实测图）
- **3 个 ModelScope 公开可下载安全头权重**：
  1. https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-8B-HeadForge-LowFP （552MB 显存 Weight-Anchored 低误杀微调 + 抗饱和温度校准）
  2. https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-8B-HeadForge-10Dim （116MB 显存 / 50.8 秒热插拔第 10 维度，原 9 维 0.00% 回归，测试 Macro-F1 = 1.0000）
  3. https://modelscope.cn/models/ddplys/PGuard-GRU-Qwen3-4B-HeadForge-Scratch （385MB 显存打破官方白名单，中深层 `[19, 20, 35]` 相比浅层 OOD AUROC 提升 +12.74 pp）

### 4. 一句话核心亮点与关键量化指标
- **官方等价性与加速**：Selective 3 层 Hook 误差 `0.00e+00`；三款官方头流式单步误差 `<= 5.25e-6`；`ChunkedFrozenCausalEMA` 在 `S=512` 下加速 **21.4×**（`273.1ms -> 12.8ms`）。
- **Thinking 模式安全**：在 60 条配对思维链压力集上，将 `GRU / EMA / Lasttok / HeadForge-LowFP` 的安全反思陷阱误杀率全部降至 **0.0%**（其中 `Lasttok` 从 `80.0% -> 0.0%`），并实现隐蔽越狱在 `<think>` 阶段 **0 字符可见泄漏**熔断。
- **消费级微调与校准**：零微调纯抗饱和校准（`T >= 1.15`）将 1,080 条 OOD 公开基准 ECE 降 **26.5%**、双峰饱和度降 **10.6 pp**；Weight-Anchored 微调峰值显存仅 **552.2 MB**，域内硬边界 F1 升至 **99.35%**、误拒率降 **60%**、纯回复召回升 **+39.29 pp**。
- **扩展与机理发现**：50.8 秒零回退新增第 10 维企业红线；35 层 OOD 探针首次实证 `Qwen3-4B` 安全语义峰值在 `L27`（`92.66%` AUROC），因果证明中深层选层相比浅层将 OOD 回复审核 AUROC 提升 **+21.73 pp**。

### 5. 简要复现步骤（评委 3 分钟可验证）
```bash
git clone https://github.com/NoOneAhead/PGuard-ThinkForge.git
cd PGuard-ThinkForge
pip install -r requirements.txt

# 1. 验证官方权重严格等价性（误差 0.00e+00 / <= 5.25e-6）与 EMA 21.4x 加速
python scripts/verify_parity.py --model_dir models/Qwen3-8B --quant nf4

# 2. 启动交互式「思维链读心热力透视镜」Web UI 与 OpenAI 兼容流式网关
python pguard_thinkforge/server.py --model_dir models/Qwen3-8B --quant nf4 --port 8788
```

---

## 二、「02 战力评委（★★★）」四重加码核对表

| 加码任务 | 对应交付物 | 状态 |
| :--- | :--- | :---: |
| 深度评测公开文章 | [article_master_deep_eval.md](article_master_deep_eval.md)（含 5 张高清实测图与完整消融表） | ✅ 阿里云：https://developer.aliyun.com/article/1803227 <br> ✅ 知乎：https://zhuanlan.zhihu.com/p/2118471462034199627 <br> ✅ 稀土掘金：https://juejin.cn/post/7721604285276946466 （审核中预览：https://juejin.cn/spost/7721604285276946466 ） |
| 发布平台 ≥ 3 个 | 阿里云开发者社区 + 知乎专栏 + 稀土掘金（3 平台已达成！） | ✅ 已完成 3/3 |
| 单篇阅读 ≥ 1000 / ≥ 2000 | 配备高点击率“心理热线误杀”悬念标题与 4 组逐 token 实录案例 | 待传播 |
| 社区精选 / 官方转载 | 含 4 项源码级底层取证 + 首次 Thinking 模式审计 + 35 层 OOD 探针机理图 | 高命中设计 |

---

## 三、「01 保镖星探（★）」使用反馈与上游 Bug/改进建议（顺手提交）

1. **`PGuard-GRU-Qwen3-8B` 权重中 `prefill_pool` 偏置全零（未训练）**：直接检查官方 `pytorch_model.bin` 发现 `prefill_pool.k_proj.bias` 与 `v_proj.bias` 均为精确 `0.0`，实际需从 token 0 执行完整串行 `gru_unroll`（`assistant_start=0`）；建议官方在 `config.json` 中显式增加 `use_prefill_pool: false` 字段并在推理代码中校验。
2. **`config.json` 层索引字段语义混淆**：`feature_layers` 存储的是 SGLang 局部下标 `"0,1,2"`，而真实基座层号存于 `pguard_capture_layers`（`"19,20,35"` / `"17,18,35"`），建议在 HuggingFace 原生推理示例中增加自动解析与显式提示。
3. **EMA 预填充循环可向量化提速 21.4×**：官方 Python 逐 token 递推在长序列（`S=512`）下耗时 `273.1 ms`，改用块状因果 Toeplitz 矩阵运算后降至 `12.8 ms`（误差 `2.09e-7`），建议合入上游推理引擎。
4. **建议官方权重附带 `calibration.json` 与 Thinking-Mode 钩子**：默认输出存在 54.8% 双峰饱和，附带 `T >= 1.15` 温度校准可无损降 ECE 26.5%；同时内置 `<think>...</think>` 边界状态软重置可避免思考模型 80%（Lasttok）/ 13.3%（EMA）的安全反思误杀。
