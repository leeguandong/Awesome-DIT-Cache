# 论文检索与更新记录：2026-12-01

本轮落实本会话筛选出的 **10 篇** cache / reuse 方法，首次提交日期为 2026-11-15 至 2026-11-29；另在相关综述中加入一篇 2026-11-30 的跨任务加速综述。方法全景表、时间线、缓存粒度、策略详述、交叉矩阵、评测与工程入口同步更新。新增方法统一标为 2026 preprint，不根据论文模板、checklist 或投稿说明推断会议接收。

本次检索截至 2026-12-01。arXiv 官方 API 查询如下，按 `submittedDate` 降序、`max_results=200` 返回 101 条结果；检索窗口与上一轮略有重叠，以覆盖上一轮截止日稍晚提交的工作。另使用网页检索与 GitHub 仓库检索补查名称、代码链接及同名项目。

```text
(all:diffusion OR all:"flow matching" OR all:DiT)
AND (all:cache OR all:caching OR all:reuse OR all:forecasting)
AND submittedDate:[202611140000 TO 202612012359]
```

这 10 篇是本轮重点核验并收录的清单，不是上述区间所有相关工作的穷尽名单。标题和首次提交日期以 API `published` 与 arXiv 页面为准；机制、适用条件和数字以论文全文为准。TORE 无可访问的 HTML 全文，采用官方 PDF。**未运行任何论文实现，未复现加速比或质量指标。**

## 新增方法与两轴归属

| 方法 / 官方完整标题 | 首次提交 | arXiv | 缓存粒度 / 策略章节 | 代码状态（2026-12-01） |
|---|---|---|---|---|
| **TileCache** — TileCache: Serving Multi-Round Diffusion Image Editing with Compressed Activation Caches | 2026-11-15 | [2611.20246](https://arxiv.org/abs/2611.20246) | §2.5 / §3.10，另见 §5 | 未找到官方代码链接 |
| **ScoutCache** — ScoutCache: Efficient Few-Step Autoregressive Video Diffusion via Conditional Readout and Selective Caching | 2026-11-16 | [2611.21038](https://arxiv.org/abs/2611.21038) | §2.1 + §2.3 + §2.5 / §3.8 | 未找到官方代码链接 |
| **CalibCache** — CalibCache: Cache-to-Full Feature Dynamics Calibration for Diffusion Transformers | 2026-11-18 | [2611.25296](https://arxiv.org/abs/2611.25296) | §2.8 / §3.4 | 未找到官方代码链接；已排除一个无关的同名 LLM 语义缓存项目 |
| **GuideCache** — Text Lives in the Guidance: Preventing Silent Text Rewriting in Cached Diffusion Transformers | 2026-11-19 | [2611.25382](https://arxiv.org/abs/2611.25382) | §2.3 + §2.5 + §2.7 / §3.7 | 未找到官方代码链接 |
| **D3-Cache** — D3-Cache: Accelerating Diffusion Models with Dynamic Mode Decomposition | 2026-11-19 | [2611.25689](https://arxiv.org/abs/2611.25689) | §2.1 / §3.4，兼有时步自适应刷新 | 未找到官方代码链接 |
| **LRQ-Cache** — LRQ-Cache: Compressing Feature Caches in Video Diffusion via Low-Rank Approximation and Quantization | 2026-11-24 | [2611.32345](https://arxiv.org/abs/2611.32345) | §2.3 + §2.4 / §3.8，另见 §5 | 未找到官方代码链接 |
| **TORE** — TORE: Token-Wise Taylor Order Selection via Decomposed Residual Error Estimation for Diffusion Acceleration | 2026-11-25 | [2611.34261](https://arxiv.org/abs/2611.34261) | §2.5 + §2.8 / §3.5 | 未找到官方代码链接 |
| **CH-Cache** — CH-Cache: Horizon-Aware Chebyshev-Hermite Feature Fusion for Training-Free Diffusion Acceleration | 2026-11-27 | [2611.37217](https://arxiv.org/abs/2611.37217) | §2.2 / §3.4 | 未找到官方代码链接 |
| **CCache / Conformal Cache** — Conformal Cache: Reliable Proxy-Discrepancy Caching for Fast Generative Inference | 2026-11-27 | [2611.37574](https://arxiv.org/abs/2611.37574) | §2.1 / §3.2 | 论文声明 [Wu-Wenxiao/CCache](https://github.com/Wu-Wenxiao/CCache)；公开页面与 README API 访问返回 404 |
| **FastLayered** — FastLayered: Training-Free Acceleration for Image-to-Layer Generation via Composite-Guided Velocity Calibration | 2026-11-29 | [2611.39707](https://arxiv.org/abs/2611.39707) | §2.1 / §3.4 | 未找到官方代码链接 |

## 重点核验结果与适用条件

- **D3-Cache**：预测 scheduler 消费的 velocity，不要求缓存每层预测历史。四个已评测模型为 FLUX.1-dev、HiDream-I1-full、HunyuanVideo、Wan2.1-T2V-1.3B；保留原生 50 步 schedule / solver，报告 2.6–3.8×。共享 history length 与 risk tolerance，不等于已验证所有模型和少步配置都能直接迁移。[全文](https://arxiv.org/html/2611.25689)
- **CH-Cache**：主要证据是固定 NFE 下的预测保真度提升，FLUX NFE=10 比 RACER PSNR 高 0.57 dB。无需训练模型，但实现仍包含信号层选择、warmup 和基于开发轨迹的阈值校准；不能概括成“完全无配置”。论文明确展示局部纹理、数字和几何细节发生变化的案例。[全文](https://arxiv.org/html/2611.37217)
- **FastLayered**：最高 5.44× 相对 50 步基线，主实验每张图生成四个 RGBA 层，Crello / Figma 测试集分别含 1,954 / 909 张图。输入 latent 只作为 composite endpoint 的近似参考，属于图层任务特定预测；未把该数字推广到任意层数或通用文生图。[论文](https://arxiv.org/abs/2611.39707)
- **GuideCache**：约 2.4× 是 FLOPs 缩减，不能写成同倍率实际耗时加速。恢复 full-compute 级 prompt fidelity 不等于所有 OCR 指标或每个字符完全无损。依赖显式 conditional / unconditional 双分支，因此不适用于 guidance-distilled 模型；论文验证的是文字生成，不据此宣称已完成文字编辑模型验证。[全文](https://arxiv.org/html/2611.25382)
- **CalibCache**：每种设置的一对 full / naive-cache 轨迹用于离线拟合，在线无额外完整模型评估。2.86× 是 FLUX、20 步、N=5 配置的 denoising-only latency，不含文本编码、VAE 解码、离线拟合和磁盘 I/O；LPIPS 0.563→0.429 的对照是 TaylorSeer。[全文](https://arxiv.org/html/2611.25296)
- **CCache**：不更新生成模型权重，但需要校准样本。相同阈值下上界修正可能导致更保守的刷新，论文为比较相近加速比而调整阈值；不能把质量提升解释为完全没有计算代价，也不能声称对任意自适应生成轨迹提供无条件质量保证。[全文](https://arxiv.org/html/2611.37574)
- **TORE**：4.31× / 4.18× 分别对应 FLUX.1-dev / Wan2.1 的 latency。贡献是用 residual 误差估计选择 token 级 Taylor 阶数；高阶历史仍增加存储与预测开销。[PDF](https://arxiv.org/pdf/2611.34261)
- **ScoutCache**：2.28× / 1.86× 分别是 Self-Forcing / LongLive 上的最高报告值，来自去噪、历史 KV 读取和 cache construction 的联合优化；不拆算成某一模块的独立收益。[全文](https://arxiv.org/html/2611.21038)
- **LRQ-Cache**：42–71× 是预测缓存的持久状态压缩，2.7–5.9× 是相对 CPU-offloaded native caches 的实际耗时收益。部分 Wan2.1 预测缓存设置有最高 3.5 个百分点的 VBench 下降，较高 rank 可以缓解，不能统一标为“无损”。[全文](https://arxiv.org/html/2611.32345)
- **TileCache**：4×H100、70% 编辑请求配置下报告服务收益；90% SLO attainment 时承载到达率 >2×，编辑请求完成快 2.4–4.5×、初次生成快 1.3–2.2×。需要保留队列、调度与负载口径，不能改写成单卡去噪加速。[全文](https://arxiv.org/html/2611.20246)

## 代码状态与命名

- “未找到官方代码链接”仅描述本次检索结果，不推断代码一定不存在或以后不会发布。论文引用的 FLUX / Diffusers 等基础仓库不视作该算法的官方实现。
- CCache 摘要声明代码 available，但公开链接当次返回 404；据实保留声明地址，不标“已开源实现”，也不推断是私有、删除或尚未发布。
- GitHub 搜索返回的 [Pavangowda-dev/calibcache](https://github.com/Pavangowda-dev/calibcache) 是面向 OpenAI client 的语义缓存，README 与扩散论文不符，未关联到 CalibCache。ScoutCache 搜索返回的同名无关仓库也未纳入。
- D3-Cache 的论文排版可写作 D³-Cache，本仓库用 D3-Cache 便于检索。GuideCache 是方法名，论文标题不以该名称开头；两者在记录中明确关联。
- 本次没有重新审计全部历史条目的代码状态；2026-10-08 与 2026-11-15 的记录仍按各自日期解读。

## 收录边界与其他候选

| 工作 / 类别 | 本轮处理 |
|---|---|
| LRQ-Cache | 压缩的是直接供复用的 feature cache，属于缓存核心的存储协同；不因包含 quantization 就按纯模型量化排除。 |
| TileCache | 跨轮复用的激活及其压缩、读取和调度是主要贡献，纳入服务级缓存；服务收益单独标注。 |
| [OnCache](https://arxiv.org/abs/2611.29480) / [Learning Dual-Continuous-Time Schedules](https://arxiv.org/abs/2611.37710) | 已发现的可学习调度候选，分别涉及离线训练 policy / corrector 和 RL 时间调度；本轮先落实上表 10 篇，不将其误标为 training-free。 |
| [AlignSpan](https://arxiv.org/abs/2611.38065) / [PCRG](https://arxiv.org/abs/2611.22717) | 相关视频候选，留待下一批。AlignSpan 声明的 [jiangjyjy/AlignSpan](https://github.com/jiangjyjy/AlignSpan) 在本次核验时为空仓库；PCRG 提供[项目页地址](https://anorak-games.github.io/pcrg/)，本轮未确认实现。 |
| [TriDiT](https://arxiv.org/abs/2611.35927) | 主要贡献是 source-token 压缩；摘要中的区域复用是组合系统的一部分，未将组合收益全部归于独立 cache 方法。 |
| Diffusion LM 的 expert / KV cache、纯 attention kernel、纯蒸馏与模型量化 | 沿用原有收录边界，不因出现 cache 关键词就纳入图像 / 视频 feature-cache 主表。 |

## 相关综述

新增 [Accelerating Inference in Diffusion and Flow-Matching Models: A Cross-Task Survey from Sampling to System Execution](https://arxiv.org/abs/2611.40667)（首次提交 2026-11-30），涵盖 300 余项工作，强调跨任务适用性、组合误差与端到端执行成本。作为 §6 参考资料收录，不计入新增 10 篇算法。原 2025 年综述保留，删除已不适用的“目前最全最新”措辞。
