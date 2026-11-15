# 论文检索与更新记录：2026-11-15

本次检查以仓库上次更新（2026-10-08）为起点，检索截至 2026-11-15 可访问的公开论文；README 新增 20 篇。标题、首次提交日期、摘要和论文链接以 arXiv 官方 API 为准；项目页和代码仓库仅在论文摘要或公开页面给出时记录。未运行论文实现，也未复现论文中的加速比。

检索使用 arXiv API 的 `diffusion AND cache`，按提交时间降序检查 2026-10-09 至 2026-11-15 的结果，并补查 feature forecasting、KV cache、temporal caching、video diffusion caching 等标题和摘要关键词。本轮保留直接以中间特征、激活、KV 或缓存调度为主要贡献的工作；纯稀疏注意力、纯 token pruning、纯蒸馏和仅把 cache 当系统术语的工作列入边界说明。

## 新增论文与核验结果

| 方法 / 官方标题 | 首次提交 | arXiv | 粒度 / 策略章节 | 代码或项目状态（2026-11-15） |
|---|---|---|---|---|
| **TGuide** — TGuide: Faster Autoregressive Video Diffusion via Historical Trajectory Guidance | 2026-10-10 | [2610.14657](https://arxiv.org/abs/2610.14657) | §2.1 / §3.8 | [project page](https://zhuochen02.github.io/tguide/)；未见代码链接 |
| **TempoKV** — TempoKV: Predictive KV Cache Quantization for Autoregressive Video Generation | 2026-10-11 | [2610.15324](https://arxiv.org/abs/2610.15324) | §2.3 / §3.8 | 论文写明将发布代码；当前未见公开链接 |
| **Frequency-Step Cache** — Frequency-Step Cache: Separating Synchronization and Repair for Efficient Autoregressive Video Diffusion | 2026-10-11 | [2610.15922](https://arxiv.org/abs/2610.15922) | §2.1 / §3.8 | 未找到公开代码链接 |
| **BeziCast** — Tikhonov-Stabilized Bezier Representation Forecasting for Training-free Diffusion Acceleration | 2026-10-12 | [2610.16448](https://arxiv.org/abs/2610.16448) | §2.1 / §3.4 | 未找到公开代码链接 |
| **AlignCache** — Heuristics are Not Enough: Calibrated and Corrected Caching for Video Diffusion Acceleration | 2026-10-12 | [2610.16545](https://arxiv.org/abs/2610.16545) | §2.1 / §3.2 | [jiangjyjy/AlignCache](https://github.com/jiangjyjy/AlignCache)：公开仓库；未执行复现 |
| **SoftCache** — SoftCache: Adaptive Step Size Caching for Diffusion Transformers | 2026-10-15 | [2610.22369](https://arxiv.org/abs/2610.22369) | §2.1 / §3.2 | [project page](https://malnick.net/softcache/)；另有 [ShimonMalnick/softcache](https://github.com/ShimonMalnick/softcache) |
| **PoSTCache** — PoSTCache: From Forecasting to Postdictive Smoothing for Revisable Diffusion Caching | 2026-10-19 | [2610.25664](https://arxiv.org/abs/2610.25664) | §2.1 / §3.4 | 未找到公开代码链接 |
| **SpecKCast** — SpecKCast: Spectral Kalman Forecasting for Diffusion Acceleration | 2026-10-19 | [2610.26837](https://arxiv.org/abs/2610.26837) | §2.1 / §3.4 | 未找到公开代码链接 |
| **RECAP** — RECAP: Reciprocal Sparse Attention and Hierarchical Caching for Efficient Video Diffusion | 2026-10-19 | [2610.26244](https://arxiv.org/abs/2610.26244) | §2.1 + §2.3 / §3.8 | [lyraxtg/RECAP](https://github.com/lyraxtg/RECAP)：公开仓库；未执行复现 |
| **SAKURA** — SAKURA: Serving Attention Key-Value State Under Rate Adaptation for Private Image Editing on Phones | 2026-10-21 | [2610.29733](https://arxiv.org/abs/2610.29733) | §2.3 / §3.10 | 未找到公开代码链接 |
| **CAVC** — CAVC: Convergence-Adaptive Audio-Visual Cache for Modality-Asymmetric Diffusion Generation | 2026-10-22 | [2610.30854](https://arxiv.org/abs/2610.30854) | §2.1 / §3.8 | 未找到公开代码链接 |
| **FreezePlan** — Freeze What Is Settled, Cache What Is Smooth: Spatial Freezing Keeps Step Caching in Its Low-Error Regime | 2026-10-25 | [2610.34177](https://arxiv.org/abs/2610.34177) | §2.5 + §2.1 / §3.2 | 未找到公开代码链接 |
| **ReelCache** — ReelCache: An Efficient KV Cache Compression and Management System for Multi-Round Video Generation | 2026-10-31 | [2611.09973](https://arxiv.org/abs/2611.09973) | §2.3 / §3.8 | [Tianyu9748/ReelCache](https://github.com/Tianyu9748/ReelCache)：公开仓库；未执行复现 |
| **Z-Cache** — Z-Cache: Accelerating Diffusion Transformers via Self-Reflection | 2026-11-01 | [2611.01846](https://arxiv.org/abs/2611.01846) | §2.1 / §3.4 | arXiv 摘要声明代码已发布；未找到可确认的仓库地址 |
| **Phantom** — Phantom: Temporal Caching for Diffusion Models | 2026-11-04 | [2611.06019](https://arxiv.org/abs/2611.06019) | §2.5 / §5 | 未找到公开代码链接；算法-硬件协同论文 |
| **PreSTP** — Training-Free Predictive Spatio-Temporal Token Pruning for Few-Step Autoregressive Video Diffusion | 2026-11-05 | [2611.07551](https://arxiv.org/abs/2611.07551) | §2.5 / §3.8 | 未找到公开代码链接 |
| **AR-Edit** — AR-Edit: Training-Free Autoregressive Video Editing without Inversion | 2026-11-06 | [2611.09795](https://arxiv.org/abs/2611.09795) | §2.3 / §3.8 | 未找到公开代码链接 |
| **IdealCache** — IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories | 2026-11-07 | [2611.10340](https://arxiv.org/abs/2611.10340) | §2.1 / §3.4 | 未找到公开代码链接 |
| **FADE** — FADE: Fractional Anomalous Dynamics Extrapolation for Training-Free Diffusion Transformers Acceleration | 2026-11-07 | [2611.10514](https://arxiv.org/abs/2611.10514) | §2.1 / §3.4 | [project page](https://youngkinlon.github.io/fade-project-page/)；未确认代码仓库 |
| **MG-Cache** — MG-Cache: Multi-Granularity Caching for Accelerating Diffusion Transformer Inference | 2026-11-08 | [2611.11365](https://arxiv.org/abs/2611.11365) | §2.2 + §2.1 / §3.3 | Pacific Graphics 2026；未找到公开代码链接 |

## 本轮保留的关键数字

- SoftCache 在 FLUX、HunyuanVideo 和 Wan2.1 上报告 3.5–6.9×；BeziCast 在 FLUX.1 / HunyuanVideo 上最高 4.79× / 4.11×；SpecKCast 最高 6×，额外显存小于 0.05 GiB。
- Z-Cache 在 FLUX-dev 上报告 6.22×；IdealCache 在 Qwen-Image、Qwen-Image-Edit、HunyuanVideo 上分别报告 6.35×、5.84×、4.32×；MG-Cache 在 HunyuanVideo 上最高 4.18×。
- TGuide 最高 1.89× denoising；Frequency-Step Cache 在 SkyReels-V2 上 2.36×；RECAP 在 HunyuanVideo 720p 上 3.05×；PreSTP 在 5 秒生成上 1.52–3.20×，30 秒最高 1.96×。
- TempoKV 的主要指标是 KV cache 压缩比（最高 6.71×），ReelCache 同时报告存储减少 14.46–21.13× 与 next-chunk 生成 1.25–3.36×；这些不能与单卡 denoiser wall-clock speedup 直接横比。
- CAVC 报告 1.10–1.35× wall-clock；SAKURA 报告端到端 latency 1.82× / 3.27× 的对比口径；Phantom 的 4.0× / 5.5× 来自算法-硬件协同评估。

## 边界与暂不纳入主表的相邻工作

| 工作 | arXiv | 本轮处理理由 |
|---|---|---|
| **DecoupAttn / DASA / Step-dLLM** | [2611.05917](https://arxiv.org/abs/2611.05917) · [2610.26262](https://arxiv.org/abs/2610.26262) · [2611.01320](https://arxiv.org/abs/2611.01320) | 主体是训练无关或轻量训练的稀疏注意力与 mask 复用；虽可能使用 KV/cache，但没有把 feature cache/reuse 作为主要贡献。 |
| **MFlowAudio** | [2610.41852](https://arxiv.org/abs/2610.41852) | Stateful flow matching 的架构设计，cache 是流式状态机制的一部分，摘要没有把特征缓存作为独立加速方法。 |
| **DRAMA / Look Only When Needed** | [2611.16345](https://arxiv.org/abs/2611.16345) · [2610.36671](https://arxiv.org/abs/2610.36671) | 多模态 diffusion LM / VLM 的 token pruning 或 adaptive stopping，超出当前图像 / 视频 / 音频 DiT cache 主轴。 |
| **KV Cache Quantization for Diffusion Language Models** | [2610.39853](https://arxiv.org/abs/2610.39853) | 研究对象是 diffusion language model 的文本 KV 量化；本仓库暂不扩展 dLLM 专题。 |

## 状态与命名说明

- 日期采用 arXiv API 的 `published` 字段，不从编号前缀推断；例如 ReelCache 的首次提交日期是 2026-10-31，编号为 2611.09973。
- “公开仓库”仅表示仓库在本轮检查时可访问，不代表已运行、复现或验证论文结果；“待发布 / 未找到链接”也不推断代码不存在。
- AR 视频中的跨 chunk KV、移动端可复用 attention state 和硬件 temporal cache 纳入，是因为它们直接管理或复用生成中间状态；纯 kernel、纯并行和纯蒸馏仍按原有边界处理。
