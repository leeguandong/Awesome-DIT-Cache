# 论文检索与更新记录：2026-12-26

本轮检索覆盖 2026-12-01 至 2026-12-26 首次提交的公开论文，目标是更新本仓库的 Diffusion / DiT feature cache、reuse、forecast 和 cache scheduling 索引。检索使用 arXiv 官方 API，查询式为：

```text
(all:diffusion OR all:"flow matching" OR all:DiT)
AND (all:cache OR all:caching OR all:reuse OR all:forecasting)
AND submittedDate:[202612010000 TO 202612262359]
```

标题、日期和摘要以 arXiv API 为准；论文中的机制和数字只在摘要明确给出或论文公开页面可核对时记录。代码状态是 2026-12-26 的公开检索结果，未运行论文实现，也未复现论文的速度或质量指标。

## 新增主表方法

| 方法 / 官方标题 | 首次提交 | arXiv | 粒度 / 策略 | 论文报告的代表结果 | 代码状态（2026-12-26） |
|---|---:|---|---|---|---|
| **HintCache / HINT** — *Skip Now, Correct Later: Hindsight Integration for Step-Skipping Diffusion Caching* | 12-01 | [2612.02624](https://arxiv.org/abs/2612.02624) | Step cache + hindsight correction | HINT 额外时间最多 1.4%；HintCache 最高 7×，同速比下 LPIPS 距离降低 1.5–7.2× | 未找到官方代码链接 |
| **LoopCache** — *Let the Loop Decide: Training-Free Loop-Guided Caching for Looped Diffusion Transformers* | 12-01 | [2612.02451](https://arxiv.org/abs/2612.02451) | Looped-DiT / velocity cache | 3.5×、4.8× 下保持原平均分数 99% 以上 | [wrecklong/LoopCache](https://github.com/wrecklong/LoopCache) |
| **AutoCache** — *AutoCache: Agent-Designed Caching for Image and Video Generation* | 12-02 | [2612.03856](https://arxiv.org/abs/2612.03856) | Training-free policy search | Qwen-Image-2.1、FLUX3-Image-Klein、Wan2.1 上 1.99–3.14× | 论文称将开源，尚未找到可确认的官方仓库 |
| **LiteCa** — *LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration* | 12-03 | [2612.06318](https://arxiv.org/abs/2612.06318) | AdaLN low-rank cache + correction | 特征缓存显存减少 90–99%，并报告速度与质量同步改善 | [samynhn/LiteCa](https://github.com/samynhn/LiteCa)；[project page](https://samynhn.github.io/LiteCa/) |
| **REVE** — *Region-Aware Velocity Extrapolation for Accelerated Image Editing* | 12-04 | [2612.07412](https://arxiv.org/abs/2612.07412) | Region × velocity reuse/forecast | Step1X-Edit、Boogu-Image-0.1-Edit、LongCat-Image-Edit 上 2.54–2.73× | 未找到官方代码链接 |
| **FRESH** — *Keeping Residual Caches Fresh to Track Full Attention in Sparse Diffusion Transformers* | 12-05 | [2612.08694](https://arxiv.org/abs/2612.08694) | Sparse attention residual cache | Wan2.1、HunyuanVideo、MiniMax-H3 上 1.47–1.71× denoising；PSNR 比 MC-Sparse 高 1.02–2.41 dB | 未找到官方代码链接 |
| **AVCache** — *Cross-Modal-Aware Diffusion Caching for Fast Audio-Video Generation* | 12-07 | [2612.11383](https://arxiv.org/abs/2612.11383) | Audio-video cross-modal cache | LTX-2 / Ovi；缓存 video stream，同时每步计算 audio 以保持 V2A 条件，摘要称质量和同步几乎无损 | 未找到官方代码链接 |
| **DuoCache** — *Sparse Evaluation Grid Caching for Accelerating Diffusion Models* | 12-12 | [2612.19733](https://arxiv.org/abs/2612.19733) | ODE evaluation-grid scheduling | 在线按 velocity drift 选节点，并在目标计算预算下联合选择节点与多步积分 | 未找到官方代码链接 |
| **RACE** — *Refresh-Anchored Cache for Diffusion Acceleration* | 12-14 | [2612.21869](https://arxiv.org/abs/2612.21869) | Refresh-anchored forecast + integral correction | FLUX.1-dev、Wan2.1、HunyuanVideo、MiniMax-H3 上报告 SOTA latency–fidelity trade-off；无需额外网络计算或调参 | [ysng123/RACE](https://github.com/ysng123/RACE) |
| **CoLE** — *Coordinated Learning and Evolution of Acceleration Policies for Video Diffusion* | 12-03 | [2612.05037](https://arxiv.org/abs/2612.05037) | Hybrid policy（resolution + sparse attention + reuse） | Wan2.1 上 5.91× / 6.59×，VBench 下降小于 0.2；迁移到 CogVideoX-2B、Wan2.2-TI2V-5B | [Atsusawa/CoLE](https://github.com/Atsusawa/CoLE)；[project page](https://atsusawa.github.io/CoLE/) |
| **PACE** — *Phase-Dispersion-Aware Cache Scheduling for Accelerating Diffusion Models* | 12-17 | [2612.29356](https://arxiv.org/abs/2612.29356) | Spectral phase-aware anchor schedule | FLUX.1-dev、SiT-XL/2、Wan2.1、HunyuanVideo；视频与 SeaCache 同延迟时 PSNR 提高 6.5–13.6 dB | 未找到官方代码链接 |
| **PRICE** — *Propagation-Risk-Informed Dynamic Diffusion Caching under Exact Compute Budgets* | 12-20 | [2612.33015](https://arxiv.org/abs/2612.33015) | Downstream propagation-risk scheduling | FLUX.1-dev 5.24×、Qwen-Image 6.87×、Wan2.1 3.49× | [Westlake-AGI-Lab/PRICE](https://github.com/Westlake-AGI-Lab/PRICE) |
| **OptLoop** — *Joint Step-and-Loop Allocation for Looped Diffusion Transformers* | 12-17 | [2612.28420](https://arxiv.org/abs/2612.28420) | Offline DP over step skip × loop count | Looped-DiT 保持 full depth 时 4.1×；紧预算下最高 10× | 未找到官方代码链接 |
| **HoltSeer** — *Exponential Smoothing for Robust Cache-then-Forecast in Highly Accelerated Diffusion Sampling* | 12-21 | [2612.34558](https://arxiv.org/abs/2612.34558) | Cache-then-forecast（level + trend） | FLUX.1-dev、Qwen-Image、Wan2.1；大间隔下相对已有 cache baseline 提高 reference fidelity | [Alibaba-VELLDEPTH/HoltSeer](https://github.com/Alibaba-VELLDEPTH/HoltSeer) |
| **Policy Forcing** — *Learning KV Cache Masking Policy for AR Video Generation* | 12-02 | [2612.03240](https://arxiv.org/abs/2612.03240) | AR video frame-KV masking policy | 用反事实 MDP 学习逐步屏蔽历史帧，改善长视频时间一致性，并可迁移到其他生成器 | 未找到官方代码链接 |

## 关键趋势

- **误差控制从“刷新”走向“事后校正”**：HintCache 用后续精确输出回算已跳过区间，RACE 把 refresh step 作为前后双向锚点，二者都直接针对累计 drift，而不是只改变触发阈值。
- **调度目标从局部差异变成最终输出风险**：PRICE 显式估计局部误差经 solver 和剩余轨迹传播后的影响；PACE 则用 clean-signal 的频域相位弯曲速度放置 anchors，说明“相邻 feature 很像”不足以保证结构安全。
- **缓存对象开始适配模态和存储约束**：AVCache 将 audio 每步重算、video 选择性缓存；LiteCa 把 AdaLN 调制压成可调 rank；FRESH 用 head-wise probe 分配 refresh 预算并缩小 residual。
- **自动化策略搜索成为新的系统层方向**：AutoCache 用离线 LLM 搜索单 backbone policy；CoLE 进一步联合 resolution、sparse attention 和 reuse，并在完整轨迹上演化规则。部署阶段不再调用 LLM，但这些工作依赖离线搜索或校准，不能标成纯规则零配置。

## 相邻工作与收录边界

以下工作在本轮检索中确认，但没有加入主表：

| 工作 | 处理 |
|---|---|
| **CacheFlow** ([2612.38695](https://arxiv.org/abs/2612.38695)) | cache 是核心组件，但与 few-step policy distillation 联合训练；保留为“训练依赖的相邻方法”，不与 training-free 结果混排。 |
| **Draft the Gap** ([2612.26392](https://arxiv.org/abs/2612.26392)) | 训练 Draft Head 预测噪声响应，属于 learnable predictor；摘要报告 22.7% 平均时间下降，但不属于免训练 cache。 |
| **StudentProbe** ([2612.10628](https://arxiv.org/abs/2612.10628)) | 评测协议而非新的 cache 算法；其结论是 teacher 上校准的 cache 不能直接迁移到 distilled student。 |
| **TES-Attn** ([2612.39026](https://arxiv.org/abs/2612.39026)) | 主要贡献是 training-free sparse attention；block caching 只是组合项，按仓库边界放在稀疏注意力邻域。 |
| **HyLin** ([2612.41283](https://arxiv.org/abs/2612.41283)) | 主要是训练得到的 hybrid attention architecture，视频 DiT 结果不以 feature cache 为核心。 |
| **REPRISE / TideCache** ([2612.34146](https://arxiv.org/abs/2612.34146), [2612.26137](https://arxiv.org/abs/2612.26137)) | 研究对象是 diffusion language model 的长上下文 KV；本仓库暂不扩展 dLLM 专题。 |
| **CausalCache / PipeKV** ([2612.36088](https://arxiv.org/abs/2612.36088), [2612.37657](https://arxiv.org/abs/2612.37657)) | 研究对象是机器人 diffusion policy / VLA 推理，保留为扩展方向，不并入图像、视频、音频 DiT 主表。 |
| **StreamRender-H3** ([2612.39090](https://arxiv.org/abs/2612.39090)) | 系统使用 static-context KV 和 AdaLN cache，但主要贡献是蒸馏、VAE 与服务系统；不把端到端系统收益归给 cache。 |

## 代码与数字口径

- “未找到官方代码链接”只描述本轮公开检索结果，不推断代码不存在或不会后续发布。
- 论文报告的 speedup、denoising latency、FLOPs、显存压缩和服务吞吐分别保留原口径，不互相换算；没有统一倍数的工作不填推测值。
- 本轮没有运行任何论文实现或复现结果。下一步若要更新工程 baseline，优先选择有公开代码且与现有 FLUX / Wan2.1 测试栈兼容的 **RACE、PRICE、HoltSeer、LiteCa、LoopCache、CoLE**，再用同一硬件和相同 NFE 重测。
