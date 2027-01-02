---
title: "📚 AI 核心概念 · 学习路径（01–130 分组索引）"
description: "130 篇概念卡片没有目录。按主题分 8 组，标出前置与难度，给三条读法：实用派 / 工程派 / 研究派。"
pubDate: 2026-10-24
tags: ["索引", "学习路径", "ai-concepts"]
difficulty: "beginner"
series: "ai-concepts"
slug: "ai-concepts-study-path"
---

# AI 核心概念 · 学习路径

## 为什么有这一页

130 篇卡片是按天写下来的，编号顺序 ≈ 写作顺序，**不是学习顺序**。从首页点进来，看不出从哪篇开始、哪些篇需要前置知识。

这一页做三件事：**按主题分组、标出前置、给三条读法**。

读者画像是**会写代码的技术读者**（会 Python，知道 attention 大概在干什么）。想从零学 AI，从 A 组前三篇开始；只想把 AI 用好，可以跳过 D、E 两组 —— 它们讲的是模型内部和基础设施。

## 三条推荐路线

| 路线 | 给谁 | 顺序 | 篇数 |
|---|---|---|---|
| 🛠 实用派 | 产品 / 运营 / 独立开发者，想把 AI 用好 | A → B → F → H | 45 篇 |
| ⚙️ 工程派 | 做推理部署、要压成本 | A → C → D → F → H | 74 篇 |
| 🔬 研究派 | 读论文、做机制实验 | A → C → D → G → E | 92 篇 |

三条路线共用 A 组。C 组只有 13 篇，却是全部后续内容的地基 —— **跳过它，后面的名词会一直悬着**。

## 分组索引

### A · 入门地基（7 篇）

先把 Prompt / Token / Embedding / 温度的直觉建立起来。这组都能在半小时内读完。

- **前置**：无（会 Python、用过 ChatGPT 即可）
- **读完能回答**：为什么同一个模型别人用得比你好；为什么「字数」和 token 不是一回事。

- [01 · Prompt：为什么同一模型，别人的效果是你的十倍？](/blog/posts/ai-concepts-01-prompt/) · *入门*
- [02 · Token：AI眼中的文字长什么样？](/blog/posts/ai-concepts-02-token/) · *入门*
- [03 · LLM：大语言模型到底在做什么？](/blog/posts/ai-concepts-03-llm/) · *入门*
- [04 · Embedding：如何把文字变成数字？](/blog/posts/ai-concepts-04-embedding/) · *入门*
- [05 · Temperature：AI的创意旋钮怎么调？](/blog/posts/ai-concepts-05-temperature/) · *入门*
- [16 · 流式输出 Streaming：AI为什么一个字一个字蹦出来？](/blog/posts/ai-concepts-16-streaming/) · *入门*
- [74 · 同一段中文，cl100k 要 1.36 个 token，o200k 刚好 1.00：英文这两年一步没动](/blog/posts/ai-concepts-74-tokenizer-fertility/) · *进阶*

### B · 应用层：把模型变成产品（11 篇）

不碰模型内部，只谈怎么用它：检索、工具调用、结构化输出、上下文管理。日常工程收益最大的一组。

- **前置**：A 组（会写 prompt、调过 API）
- **读完能回答**：RAG 什么时候救不了幻觉；工具调用与 MCP 的真实边界在哪。

- [06 · RAG：让AI不再胡说八道的外挂知识库](/blog/posts/ai-concepts-06-rag/) · *进阶*
- [09 · Fine-tuning：花小钱办大事的模型定制](/blog/posts/ai-concepts-09-finetuning/) · *进阶*
- [10 · Agent：让AI自己动手干活](/blog/posts/ai-concepts-10-agent/) · *进阶*
- [11 · Chain of Thought 思维链——让AI学会「慢思考」](/blog/posts/ai-concepts-11-chain-of-thought/) · *进阶*
- [12 · Function Calling：让AI学会「打电话」调用外部工具](/blog/posts/ai-concepts-12-function-calling/) · *硬*
- [13 · MCP：给AI装上「万能插头」](/blog/posts/ai-concepts-13-mcp/) · *硬*
- [14 · Context Window：AI的「短期记忆」极限](/blog/posts/ai-concepts-14-context-window/) · *进阶*
- [15 · Tokenization：AI是怎么「读懂」人类文字的？](/blog/posts/ai-concepts-15-tokenization/) · *进阶*
- [17 · 结构化输出：怎么让AI的回答变成程序能读的数据？](/blog/posts/ai-concepts-17-structured-output/) · *入门*
- [61 · 约束解码把 JSON 合法率从 0 拉到 100%，严格合规率还是 0——它只买得到语法](/blog/posts/ai-concepts-61-constrained-decoding/) · *硬*
- [62 · 把 24 轮会话压掉 82%：20 条事实全活着，3 个「为什么」一个没剩](/blog/posts/ai-concepts-62-context-compaction/) · *进阶*

### C · 架构原理：它为什么能工作（13 篇）

Attention / Transformer / 位置编码 / 注意力打分的尺度 / 归一化统计量取自哪里（BatchNorm 跨样本、LayerNorm 减均值、RMSNorm 只除均方根） / 稀疏注意力窗口的真实跨度 / 深堆叠为什么秩塌缩 / 线性注意力的固定状态与 delta 写入规则 / 一层线性注意力恰好等于一步梯度下降 / 注意力与输出 logit 的三种闸门（qk-norm 的 √d 上界、softcap 的 ±C 压缩、z-loss 只钉 log Z=0）。读 D、E、G 之前必须先过这组，否则后面全是名词。

- **前置**：A 组 + 线性代数（向量、矩阵乘）
- **读完能回答**：注意力在算什么；为什么位置需要编码进向量。

- [07 · Attention：Transformer的灵魂机制](/blog/posts/ai-concepts-07-attention/) · *硬*
- [08 · Transformer：改变一切的架构](/blog/posts/ai-concepts-08-transformer/) · *硬*
- [26 · 旋转位置编码 RoPE：为什么转一下向量，比加一个位置更管用](/blog/posts/ai-concepts-26-rope/) · *进阶*
- [77 · q/k 的范数漂到 3 倍，注意力就从看 80 个键塌成看 2 个：QK-norm 修的是什么](/blog/posts/ai-concepts-77-qk-norm-attention-entropy/) · *硬*
- [82 · 残差流 24 层胖了 3.09 倍、梯度只差 1.36 倍：Pre-LN 用「后段层越写越轻」换稳定，Post-LN 反过来——流被钉死在 16.0，梯度跨 3.07 倍](/blog/posts/ai-concepts-82-prenorm-postnorm/) · *硬*
- [89 · 改一个样本，同批另外 7 个的输出变了 53%：BatchNorm 把 batch 焊成一根绳，LayerNorm 精确为 0](/blog/posts/ai-concepts-89-batchnorm-vs-layernorm/) · *进阶*
- [97 · 131K 的感受野要走 32 跳，每跳衰减一千倍：滑动窗口的跨度是理论上限，不是有效距离](/blog/posts/ai-concepts-97-sliding-window-attention-reach/) · *硬*
- [98 · 一次并行解 10 个 token，联合分布差 19 个 nats：单 token 边缘全对，不等于语言模型对了](/blog/posts/ai-concepts-98-masked-diffusion-parallel-decoding/) · *硬*
- [113 · 4 层纯注意力把 64 个 token 压成同一个向量：残差连接保住 8.4 维，1/√L 缩放才把余弦按在 0.016](/blog/posts/ai-concepts-113-attention-rank-collapse/) · *硬*
- [119 · 线性注意力的 16×16 状态：64 条唯一键值对和式写入还剩 57.6%，Delta 规则只剩 28.9%；同一批 key 反复覆盖时它把召回从 37.8% 拉到 93.7%](/blog/posts/ai-concepts-119-linear-attention-delta-rule/) · *硬*
- [124 · 一层线性注意力 = 一步梯度下降：构造误差 1.8e−16，训练 8000 步后它自己学出 η=0.485（闭式解 0.485），MSE 停在 7.999 而最小二是 0.000](/blog/posts/ai-concepts-124-in-context-gradient-descent/) · *硬*
- [125 · 「logit 太大」是两种病，三种闸门治的不是同一件事：z-loss 把 log Z 从 30.36 拉回 0.14 却不动间距（60.92 对 61.33，准确率都是 0.9845），attention softcap(50) 在 256 倍漂移下把 0.04 bits 的 one-hot 换成 8.46 bits 近均匀，L2 压掉间距、ECE 从 0.039 涨到 0.331](/blog/posts/ai-concepts-125-logit-softcap-zloss/) · *硬*
- [126 · 均值减法不是白做：每样本把通道整体抬 10，RMSNorm 的输出方向偏了 84.3°（余弦 0.0998），LayerNorm 最大差 4e-15 纹丝不动；可这条方向里装着信号时，删它的学生被 0.848 封顶，留它的能到 0.936](/blog/posts/ai-concepts-126-layernorm-rmsnorm/) · *硬*

### D · 推理效率：省显存、省时间（27 篇）

全系列最硬的一组。三条线：量化（权重 / 激活 / KV，含训练时量化与 GPTQ 的 H⁻¹ 误差补偿）、调度（PagedAttention、prefix caching、chunked prefill、P/D 分离、split-K、GQA、MLA、SLO 下的 goodput 容量规划）、剪枝（非结构化 / 2:4 / Wanda）、专家并行的批量代价（MoE 的容量因子与路由偏置），以及推理数值的确定性账（归约顺序 vs 舍入精度、翻转与 top-2 gap）。

- **前置**：C 组（必须）
- **读完能回答**：一个 token 的 KV 值多少显存；为什么 decode 是带宽瓶颈；为什么量化权重大体免费、量化激活丢 3 个 bit；为什么剪掉一半权重不会让推理变快。

- [20 · 专家混合 MoE：671B 参数只算 37B——我把 4 个专家塞进 numpy，看它们怎么分工](/blog/posts/ai-concepts-20-moe/) · *进阶*
- [21 · 量化 Quantization：把 16 位压成 4 位，模型凭什么还能用](/blog/posts/ai-concepts-21-quantization/) · *进阶*
- [22 · KV 缓存 KV Cache：一个 token 值多少显存，GQA/MQA/MLA 到底在省什么](/blog/posts/ai-concepts-22-kv-cache/) · *进阶*
- [23 · 投机解码 Speculative Decoding：小模型抢答、大模型判卷，账到底怎么算](/blog/posts/ai-concepts-23-speculative-decoding/) · *进阶*
- [29 · FlashAttention 分块注意力：拆成块算逐元素误差仍是 2.6e-16，显存从 128MB 掉到 96KB；可少写一行 rescale 校正，输出直接错掉 95.6%](/blog/posts/ai-concepts-29-flash-attention/) · *进阶*
- [30 · GQA 分组查询注意力：KV cache 从 64 GiB 砍到 16 GiB，把 K/V 头复制给整组 q 头逐元素误差精确为 0；均值池化转换相对误差 94.1%](/blog/posts/ai-concepts-30-grouped-query-attention/) · *进阶*
- [31 · 连续批处理 + PagedAttention：128 条请求 makespan 从 6093 步降到 2272 步（2.68x），KV cache 内部碎片从 60.9% 压到 0.81%，并发数从 2 条提到 6 条](/blog/posts/ai-concepts-31-paged-attention-and-continuous-batching/) · *进阶*
- [32 · 前缀缓存：共享的 2048 token 系统提示词把 prefill 从 599,534 token 砍到 35,182（省 94.1%），但把时间戳写在提示词开头就归零](/blog/posts/ai-concepts-32-prefix-caching/) · *进阶*
- [34 · 混合精度：FP16 的动态范围只有 40 个 2 的幂，一个 8 层网络的梯度就能把它吃光；loss scale 的可用区间只剩 2^16..2^21 这六个比特宽](/blog/posts/ai-concepts-34-mixed-precision/) · *进阶*
- [40 · 分块预填充：最大 ITL 恰好等于「固定开销 + chunk」——尾延迟是一张可以按 chunk 定价的价目表](/blog/posts/ai-concepts-40-chunked-prefill/) · *进阶*
- [41 · P/D 分离：把 prefill 从解码机器上搬走，ITL 从 430 掉到 21——账单换成了两个数字](/blog/posts/ai-concepts-41-pd-disaggregation/) · *进阶*
- [42 · 解码策略：greedy / beam / top-k / top-p —— 同一批 logits，五种花法，账都在细节里](/blog/posts/ai-concepts-42-decoding-strategies/) · *进阶*
- [47 · Multi-head Latent Attention（MLA）：把 KV 压成一个潜向量，代价是你得先学会那个子空间](/blog/posts/ai-concepts-47-multi-head-latent-attention/) · *硬*
- [56 · KV Cache 量化：K 按通道、V 按 token，这个不对称值 3.7 倍](/blog/posts/ai-concepts-56-kv-cache-quantization/) · *硬*
- [58 · 同一个 INT8，压在权重上 42.7 dB，压在激活上 24.5 dB——255 个格子，普通通道只用到 9 个](/blog/posts/ai-concepts-58-activation-outliers/) · *硬*
- [59 · 剪掉 50% 的权重只掉 2.75 个点，可同样的稀疏矩阵在我机器上慢了 34 倍](/blog/posts/ai-concepts-59-pruning-2to4/) · *进阶*
- [69 · 132 个 SM 里只有 8 个在干活：16 路 split-K 把 decode 这一层按带宽模型从 2644 µs 压到 169 µs，而合并时忘一次 exp 重标，针尖场景直接错 96.5%](/blog/posts/ai-concepts-69-split-k-flash-decoding/) · *硬*
- [72 · KV cache 砍到 20%：注意力峰值一个没丢，晚到的那条事实回收率 0.000](/blog/posts/ai-concepts-72-kv-cache-eviction/) · *硬*
- [85 · 同一个 int3 格点：训练后量化 91.6%，训练时量化 99.9%——而 int2 只把崩到 50.0% 的模型捞回 89.3%，且 QAT 的权重误差比 PTQ 更大却更准](/blog/posts/ai-concepts-85-qat-ste/) · *硬*
- [91 · 吞吐 6.37 req/s 的那档 goodput 是 0.00，吞吐 5.21 那档是 5.21：容量指标该换成「达标的请求数」](/blog/posts/ai-concepts-91-goodput/) · *进阶*
- [96 · batch=1 时 256 个专家只醒了 8 个：MoE 的负载均衡是批大小的函数](/blog/posts/ai-concepts-96-moe-load-is-function-of-batch/) · *硬*
- [99 · 早退砍掉 30% 的 FLOPs，batch 32 的延迟反而涨 1.8%：decode 卡在读权重，不在做算术](/blog/posts/ai-concepts-99-early-exit-batch-latency/) · *进阶*
- [103 · 只剩 416 个权重：回退初值 0.8483，随机初值 0.5533——可把这张掩码换条链选出来，回退只剩 0.5317](/blog/posts/ai-concepts-103-lottery-ticket-rewind/) · *进阶*
- [107 · 多 token 预测：主头精度原地不动，吞吐从 5 倍掉到 1.4 倍](/blog/posts/ai-concepts-107-multi-token-prediction-throughput/) · *进阶*
- [110 · 0.6% 的通道放大 12 倍，INT4 的输出误差降 11 倍——同样的倍数随便放大，误差反而恶化 1.41 倍](/blog/posts/ai-concepts-110-awq-salient-channels/) · *进阶*
- [114 · 权重误差涨 1.36 倍、输出误差降 3.28 倍：GPTQ 把 4-bit 舍入误差搬进 H⁻¹ 的平方向——去掉阻尼，同一层直接错 586 倍](/blog/posts/ai-concepts-114-gptq-hessian-compensation/) · *进阶*
- [122 · 同一个 prompt 跑两遍：8 路 split-K 把 logit 挪了 0.65 个 unit roundoff（6e-7），256 个位置 0 翻转；换成 bf16 存权重+激活差 4.1e-3、是 fp16 的 7.91 倍（尾数算出来正好 8 倍）](/blog/posts/ai-concepts-122-inference-determinism-error-budget/) · *硬*

### E · 训练与对齐：怎么改模型（32 篇）

数据去重、微调、蒸馏、偏好对齐、分布式训练、批大小与梯度噪声、优化器、μP 宽度缩放与学习率迁移、激活重算、算力预算与参数/token 配比、学习率调度（余弦 vs WSD）、训练末段的权重平均（SWA / EMA）、标签平滑的置信度锚、KL 两个方向（zero-avoiding / zero-forcing）与 RLHF 三个 KL 估计器、RLVR 的 pass@k 边界账（pass@1 涨、base 在大 k 反超）、SFT 损失的分母（token 平均 / 序列平均 / 梯度累积的朴素平摊），以及「学了新的忘了旧的」。

- **前置**：C 组
- **读完能回答**：LoRA 省的是什么；DPO 为什么可能让正确答案变少；20 token/param 到底是谁写的；小宽度上调出的学习率为什么搬不到大宽度。

- [24 · LoRA 低秩适配：冻结大模型，只训一个薄薄的增量](/blog/posts/ai-concepts-24-lora/) · *进阶*
- [25 · 知识蒸馏：小模型怎么学到老师没说出口的判断](/blog/posts/ai-concepts-25-knowledge-distillation/) · *进阶*
- [27 · 对齐 RLHF 与 DPO：偏好差越训越大，为什么模型的正确答案却掉到只剩 10%](/blog/posts/ai-concepts-27-rlhf-dpo/) · *进阶*
- [28 · GRPO 组相对策略优化：减均值把梯度方差砍到一半，可模型答对的那 27% 的题上优势恒等于 0](/blog/posts/ai-concepts-28-grpo/) · *进阶*
- [35 · 分布式训练：三种并行各切一刀，ZeRO 切的是第四个东西——每张卡上那份完整复制品](/blog/posts/ai-concepts-35-distributed-training/) · *进阶*
- [48 · Model Merging（模型合并）：把两个微调模型加起来，你拿不到两个专家](/blog/posts/ai-concepts-48-model-merging/) · *硬*
- [49 · LoRA 合并：低秩的 delta 没有让合并变划算，只让它变便宜](/blog/posts/ai-concepts-49-lora-merging/) · *硬*
- [53 · 灾难性遗忘：先学 A 再学 B，A 的损失从 0.0002 涨到 5.79](/blog/posts/ai-concepts-53-catastrophic-forgetting/) · *硬*
- [63 · 去重召回最高只到 0.463，而「完全相同」的副本一直是 1.000——我把 LSH 的 b×r 调了八组](/blog/posts/ai-concepts-63-corpus-dedup-minhash/) · *硬*
- [67 · 梯度矩阵条件数 155，正交化后 1.7：Muon 省一半算力的机制在这](/blog/posts/ai-concepts-67-muon/) · *硬*
- [70 · 把 128K 上下文切成 8 段：单卡 KV 从 40 GiB 掉到 5 GiB，输出误差 3.3e-16，环形通信只占计算的 6.7%](/blog/posts/ai-concepts-70-ring-attention/) · *硬*
- [71 · 激活重算：24 MiB 压到 6 MiB 只多 33% 算力，可 dropout mask 一重抽，梯度就偏了 6.7%](/blog/posts/ai-concepts-71-gradient-checkpointing/) · *硬*
- [73 · 一批脏标签让 loss 停在对照的 10.4 倍：梯度尖峰真正的账单记在 Adam 的 v 里](/blog/posts/ai-concepts-73-loss-spike-adam/) · *硬*
- [75 · 奖励模型分数从 4.45 涨到 9.31，真实有用度在第 2 步就到顶了](/blog/posts/ai-concepts-75-reward-model-overoptimization/) · *进阶*
- [76 · lr=0.3 时 Adam 的第一步就把参数搬走 44%：eval loss 从 0.77 升到 1.83](/blog/posts/ai-concepts-76-adam-first-step-warmup/) · *进阶*
- [78 · INT8 把 99.5% 的梯度压成 0，FP8 只丢 3.8%：8 个 bit 怎么分给指数和尾数](/blog/posts/ai-concepts-78-fp8-block-scaling/) · *硬*
- [79 · 把自己的输出喂回去 12 代：词表从 518 缩到 132，尾部占比却一直是 6%](/blog/posts/ai-concepts-79-model-collapse/) · *硬*
- [80 · bs=64 时 81% 的前向 token 是补零；打包把这笔账省回来，但要先补上跨文档边界掩码](/blog/posts/ai-concepts-80-sequence-packing/) · *进阶*
- [81 · batch 从 32 加到 2048：步数少 13.6 倍，样本多花 4.7 倍——免费区间到 128 就断了，切断它的是 B_noise=257](/blog/posts/ai-concepts-81-critical-batch-size/) · *硬*
- [83 · λ 从 0.001 调到 100，参数走的还是同一条路：第 87 步过零、翻 3 次符号——Adam 的 L2 项被 1/√v̂ 吃掉了，同样的 λ=0.1 下，低梯度那 4 个权重只长到真值的 0.181，高梯度那 4 个到 0.959](/blog/posts/ai-concepts-83-decoupled-weight-decay/) · *硬*
- [87 · 改一条事实，同一主语的另外 7 条事实 cosine 从 0.92 掉到 0.64；串行批量编辑 20 条只有最后一条生效](/blog/posts/ai-concepts-87-model-editing-rome/) · *硬*
- [88 · 同样的算力，论文自己的拟合式给出的最优解是 32B 参数配 3.0T token——不是 20 token/param](/blog/posts/ai-concepts-88-compute-optimal-scaling/) · *硬*
- [94 · 余弦退火写死了训练长度：WSD 给中间 checkpoint 补 200 步退火拿到 0.0197，从头跑 2200 步余弦是 0.0451](/blog/posts/ai-concepts-94-wsd-lr-schedule/) · *硬*
- [108 · 删掉 64 条投毒样本：闭式解 0.06 毫秒复原，两层 MLP 拿 10 个点准确率去换](/blog/posts/ai-concepts-108-machine-unlearning/) · *进阶*
- [111 · 末段权重平均：同一条轨迹上 0.320→0.252，换成两个初值就 0.325→0.672](/blog/posts/ai-concepts-111-weight-averaging-basin/) · *进阶*
- [112 · 秩 1 的 LoRA 追平全量微调：0.877 对 0.878，秩加到 32 多花 32 倍参数换来 0.000](/blog/posts/ai-concepts-112-lora-rank-saturation/) · *进阶*
- [115 · 模型先学会干净的 1600 条，再去背 400 条错标：等它背完，测试集从 97.9% 掉到 79.6%](/blog/posts/ai-concepts-115-label-noise-memorization/) · *进阶*
- [116 · 宽度 32→512：标准参数化下一步 Adam 就把 logits 挪了 12.5 倍，最优学习率跟着挪 10 倍；μP 把两步压到 1.7 / 3.3 倍](/blog/posts/ai-concepts-116-mup-width-lr-transfer/) · *硬*
- [120 · 把正确类目标从 1.00 压到 0.91：置信度被钉在 0.90 以下，干净数据上 ECE 从 0.018 涨到 0.168，20% 噪声上从 0.207 降到 0.033](/blog/posts/ai-concepts-120-label-smoothing-ceiling/) · *硬*
- [123 · 同一个双峰老师，KL 的两个方向交出两个学生：正向 s=3.166 摊在中间、反向 m=−2.98 只学一个峰，另一座峰的密度只剩 7.7e-8](/blog/posts/ai-concepts-123-kl-direction-mode-seeking/) · *硬*
- [127 · RLVR 把 pass@1 从 14.6% 抬到 50.8%，却把 pass@64 从 93.7% 打到 52.9%：它没造出新解法，只是把 48 个策略的熵从 3.59 压到 0.065](/blog/posts/ai-concepts-127-rlvr-passk-entropy/) · *硬*
- [130 · 同一批数据、同一个「token 平均」名号：梯度累积按 micro-batch 平摊后模型偏好长答的概率从 0.94 变成 0.13](/blog/posts/ai-concepts-130-sft-loss-normalization/) · *硬*

### F · 检索与调度：系统层（13 篇）

向量检索、重排、缓存、路由、分块边界。B 组讲「怎么用」，这组讲「怎么撑住量」。

- **前置**：B 组
- **读完能回答**：ANN 的召回上限被什么写死；语义缓存的命中率换来了什么代价；32 倍压缩为什么能不掉召回。

- [36 · 向量检索与 ANN：IVF 的召回上限被探针覆盖率写死，PQ 的 21 倍压缩得用一层重排赎回](/blog/posts/ai-concepts-36-vector-search-ann/) · *进阶*
- [37 · 重排序：重排后的 R@1 被池内命中率逐格锁死，而 LLM 当重排器把正确文档从第 1 位压到了第 5 位](/blog/posts/ai-concepts-37-reranking/) · *进阶*
- [38 · 语义缓存：命中率从 33% 提到 88%，代价是每 5 条命中 1 条错答——错答按 12 倍计价时，最优阈值停在哪](/blog/posts/ai-concepts-38-semantic-caching/) · *进阶*
- [39 · 模型路由：思考模式在易题上贵 8 倍、在难题上只贵 1.4 倍——而那 25% 的差价卡在分类器的漏判率上](/blog/posts/ai-concepts-39-model-routing/) · *进阶*
- [55 · 混合检索：把 BM25 和一个瞎猜的检索器融合，nDCG 从 0.72 掉到 0.20](/blog/posts/ai-concepts-55-hybrid-retrieval/) · *硬*
- [60 · 砍到 8 维，标准 embedding 的 R@1 从 0.93 掉到 0.34，Matryoshka 还剩 0.52](/blog/posts/ai-concepts-60-matryoshka-embeddings/) · *进阶*
- [65 · 同一个专名，均值池化把它摊进 32 个 token 里：相关文档 0.8355，排在最强干扰项的 0.8546 之后；MaxSim 只多做 31 次点积，R@1 从 0.047 变成 1.000](/blog/posts/ai-concepts-65-late-interaction/) · *硬*
- [68 · 同样 16 字节：逐维取符号 R@10 只有 0.274，8 维联合学码本能到 0.625](/blog/posts/ai-concepts-68-product-quantization/) · *硬*
- [86 · 批大小 512 的 511 个负样本里，1.86 个本该是正样本：主题采样一倾斜，R@1 从 0.258 掉到 0.204，比 batch=32 还低](/blog/posts/ai-concepts-86-in-batch-negatives/) · *进阶*
- [90 · 2% 的租户过滤：后过滤的 recall@10 只有 0.024，而先过滤再暴力扫 401 条就是 1.000——还比 ANN 少扫 4 倍](/blog/posts/ai-concepts-90-metadata-filter-vector-search/) · *进阶*
- [92 · 9.2% 的答案句被切块劈成两半：话题命中 1.000、答案命中 0.908——overlap 加到 16 就封顶，32 只多 45% 索引和 0.32 的重复槽](/blog/posts/ai-concepts-92-chunking-boundary/) · *进阶*
- [95 · ef_search 从 10 加到 512：M=4 的图算了 1322 次距离才到 0.997，而 M=16 只算 272 次就是 0.993](/blog/posts/ai-concepts-95-hnsw-degree-vs-ef/) · *硬*
- [109 · 排序没坏、阈值全错：公共均值让余弦 0.8 的精确率只剩 29.8%](/blog/posts/ai-concepts-109-cosine-anisotropy-threshold/) · *进阶*

### G · 可解释与前沿机制（13 篇）

注意力汇、提示压缩、推理时计算、状态空间模型、长上下文外推、叠加态与 SAE、激活引导、无分类器引导（CFG）的目标分布偏移，以及流匹配与整流流的 reflow 少步采样（直度写进步数）、解释的忠实性（归因 / 删除 / 重训三套口径为什么互相打架）、影响函数与数据归因（一阶近似换掉 n 次重训，排序能用、绝对值不能信）。偏研究，但每篇都有可复现的最小实验。

- **前置**：C + D 组
- **读完能回答**：模型内部到底有没有「可读的方向」；哪些前沿机制的代价被宣传掩盖了。

- [43 · Attention Sink（注意力汇）：那 4 个没人读的 token，凭什么拿走一半的注意力](/blog/posts/ai-concepts-43-attention-sink/) · *硬*
- [44 · Prompt Compression（提示压缩）：你以为在省钱，它却在 16 倍处开始编数字](/blog/posts/ai-concepts-44-prompt-compression/) · *硬*
- [45 · Test-Time Compute（推理时计算扩展）：7 倍算力买回 +0.10，而天花板被一次温度 0 的调用钉死](/blog/posts/ai-concepts-45-test-time-compute/) · *硬*
- [46 · State Space Models（状态空间模型）：推理状态是常数，代价是你的记忆有上限](/blog/posts/ai-concepts-46-state-space-models/) · *硬*
- [50 · 长上下文外推：PI 就是把位置轴除以 8，其余手艺都在修补这个除法的副作用](/blog/posts/ai-concepts-50-context-extension/) · *硬*
- [51 · 叠加态与稀疏自编码器：5 个特征塞进 2 维，整齐长成了正五边形](/blog/posts/ai-concepts-51-superposition-sae/) · *硬*
- [54 · 激活引导：同一个方向向量，引导强度一样，改判率 1.37% 对 13.40%](/blog/posts/ai-concepts-54-activation-steering/) · *硬*
- [64 · 参数从 20 加到 600，测试误差 3.91 → 3.11；正好卡在 100 个（等于样本数）时是 332.88 —— 峰的坐标是样本量，不是模型大小](/blog/posts/ai-concepts-64-double-descent/) · *硬*
- [100 · 同一串 40 个 token 读第二遍，loss 从 6.60 掉到 0.036：两个注意力头就组出了上下文复制](/blog/posts/ai-concepts-100-induction-heads/) · *硬*
- [102 · 删掉占 40.5% 归因的那一列，iid 只掉 2.5 个点、OOD 反涨 14.7 个点](/blog/posts/ai-concepts-102-explanation-faithfulness/) · *进阶*
- [106 · guidance 从 1 加到 7，95% 的样本落到数据分布之外：CFG 换的是目标分布，不是提示强度](/blog/posts/ai-concepts-106-classifier-free-guidance/) · *硬*
- [128 · 整流流把 1 步 FID 从 378 打到 12.21：没换网络、没加步数，只是把「噪声走哪条路到哪个数据点」重新配了一遍](/blog/posts/ai-concepts-128-flow-matching-rectified/) · *硬*
- [129 · 一次 75×75 求解顶 360 次重训：影响函数把 12 条投毒点按「有害」排进前 12 的 10 条，Spearman 0.79](/blog/posts/ai-concepts-129-influence-functions/) · *硬*

### H · 评估与安全（14 篇）

幻觉、提示注入、数据投毒与后门、对抗样本（FGSM 与对抗训练）与成员推断、基准污染检测（n-gram 重叠的召回下限）、评测方法、生成式水印、置信度标定与共形预测的覆盖率保证、评审裁判自身的位置偏差，以及谄媚（结论随用户的反驳改口）。做产品上线前该读的一组。

- **前置**：B 组
- **读完能回答**：为什么「我测了 22 次没打进去」反而是危险信号；pass@k 的常见错法偏了多少；ECE 掉了 6.7 倍为什么不等于标定好了；为什么边际覆盖 90% 的集合里最难的类只有 80%；为什么 eps=0.1 的随机噪声无害、梯度符号方向却掉 18 个点；为什么 300 个成员的 loss 全在 0.1 以下、1% 假阳性下全局阈值却只剩 1 个；为什么 13-gram 重叠 1.000 的题改掉 5% 的词就掉到 0.509。

- [18 · 幻觉：AI为什么会一本正经地编出一篇不存在的论文？](/blog/posts/ai-concepts-18-hallucination/) · *入门*
- [19 · 提示注入：我拿 22 次真实攻击打自己，一次都没打进去——这才是最危险的地方](/blog/posts/ai-concepts-19-prompt-injection/) · *入门*
- [33 · 模型评测：pass@k 的无偏公式 vs 一个能偏出 9 个百分点的常见错法；LLM 裁判始终排在中间的那份答案只漂 0.5 分，挪到第一位的半对答案涨了 1.38 分](/blog/posts/ai-concepts-33-llm-evaluation/) · *进阶*
- [52 · 生成式文本水印：把词表随机涂绿一半，z 分数就自己长出来了](/blog/posts/ai-concepts-52-text-watermark/) · *硬*
- [57 · 温度标定把 ECE 压掉 6.7 倍，逐类偏差只掉 1.09 倍，argmax 一个没动](/blog/posts/ai-concepts-57-confidence-calibration/) · *硬*
- [66 · 噪声开到 8 倍，ε 从 15.6 降到 1.17，准确率只掉 2.6 个点；把训练砍成 1 轮去「省」预算，同样精度的 ε 反而涨到 3.54](/blog/posts/ai-concepts-66-dp-sgd/) · *硬*
- [84 · 同一个模型、同一份输出：token 准确率从 12.6% 平滑爬到 84.2%，精确匹配却在 0 附近趴了三个十进位——8 token 任务上 56% 的每 token 正确率只值 0.97%，斜率在 p=0.5 处被 p^L 放大 4.02 倍](/blog/posts/ai-concepts-84-emergence-metric-amplification/) · *硬*
- [93 · 24 次换序一次没改判，同一份注水答案的分数却从 9.0 掉到 6.9：裁判的位置偏差藏在分数里](/blog/posts/ai-concepts-93-llm-judge-position-bias/) · *进阶*
- [101 · 1% 的脏样本把触发词错判率推到 90.9%，干净准确率只掉 0.12 个点——按 loss 清洗，95.8% 的毒留了下来](/blog/posts/ai-concepts-101-data-poisoning-backdoor/) · *硬*
- [104 · 核集覆盖 82.3% 却标着 90%：共形预测用 500 个校准样本把它拉回 90.8%，集合从 1.7 涨到 2.5](/blog/posts/ai-concepts-104-conformal-prediction/) · *进阶*
- [105 · 12 道事实题重跑 4 次一次没被压动，20 道立场题翻了 54/80——谄媚只在没有标准答案的地方生效](/blog/posts/ai-concepts-105-sycophancy-flip/) · *进阶*
- [117 · eps=0.1 的梯度符号扰动把准确率从 83.3% 打到 64.8%，同幅度随机噪声是 83.5%：差的是方向，位移大 4.2 倍](/blog/posts/ai-concepts-117-adversarial-fgsm/) · *硬*
- [118 · 成员推断：全局 loss 阈值在 1% 假阳性下只抓到 0.3% 的成员，逐样本影子基线抓 6.6%——整体 AUC 反而从 0.774 掉到 0.736](/blog/posts/ai-concepts-118-membership-inference/) · *硬*
- [121 · 基准污染：13-gram 重叠在逐字照抄上是 1.000，每 20 个词换 1 个就掉到 0.509——窗口缩到 5-gram 能把改写题救回 0.512，代价是 180 道干净题 100% 被模板撞响](/blog/posts/ai-concepts-121-benchmark-contamination-ngram/) · *硬*

## 怎么追更

每天 09:00 一篇，编号连续（当前到 130，下一篇 131）。想顺藤摸瓜就读相邻编号 —— 同一天写的东西往往前后脚。

每篇的写法是一致的：**结论先写在标题里 → 一个可复现的最小实验 → 边界写在那句话里**。所有实验都在本机跑，不用 GPU、不调云 API，你照着代码能复现出同一批数字。

> 如果你走到某一篇发现「看不懂了」，那不是你的问题 —— 多数情况是前置那篇没读。按上面的组往回退一两篇，通常就通了。
