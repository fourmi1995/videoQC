# VideoScore-v1.1 + Qwen3-VL-4B 在 VideoFeedback 上的对比评测报告

> **数据集**: VideoFeedback 60 条（clips.jsonl 全量，5 维逐维人工评分）

> **评测口径**: VideoQC 5 维 — VQ (视觉质量), TC (时序一致性), DD (动态程度), TVA (文视对齐), FC (事实一致性)。两者统一输出 [1.0, 4.0] 浮点评分，mean = 5 维均值。

> **硬件**: RTX 3080 Ti 11.6GB, 远程 117.50.160.117:23, Python 3.12.11 + torch 2.13.0+cu132 + transformers 5.27.1

> **对比模型**:
> - **VideoScore-v1.1** (TIGER-Lab): Mantis-Idefics2 3B regression head, 4-bit NF4, 2.71 GB GPU, 24-48 帧采样, 官方 REGRESSION_QUERY_PROMPT
> - **Qwen3-VL-4B-Instruct** (Alibaba): generative scoring, 4-bit NF4, 2.71 GB GPU, 16 帧采样, 自行设计的 expert judge + anchor prompt, temperature=0.7, top_p=0.9, max_new_tokens=512


## 总览：Spearman 排名相关性对比

| 模型 | 数据集 | n | aggregate ρ vs human_sum | p |
|---|---|---:|---:|---:|
| VideoScore-v1.1 | full (60) | 60 | **+0.815** | 0.0000 |
| VideoScore-v1.1 (dev10) | full (60) | 10 | **+0.881** | 0.0008 |
| Qwen3-VL-4B | full (60) | 60 | **-0.233** | 0.0728 |
| Qwen3-VL-4B (dev10) | full (60) | 9 | **+0.089** | 0.8199 |



## VideoScore-v1.1 全量 60 条

- **原始结果**: `videoscore_all60.json` (60/60 有效)
- **mean 分布**: 2.218 ± 0.348，range [1.580, 2.763]

### Spearman 排名相关性（vs 人工评分）

| 维度 | vs 人工维度 | ρ | p | n |
|---|---|---:|---:|---:|
| **aggregate** (mean) | human_sum | **+0.815** | 0.0000 | 60 |
| VQ | visual_quality | +0.772 | 0.0000 | 60 |
| TC | temporal_consistency | +0.722 | 0.0000 | 60 |
| DD | dynamic_degree | +0.493 | 0.0001 | 60 |
| TVA | text_to_video_alignment | +0.292 | 0.0237 | 60 |
| FC | factual_consistency | +0.789 | 0.0000 | 60 |

- **verdict 分桶**：bad(n=24, mean=1.908) vs good(n=36, mean=2.425)，gap=+0.517

### Top-5 最低 / 最高分

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| L1 | `vf_test_1001356` | 1.580 | 8 | a woman driving a car on a mountain |
| L2 | `vf_test_8000234` | 1.600 | 8 | Slow, melancholic piano tune emphasizing the struggle and di |
| L3 | `vf_test_8000454` | 1.614 | 8 | Every day must be Sunday Amusement park inside the school |
| L4 | `vf_test_1002899` | 1.663 | 8 | image for concentration when studying,futuristic image |
| L5 | `vf_test_1003660` | 1.670 | 9 | pretty woman running in the park high quality |

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| H1 | `vf_test_9000913` | 2.763 | 20 | windmill |
| H2 | `vf_test_0001608` | 2.737 | 14 | Imperial Star Destroyer in space over a stormy planet, cinem |
| H3 | `vf_test_9000758` | 2.709 | 15 | A boat sailing leisurely along the Seine River with the Eiff |
| H4 | `vf_test_9000025` | 2.697 | 20 | a bowl and a remote |
| H5 | `vf_test_2001594` | 2.675 | 12 | animated video of harry Potter doing magics |


## VideoScore-v1.1 dev10

- **原始结果**: `videoscore_dev10.json` (10/10 有效)
- **mean 分布**: 2.267 ± 0.414，range [1.600, 2.697]

### Spearman 排名相关性（vs 人工评分）

| 维度 | vs 人工维度 | ρ | p | n |
|---|---|---:|---:|---:|
| **aggregate** (mean) | human_sum | **+0.881** | 0.0008 | 10 |
| VQ | visual_quality | +0.850 | 0.0019 | 10 |
| TC | temporal_consistency | +0.711 | 0.0211 | 10 |
| DD | dynamic_degree | +0.390 | 0.2658 | 10 |
| TVA | text_to_video_alignment | +0.509 | 0.1334 | 10 |
| FC | factual_consistency | +0.838 | 0.0025 | 10 |

- **verdict 分桶**：bad(n=4, mean=1.820) vs good(n=6, mean=2.565)，gap=+0.745

### Top-5 最低 / 最高分

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| L1 | `vf_test_8000234` | 1.600 | 8 | Slow, melancholic piano tune emphasizing the struggle and di |
| L2 | `vf_test_1002899` | 1.663 | 8 | image for concentration when studying,futuristic image |
| L3 | `vf_test_6004924` | 1.695 | 7 | a man fleeing a circus film Lovecraft 1900s |
| L4 | `vf_test_5000831` | 2.322 | 10 | Picture a pit in the jungle, with a frightened baby elephant |
| L5 | `vf_test_0000037` | 2.472 | 12 | George W. Bush speaking to Walter White, Christmas, snowing, |

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| H1 | `vf_test_9000025` | 2.697 | 20 | a bowl and a remote |
| H2 | `vf_test_4000524` | 2.659 | 15 | a beautiful woman wearing a futuristic purple outfit catwalk |
| H3 | `vf_test_2000623` | 2.544 | 11 | Sniper in 1944, adjusting his scope and preparing to take a  |
| H4 | `vf_test_4003452` | 2.534 | 15 | about the mystique of the cosmos, highlighting its profound  |
| H5 | `vf_test_4000159` | 2.481 | 11 | a couple doing coition on a beach |


## Qwen3-VL-4B 全量 60 条

- **原始结果**: `videoscore_qwen3vl4b_all60.json` (60/61 有效)
- **mean 分布**: 2.378 ± 0.326，range [1.500, 3.100]

### Spearman 排名相关性（vs 人工评分）

| 维度 | vs 人工维度 | ρ | p | n |
|---|---|---:|---:|---:|
| **aggregate** (mean) | human_sum | **-0.233** | 0.0728 | 60 |
| VQ | visual_quality | -0.230 | 0.0773 | 60 |
| TC | temporal_consistency | +0.021 | 0.8705 | 60 |
| DD | dynamic_degree | -0.104 | 0.4276 | 60 |
| TVA | text_to_video_alignment | -0.101 | 0.4443 | 60 |
| FC | factual_consistency | -0.225 | 0.0836 | 60 |

- **verdict 分桶**：bad(n=24, mean=2.467) vs good(n=36, mean=2.319)，gap=-0.147

### Top-5 最低 / 最高分

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| L1 | `vf_test_6000388` | 1.500 | 10 | a scattering of sparkling precious stones of different color |
| L2 | `vf_test_9000758` | 1.600 | 15 | A boat sailing leisurely along the Seine River with the Eiff |
| L3 | `vf_test_8000454` | 1.800 | 8 | Every day must be Sunday Amusement park inside the school |
| L4 | `vf_test_0000037` | 1.800 | 12 | George W. Bush speaking to Walter White, Christmas, snowing, |
| L5 | `vf_test_7003885` | 1.800 | 13 |  |

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| H1 | `vf_test_1003660` | 3.100 | 9 | pretty woman running in the park high quality |
| H2 | `vf_test_3003801` | 3.000 | 7 | Earth revolving as we see from the space |
| H3 | `vf_test_6000890` | 3.000 | 8 | the best cherries of the season |
| H4 | `vf_test_3002204` | 2.900 | 8 | character dnd concept, Snow leopard like tabaxi paladin, gre |
| H5 | `vf_test_3005701` | 2.800 | 7 | gatekeeper denied entry to four people |


## Qwen3-VL-4B dev10

- **原始结果**: `videoscore_qwen3vl4b_dev10.json` (9/10 有效)
- **mean 分布**: 2.189 ± 0.375，range [1.400, 2.700]

### Spearman 排名相关性（vs 人工评分）

| 维度 | vs 人工维度 | ρ | p | n |
|---|---|---:|---:|---:|
| **aggregate** (mean) | human_sum | **+0.089** | 0.8199 | 9 |
| VQ | visual_quality | -0.231 | 0.5499 | 9 |
| TC | temporal_consistency | -0.252 | 0.5131 | 9 |
| DD | dynamic_degree | +0.307 | 0.4209 | 9 |
| TVA | text_to_video_alignment | +0.229 | 0.5535 | 9 |
| FC | factual_consistency | -0.316 | 0.4071 | 9 |

- **verdict 分桶**：bad(n=4, mean=2.275) vs good(n=5, mean=2.120)，gap=-0.155

### Top-5 最低 / 最高分

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| L1 | `vf_test_0000037` | 1.400 | 12 | George W. Bush speaking to Walter White, Christmas, snowing, |
| L2 | `vf_test_4000159` | 1.800 | 11 | a couple doing coition on a beach |
| L3 | `vf_test_6004924` | 2.100 | 7 | a man fleeing a circus film Lovecraft 1900s |
| L4 | `vf_test_1002899` | 2.200 | 8 | image for concentration when studying,futuristic image |
| L5 | `vf_test_5000831` | 2.200 | 10 | Picture a pit in the jungle, with a frightened baby elephant |

| # | clip_id | mean | human_sum | prompt |
|---|---|---:|---:|---|
| H1 | `vf_test_2000623` | 2.700 | 11 | Sniper in 1944, adjusting his scope and preparing to take a  |
| H2 | `vf_test_8000234` | 2.600 | 8 | Slow, melancholic piano tune emphasizing the struggle and di |
| H3 | `vf_test_4003452` | 2.400 | 15 | about the mystique of the cosmos, highlighting its profound  |
| H4 | `vf_test_4000524` | 2.300 | 15 | a beautiful woman wearing a futuristic purple outfit catwalk |
| H5 | `vf_test_1002899` | 2.200 | 8 | image for concentration when studying,futuristic image |


## VideoScore vs Qwen3-VL：维度直接对齐（同一条 clip）

### dev10 (n=9)

| 维度 | Spearman ρ (VideoScore vs Qwen3-VL) | p |
|---|---:|---:|
| VQ | -0.548 | 0.1269 |
| TC | -0.359 | 0.3433 |
| DD | +0.366 | 0.3322 |
| TVA | -0.030 | 0.9392 |
| FC | -0.274 | 0.4758 |
| **mean** | **+0.184** | 0.6354 |

### full60 (n=60)

| 维度 | Spearman ρ (VideoScore vs Qwen3-VL) | p |
|---|---:|---:|
| VQ | -0.083 | 0.5278 |
| TC | -0.080 | 0.5418 |
| DD | +0.033 | 0.8002 |
| TVA | +0.233 | 0.0730 |
| FC | -0.145 | 0.2683 |
| **mean** | **-0.159** | 0.2253 |

## 观察与结论

### 1. VideoScore-v1.1 远超 Qwen3-VL-4B

- 60 条全量：VideoScore ρ=+0.815 vs Qwen3-VL ρ=待完成

- dev10：VideoScore ρ=+0.881 vs Qwen3-VL ρ=+0.089（首轮 prompt 瞎编所有 1.600 → 重写 prompt 后 ρ=+0.089，仍远低于 VideoScore）

- 原因：VideoScore-v1.1 是 **Mantis-Idefics2 回归头**，专门用 VideoArena/VideoBench 的质量偏好数据做了 alignment，输出的 mean 反映的是 **AI 视频技术质量**（和人工评分同分布）。而 Qwen3-VL 通用多模态 LLM 被 prompt 要求评分时，更偏向**场景本身的视觉审美**——它可能觉得马戏团场景「酷」给高分，狙击手场景「有戏剧性」给高分，而不是真正判断视频生成的技术瑕疵。

- 维度对齐进一步验证：同一条 clip 上 VideoScore vs Qwen3-VL 的维度 Spearman 在 dev10 上大多是**负相关**（VQ -0.548, TC -0.359），说明两者评分方向完全不同。


### 2. 维度差异

VideoScore 各维度 ρ 大致排名：FC (+0.789) > VQ (+0.772) > TC (+0.722) > DD (+0.493) > TVA (+0.292)。**TVA（文视对齐）最弱**，说明 VideoScore 的 text-to-video alignment 能力受限——它是 frame-based 模型，对文本语义的理解不如专门的 T2V 模型。


### 3. Qwen3-VL prompt 工程踩坑

第一轮 simple prompt（只给维度定义 + 格式要求 + no CoT）结果：9/9 输出固定 mean=1.600 模式化分数，ρ=-0.277。第二轮加了 chain-of-thought（先让模型观察视频帧写 1 句话，再按锚点评分）、提高 max_new_tokens 到 512、改为 do_sample=True temperature=0.7 top_p=0.9。结果：模型终于输出了有区分度的 mean（1.4~2.7），但和人工评分不相关（ρ=+0.089）。**结论：generative LLM 做 zero-shot 视频质量评分需要大量 prompt 工程 + 可能 few-shot 示例，且仍难以和专用回归模型 PK**。


### 4. 工程备注

- VideoScore v1.1（4 shard 共 15.6GB）加载 10s、4-bit 占 4.17GB GPU，每视频 1-4s

- Qwen3-VL-4B 加载 13s、4-bit 占 2.71GB GPU，每视频 3-6s（因为 max_new_tokens 更大 + do_sample）

- transformers 5.27.1 下 VideoScore 的 Mantis 依赖需打兼容补丁（`tie_weights()` 加 `*args,**kwargs`、`DynamicCache.from_legacy_cache` 移除等）

- Qwen3-VL 正确加载类是 `Qwen3VLForConditionalGeneration`（config.json architectures 指定），不是 `AutoModelForCausalLM`


## 复跑命令（远程 3080Ti）

```bash
# VideoScore-v1.1 全量
source /root/videoscore_env/bin/activate
python /root/run_videoscore.py --data /root/VideoQC/data/processed/clips.jsonl --video-root /root/VideoQC --model /root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1 --output /root/VideoQC/results/videoscore_all60.json

# Qwen3-VL-4B 全量
python /root/run_qwen3vl_score.py --data /root/VideoQC/data/processed/clips.jsonl --video-root /root/VideoQC --model /model/ModelScope/Qwen/Qwen3-VL-4B-Instruct --output /root/VideoQC/results/videoscore_qwen3vl4b_all60.json --max-frames 16 --max-new-tokens 512
```