# VideoQC 全量 60 clips 低质量视频分析

> 数据：`results/reports/p1_vlm_all60.json`(Qwen3-VL-4B 全量) + `results/videoscore_all60.json`(VideoScore-v1.1) + `results/reports/p1_scores_v06.json`(P1 T1–T7) + `data/processed/clips.jsonl`(human_scores)。

## 1. 低质量口径（三份结果各有一套，先对齐）

| 口径 | 定义 | 低质量 n | 说明 |
|---|---|---:|---|
| **human bad** | `human_score_sum ≤ 10`（5 维各 1–4，满分 20） | **24** | 与 `calibration_pack_v1` 的 verdict 二分类口径一致 |
| **VideoScore bad** | `mean ≤ 1.967`（全量 30 分位） | **18** | 5 维均值 [1,4]，由 `calibration_pack_v1` 定阈 |
| **P1 decision** | v0.6 `score < 0.40` → reject；0.40–0.70 retry | **reject 4 / retry 19 / accept 37** | T1.2 主导权重 |
| **VLM low_quality** | `artifact_level ≥ 4`（1=干净，5=重伪影） | **59/60** | ⚠️ 发射饱和 ≈ 无区分度，见 §5 |

- human bad ∩ VideoScore bad = **15**；仅 human bad = **9**；仅 VideoScore bad = **3**。两者重合度 15/27。

## 2. human bad 清单（n=24，按 human_score_sum 升序、同分按 VideoScore mean 升序）

| # | clip_id | source_model | h_sum | VS_mean | VS VQ/TC/DD/TVA/FC | VLM pa/sc/tq/al | VLM failure_labels | P1 decision (score) | prompt |
|---|---|---|---:|---:|---|---|---|---|---|
| 1 | `vf_test_6004924` | lvdm | 7 | 1.70 | 1.27/1.59/2.61/1.80/1.20 | 1/2/3/4 | semantic_mismatch, subject_drift, low_quality, text_error | reject (0.01) | a man fleeing a circus film Lovecraft 1900s |
| 2 | `vf_test_3003801` | ms | 7 | 1.96 | 2.28/2.39/2.27/0.98/1.91 | 1/5/1/5 | semantic_mismatch, flicker, low_quality | accept (0.87) | Earth revolving as we see from the space |
| 3 | `vf_test_3005701` | ms | 7 | 2.23 | 2.30/2.67/1.71/2.14/2.31 | 1/5/5/5 | semantic_mismatch, low_quality | accept (0.86) | gatekeeper denied entry to four people |
| 4 | `vf_test_1001356` | t2vz | 8 | 1.58 | 1.02/1.25/2.56/2.03/1.04 | 2/5/5/5 | semantic_mismatch, low_quality | retry (0.64) | a woman driving a car on a mountain |
| 5 | `vf_test_8000234` | zs_576w | 8 | 1.60 | 1.13/1.52/2.62/1.58/1.15 | 1/3/4/5 | semantic_mismatch, low_quality | retry (0.69) | Slow, melancholic piano tune emphasizing the s |
| 6 | `vf_test_8000454` | zs_576w | 8 | 1.61 | 1.04/1.65/2.58/1.64/1.16 | 3/5/5/5 | low_quality | accept (0.74) | Every day must be Sunday Amusement park inside |
| 7 | `vf_test_1002899` | t2vz | 8 | 1.66 | 1.05/1.48/2.55/2.11/1.13 | 1/5/5/5 | semantic_mismatch, low_quality | retry (0.65) | image for concentration when studying,futurist |
| 8 | `vf_test_1001916` | t2vz | 8 | 1.67 | 1.00/1.55/2.58/2.11/1.12 | 5/5/5/5 | low_quality | retry (0.67) | create a noble hebrew man praying in his tent  |
| 9 | `vf_test_6000890` | lvdm | 8 | 1.93 | 1.46/2.03/2.62/2.27/1.26 | 3/5/5/5 | low_quality | retry (0.64) | the best cherries of the season |
| 10 | `vf_test_3000397` | ms | 8 | 1.96 | 1.67/1.84/2.56/2.14/1.58 | 2/5/1/5 | semantic_mismatch, flicker, low_quality | accept (0.88) | a renaissance dressed women is walkin down a p |
| 11 | `vf_test_3002204` | ms | 8 | 2.31 | 2.27/2.50/2.27/2.33/2.20 | 5/5/5/5 | low_quality | accept (0.82) | character dnd concept, Snow leopard like tabax |
| 12 | `vf_test_1003660` | t2vz | 9 | 1.67 | 1.03/1.38/2.59/2.25/1.09 | 5/5/5/5 | low_quality | retry (0.62) | pretty woman running in the park high quality |
| 13 | `vf_test_1004653` | t2vz | 9 | 1.70 | 1.07/1.47/2.66/2.11/1.22 | 3/5/5/5 | low_quality | retry (0.53) | ultra beautiful hd forest with a lot of animal |
| 14 | `vf_test_6001604` | lvdm | 9 | 1.78 | 1.39/2.05/2.45/1.79/1.22 | 3/5/5/5 | low_quality | retry (0.66) | Super advertising sign , neon green with the i |
| 15 | `vf_test_6004601` | lvdm | 9 | 1.81 | 1.22/1.93/2.56/2.19/1.14 | 3/5/3/5 | low_quality | retry (0.64) | A child sits in a car and the car drives away |
| 16 | `vf_test_1000858` | t2vz | 9 | 1.83 | 1.48/1.95/2.61/1.77/1.33 | 5/5/5/5 | low_quality | retry (0.67) | beyond time and space there is a construct tha |
| 17 | `vf_test_3002312` | ms | 9 | 1.97 | 1.90/1.88/2.50/1.91/1.66 | 3/5/5/5 | low_quality | retry (0.58) | gorgon dancing for thirty seconds and screamin |
| 18 | `vf_test_9000281` | fastsvd | 9 | 2.16 | 2.31/1.72/2.78/2.53/1.46 | 3/5/5/5 | low_quality | accept (0.84) | a horse and a sheep |
| 19 | `vf_test_4003301` | lavie_base | 9 | 2.18 | 2.25/2.12/2.59/2.09/1.82 | 1/1/5/5 | semantic_mismatch, subject_drift, low_quality | retry (0.68) | a white dog and a black cat and yellow frog pl |
| 20 | `vf_test_3000530` | ms | 10 | 1.80 | 1.48/1.62/2.55/2.03/1.33 | 5/5/5/5 | low_quality | retry (0.45) | Running girl, full body, moving camera, weavin |
| 21 | `vf_test_6000388` | lvdm | 10 | 1.98 | 1.62/2.08/2.56/2.23/1.39 | 2/5/5/5 | semantic_mismatch, low_quality | retry (0.41) | a scattering of sparkling precious stones of d |
| 22 | `vf_test_3000229` | ms | 10 | 2.06 | 1.98/2.12/2.50/2.02/1.66 | 5/5/5/5 | low_quality | retry (0.66) | a roller skate in the street |
| 23 | `vf_test_5000831` | anidiff | 10 | 2.32 | 2.50/2.62/2.25/2.05/2.19 | 1/1/5/5 | semantic_mismatch, subject_drift, low_quality | accept (0.95) | Picture a pit in the jungle, with a frightened |
| 24 | `vf_test_7000837` | hotshot | 10 | 2.33 | 2.16/2.17/2.69/2.48/2.12 | 3/4/4/5 | low_quality | retry (0.61) | Intense moments of adrenaline surge as the adv |

`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（越高越差）。

## 3. 失败模式：低质量到底差在哪一维

### 3.1 人工 5 维（bad vs good）

| 维度 | bad 均值 | good 均值 | gap | bad 中 =1 占比 |
|---|---:|---:|---:|---:|
| factual_consistency | 1.21 | 2.61 | **+1.40** | 79% |
| temporal_consistency | 1.42 | 2.61 | **+1.19** | 62% |
| visual_quality | 1.46 | 2.53 | **+1.07** | 58% |
| text_to_video_alignment | 1.88 | 2.81 | **+0.93** | 38% |
| dynamic_degree | 2.67 | 2.72 | **+0.06** | 8% |

### 3.2 VideoScore 5 维（VideoScore bad vs good）

| 维度 | bad 均值 | good 均值 | gap |
|---|---:|---:|---:|
| VQ | 1.30 | 2.45 | **+1.14** |
| FC | 1.27 | 2.41 | **+1.14** |
| TC | 1.76 | 2.58 | **+0.82** |
| TVA | 1.97 | 2.24 | **+0.26** |
| DD | 2.56 | 2.37 | **-0.19** |

### 3.3 解读

- **最强区分维度是 factual_consistency（人工 gap +1.40，19/24 条 =1）和画质（visual_quality +1.07，14/24 =1）**；VideoScore 侧对应 FC/VQ（各 +1.14）。低质量的主因是**物体/结构错误 + 画面崩坏**，不是「不好看」。
- **dynamic_degree / DD 不是判别维度**：人工 gap 仅 +0.06；VideoScore DD gap 甚至是 -0.19（bad 反而更「动」）。这解释了为什么 T1.2（运动类特征）做 decision 时对低质量召回弱。
- **temporal_consistency 排第二（+1.19）**，但 VideoScore TC gap 只有 +0.82，且 TVA gap 仅 +0.26——语义对齐维度在 60 条内区分度最低，与全量 Spearman 里 TVA 最弱（+0.29）一致。

## 4. 按生成模型（source_model）看低质量集中度

| source_model | n | human bad n | bad 率 | human_sum 均值 | VS mean 均值 |
|---|---:|---:|---:|---:|---:|
| zs_576w | 2 | 2 | 100% | 8.00 | 1.61 |
| t2vz | 6 | 6 | 100% | 8.50 | 1.69 |
| anidiff | 1 | 1 | 100% | 10.00 | 2.32 |
| lvdm | 7 | 5 | 71% | 9.43 | 1.85 |
| ms | 10 | 7 | 70% | 9.40 | 2.04 |
| hotshot | 5 | 1 | 20% | 11.80 | 2.27 |
| fastsvd | 5 | 1 | 20% | 15.60 | 2.54 |
| lavie_base | 10 | 1 | 10% | 12.90 | 2.48 |
| vc2 | 7 | 0 | 0% | 13.29 | 2.53 |
| pika | 7 | 0 | 0% | 12.71 | 2.50 |

- 低质量高度集中在 **t2vz (6/6)、zs_576w (2/2)、lvdm (5/7)、ms (7/10)**；**vc2/pika 0/7、lavie_base 1/10、fastsvd 1/5、hotshot 1/5** 基本不产低质量。
- 说明这批低质量是「生成模型代差」导致的系统性缺陷，而非随机样本噪声。

## 5. VLM（Qwen3-VL-4B）对低质量视频的判定

| 分组 | n | pa | sc | tq | al |
|---|---:|---:|---:|---:|---:|
| human bad | 24 | 2.79 | 4.42 | 4.42 | 4.96 |
| human good | 36 | 3.14 | 4.72 | 4.78 | 4.81 |

- ⚠️ **artifact_level 饱和**：60 条里 55 条 =5、4 条 =4、仅 1 条 =1 → `low_quality` 标签 59/60，几乎无区分度；bad vs good 的 artifact 均值 4.96 vs 4.81 也几乎一样。VLM 的「画质」维度 zero-shot 不可用。
- ✅ **prompt_alignment 是 VLM 唯一有信息的维度**（bad 2.79 vs good 3.14）；human bad 中 **10/24** 条 pa≤2，语义不符的 clip 给了具体理由（见下）。

**VLM 抓到的语义不符例子（human bad 中 pa≤2 的片段）**

| clip_id | prompt | VLM rationale（节选） |
|---|---|---|
| `vf_test_6004924` | a man fleeing a circus film Lovecraft 1900s | 画面无马戏团或洛夫克拉夫特风格，主体身份混乱，文字水印影响可读性，画质低劣。 |
| `vf_test_3003801` | Earth revolving as we see from the space | 画面完全缺失 prompt 所需元素，且帧冻结无变化，属严重错误。 |
| `vf_test_3005701` | gatekeeper denied entry to four people | 画面无任何人物或动作，与prompt要求的‘gatekeeper denied entry’完全不符 |
| `vf_test_1001356` | a woman driving a car on a mountain | 人物未驾驶，而是站立拍照，与prompt动作不符。 |
| `vf_test_8000234` | Slow, melancholic piano tune emphasizing the struggl | 画面无钢琴或音乐元素，脚部动作不连贯，未体现挣扎感，整体质量低。 |
| `vf_test_1002899` | image for concentration when studying,futuristic ima | 画面为传统学术场景，无未来感元素，与 prompt 中‘futuristic’要求不符。 |
| `vf_test_3000397` | a renaissance dressed women is walkin down a palace  | 无行走动作，画面静止，不符合 prompt 动作要求，且帧间无变化。 |
| `vf_test_4003301` | a white dog and a black cat and yellow frog play tog | 画面仅显示白狗，无猫、青蛙，与prompt描述完全不符，属语义错误。 |
| `vf_test_6000388` | a scattering of sparkling precious stones of differe | 画面无宝石与文字，不符prompt要求，但主体稳定无伪影 |
| `vf_test_5000831` | Picture a pit in the jungle, with a frightened baby  | 画面主体为拟人化象，无婴儿特征，无挣扎动作，与prompt要求不符，画质清晰无伪影但内容错误。 |

- 反例（VLM 漏判 low quality）：`vf_test_1003660`（prompt: pretty woman running in the park high quality）VLM 给 pa=5/sc=5/tq=5，rationale「画面清晰，动作连贯，无伪影」；但 VideoScore mean=1.67，human_sum=9。**VLM 零样本 rubric 对真实画质/结构错误基本盲视**，与它全量 prompt_alignment ρ 只有 +0.307 吻合。

## 6. P1 decision 对低质量的召回

| | accept | retry | reject |
|---|---:|---:|---:|
| human bad (n=24) | 7 | 16 | 1 |
| human good (n=36) | 30 | 3 | 3 |

- P1 score 均值：bad **0.66** vs good **0.79**——有方向但分不开。
- 4 条 reject 中 **3 条不是 human bad**（`4000066` hs=13、`4000393` hs=14、`6001115` hs=12），仅 `6004924`（hs=7）是真差 → 误杀率 75%。
- 典型漏判：`3003801`（Earth revolving as we see from the space，hs=7，VS=1.96）P1 decision=**accept 0.87**——近静态画面让 T1.2 warp error 极低，但内容是崩的（VLM pa=1, tq=1 flicker）。另一条 `3005701`（hs=7）同样 accept 0.86。

## 7. 两套 gold 的分歧样本

| 分歧 | clip_id | h_sum | VS_mean | source | prompt |
|---|---|---:|---:|---|---|
| human bad / VS 不差 | `vf_test_3005701` | 7 | 2.23 | ms | gatekeeper denied entry to four people |
| human bad / VS 不差 | `vf_test_3002204` | 8 | 2.31 | ms | character dnd concept, Snow leopard like tabax |
| human bad / VS 不差 | `vf_test_3002312` | 9 | 1.97 | ms | gorgon dancing for thirty seconds and screamin |
| human bad / VS 不差 | `vf_test_9000281` | 9 | 2.16 | fastsvd | a horse and a sheep |
| human bad / VS 不差 | `vf_test_4003301` | 9 | 2.18 | lavie_base | a white dog and a black cat and yellow frog pl |
| human bad / VS 不差 | `vf_test_6000388` | 10 | 1.98 | lvdm | a scattering of sparkling precious stones of d |
| human bad / VS 不差 | `vf_test_3000229` | 10 | 2.06 | ms | a roller skate in the street |
| human bad / VS 不差 | `vf_test_5000831` | 10 | 2.32 | anidiff | Picture a pit in the jungle, with a frightened |
| human bad / VS 不差 | `vf_test_7000837` | 10 | 2.33 | hotshot | Intense moments of adrenaline surge as the adv |
| VS bad / human 不差 | `vf_test_6001115` | 12 | 1.83 | lvdm | A superhero woman lands in the jungle with a p |
| VS bad / human 不差 | `vf_test_3002539` | 12 | 1.88 | ms | Realistic video recorded of a cafe in Paris |
| VS bad / human 不差 | `vf_test_6001069` | 11 | 1.93 | lvdm | They developed new tools and techniques that e |

- `human only` 9 条多为「内容/事实严重错但画质/纹理还行」——VideoScore 视觉回归头对「物体反常识」不敏感。
- `VS only` 3 条为 `3002539` / `6001069` / `6001115`：VS 认为画质/事实差，但 human 打 11–12；其中 `6001115` 同时被 P1 reject，属于跨模型一致的争议样本，值得人工复核。

## 8. 结论

1. **低质量的主因是「事实/结构错误 + 画质崩坏 + 时序不一致」，不是动态不足**；人审与 VideoScore 的维度 gap 都指向 FC/VQ/TC，DD 无区分度。
2. **低质量集中在老模型**（t2vz 6/6、zs_576w 2/2、lvdm 5/7、ms 7/10），新模型（vc2/pika/lavie_base/fastsvd/hotshot）几乎不产 bad。
3. **P1 decision（T1.2 主导）只抓得到「运动崩坏」型低质量**，对静态但内容崩的 clip 会误 accept（`3003801`、`3005701` 是反例），且 4 条 reject 误杀 3 条 → 需要引入语义/事实特征或 VideoScore。
4. **VLM zero-shot 的 artifact/low_quality 饱和失效（59/60）**，唯一可用的是 prompt_alignment（能抓语义不符，如「无钢琴却 prompt 说钢琴」「non-futuristic」）；对真实画质盲视（`1003660` 反例）。
5. 若要做低质量自动拦截：**优先用 VideoScore mean（≤1.967）或 human-calibrated 阈值**；P1 自身可用 FC/VQ 类像素指标补充，不要只靠 T1.2。

## 9. 复跑

```bash
cd videoqc && python3 scripts/analyze_low_quality.py
```
