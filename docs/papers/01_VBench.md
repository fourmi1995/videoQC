# VBench: Comprehensive Benchmark Suite for Video Generative Models

> 论文：*VBench: Comprehensive Benchmark Suite for Video Generative Models* · arXiv:2311.17982 · CVPR 2024 Highlight · NTU S-Lab / 上海 AI Lab / 港中文 / 南大
> 文件：`VBench_2311.17982.pdf` · 单篇精读文档（项目总览见 [reading_notes.md](../reading_notes.md)）
> 计算口径以论文附录 G 与官方实现（PyPI `vbench` 0.1.5 源码）为准。

---

## 1. 背景与定位

### 1.1 它要解决的两个问题

1. **现有指标与人类感知不一致**：IS、FID、FVD、CLIPSIM 等传统指标并不能准确反映人对生成视频质量的判断。
2. **单一标量无法定位强弱项**：一个总分掩盖了模型在具体能力上的差异，也无法指导后续的架构、训练和数据设计。

### 1.2 核心思想

把“视频生成质量”自顶向下拆成 **16 个解耦维度**，每个维度配：

- 专属 **Prompt Suite**（每个维度约 100 条针对性 prompt）；
- 专属 **Evaluation Method**（自动、客观、可复现的指标）；
- 逐维度的 **人类偏好标注**，用来验证自动指标与人类判断的一致性。

### 1.3 组成部分

| 组件 | 内容 |
|---|---|
| Evaluation Dimension Suite | 2 大类、5 组、16 个维度 |
| Prompt Suite | 每维约 100 条 prompt（发布版全量 946 条，按维度展开 72–100 条/维）；每条 prompt 采样 5 个视频；另有 8 个内容类别（Animal / Architecture / Food / Human / Lifestyle / Plant / Scenery / Vehicles）各 100 条、共 800 条，用于按内容类别评测 |
| Evaluation Method Suite | 每个维度使用指定的预训练模型或规则自动打分，输出 [0, 1] 分数 |
| Human Preference Annotation | 同一 prompt 下不同模型的视频做逐维度 pairwise 对比，统计 win ratio，与 VBench win ratio 计算 Spearman 相关；标注还可用于微调 VLM 评测器 |

### 1.4 维度层级

VBench 首先区分两类问题：

- **Video Quality**（7 维）：“不看 prompt，视频本身看起来好不好？”关注感知质量；
- **Video-Condition Consistency**（9 维）：“视频是否符合用户给的条件？”关注与文本 prompt 的一致性。

```mermaid
flowchart LR
    V["VBench<br/>16 个评测维度"]

    V --> Q["Video Quality（7）"]
    V --> C["Video-Condition Consistency（9）"]

    Q --> TQ["Temporal Quality（5）"]
    Q --> FQ["Frame-Wise Quality（2）"]

    TQ --> TQ1["Subject Consistency"]
    TQ --> TQ2["Background Consistency"]
    TQ --> TQ3["Temporal Flickering"]
    TQ --> TQ4["Motion Smoothness"]
    TQ --> TQ5["Dynamic Degree"]

    FQ --> FQ1["Aesthetic Quality"]
    FQ --> FQ2["Imaging Quality"]

    C --> SE["Semantics（6）"]
    C --> ST["Style（2）"]
    C --> OC["Overall（1）"]

    SE --> SE1["Object Class"]
    SE --> SE2["Multiple Objects"]
    SE --> SE3["Human Action"]
    SE --> SE4["Color"]
    SE --> SE5["Spatial Relationship"]
    SE --> SE6["Scene"]

    ST --> ST1["Appearance Style"]
    ST --> ST2["Temporal Style"]

    OC --> OC1["Overall Consistency"]
```

---

## 2. 评测协议

1. **Prompt Suite**：每个维度定制约 100 条 prompt，确保 prompt 只考验该维度的能力。例如 Subject Consistency 的 prompt 一定包含运动中的主体；Human Action 的 prompt 来自 Kinetics-400 中 100 个语义重叠最小的动作。
2. **视频采样**：每条 prompt 对每个待评模型生成 5 个视频，按固定命名规则保存。
3. **逐维度打分**：每个维度得到模型级分数（[0, 1]），官方排行榜通常 ×100 展示。
4. **人类对齐验证**：对同一 prompt 的两段视频做逐维度 pairwise 人类偏好标注，计算：
   - 人类 win ratio 与 VBench win ratio；
   - 两者之间的 Spearman 相关系数（论文图 5）。
   论文报告各维度均与人类感知高度相关。
5. **按内容类别评测**：使用 8 个内容类别各 100 条 prompt，观察模型在不同内容类型上的能力差异。

---

## 3. Video Quality（7 维）

> 只看视频本身，不考虑是否贴合 prompt。分为 Temporal Quality（时序质量，5 维）与 Frame-Wise Quality（单帧画质，2 维）。

### 3.1 Subject Consistency（主体一致性）

- **含义**：视频中的主体（人、车、动物等）在整段视频中外观是否保持一致，即检测“身份漂移”。
- **评测模型**：DINO `dino_vitb16`（ViT-B/16）。
- **为什么用 DINO**：DINO 特征对同一语义类内部的实例差异敏感，适合判断“是否还是同一只 / 同一个人”；CLIP 更偏语义类别，不适合做身份级一致性。
- **计算步骤**：
  1. 取视频**全部帧**，提取每帧 DINO 特征 $d_t$ 并做 L2 归一化；
  2. 对每一帧 $t$（$t=2..T$），计算它与**首帧**、与**前一帧**的余弦相似度，负值截断为 0，取两者平均；
  3. 对全部非首帧求均值；
  4. 模型分 = 跨视频所有帧对的整体平均（官方源码按帧对 micro 平均）。

```text
S_subject = 1/(T-1) · Σ_{t=2..T} ½ ( ⟨d₁, d_t⟩ + ⟨d_{t-1}, d_t⟩ )
```

其中 $\langle \cdot , \cdot \rangle$ 为余弦相似度，$d_i$ 为单位长度 DINO 特征。

---

### 3.2 Background Consistency（背景一致性）

- **含义**：背景场景是否在整段视频中保持一致，即检测背景突变、背景漂移。
- **评测模型**：CLIP ViT-B/32 图像编码器。
- **计算步骤**：公式与 Subject Consistency 完全相同，特征换成每帧的 CLIP 图像特征 $c_t$（L2 归一化），余弦相似度负值截断为 0，按帧对 micro 平均。

```text
S_background = 1/(T-1) · Σ_{t=2..T} ½ ( ⟨c₁, c_t⟩ + ⟨c_{t-1}, c_t⟩ )
```

---

### 3.3 Temporal Flickering（时序闪烁）

- **含义**：生成视频在局部、高频细节上的逐帧不一致（亮度、纹理抖动），是扩散视频模型的典型伪影。
- **测试集设计**：使用**静态场景** prompt 以隔离运动因素；官方还提供 RAFT 光流过滤，剔除明显运动的视频。
- **计算步骤**：
  1. 逐视频取全部帧 $f_i^t$（像素取值 0–255）；
  2. 计算相邻两帧的逐像素平均绝对误差（MAE）；
  3. 对时间求均值得到 $d_i$；
  4. 归一化到 [0, 1]，分数越大表示闪烁越轻；
  5. 模型分 = 各视频得分的平均。

```text
d_i = 1/(T-1) · Σ_{t=1..T-1} MAE(f_i^t, f_i^{t+1})      # 0–255
s_i = (255 − d_i) / 255                                   # 越大越好
```

---

### 3.4 Motion Smoothness（运动平滑度）

- **含义**：运动是否平滑、连续、符合真实世界的运动规律，检测运动跳变与不自然的运动。
- **评测模型**：AMT-S 视频帧插值模型（`amt-s.pth`）。
- **思路**：帧插值模型通常假设短时运动呈线性或二次变化，并据此合成中间帧。如果生成视频的运动足够平滑，插值模型就能较准确地还原被丢弃的帧。
- **计算步骤**：
  1. 保留偶数帧 $[f_0, f_2, \dots, f_{2n}]$，丢弃奇数帧；
  2. 用 AMT-S 在相邻偶数帧之间插值出中间帧 $\hat f_1, \hat f_3, \dots$；
  3. 把预测的中间帧与原始被丢弃的奇数帧做逐像素 MAE；
  4. 归一化：$s_i = (255 - \text{MAE}) / 255$；
  5. 模型分 = 各视频平均。

- **实现备注**：源码里用的是 RGB 像素级 `absdiff` 均值，而非 LPIPS。

---

### 3.5 Dynamic Degree（动态程度）

- **含义**：视频是否真的包含明显运动。
- **设计动机**：完全静止的视频在 Subject / Background Consistency、Temporal Flickering、Motion Smoothness 上天然得高分（reward hacking），因此单列一个维度衡量“动态倾向”。
- **注意**：它是 **trade-off 维度**——越大表示运动越明显，但动得多可能带来一致性下降，并不等价于“越高越好”。
- **计算步骤**（官方实现）：
  1. 按约 **8 fps** 采样帧：`interval = max(1, round(fps / 8))`；
  2. 相邻采样帧送入 **RAFT**（`raft-things.pth`）估计光流 $(u, v)$，计算幅值 $r = \sqrt{u^2 + v^2}$；
  3. 取每对帧幅值**最大的 5%** 像素的均值，作为该帧对的运动强度；
  4. 阈值 $\text{thres} = 6.0 \times \min(H, W) / 256$（随分辨率缩放）；
  5. 统计超过阈值的相邻帧对数，若 $\ge \text{round}(4T / 16)$（$T$ 为采样帧数；例如 2 秒、8 fps 共 16 帧，需要至少 4 对），则该视频判为 **dynamic**；
  6. 单视频得分为 **0/1 二值**；模型分 = 判为 dynamic 的视频比例。

```text
S_dynamic = (1/N) · Σ_i  1[ #{t : r_t > 6.0·min(H,W)/256} ≥ round(4T/16) ]
```

---

### 3.6 Aesthetic Quality（美学质量）

- **含义**：每帧的构图、色彩丰富度与和谐度、写实与自然感、艺术性等人类审美价值。
- **评测模型**：CLIP ViT-L/14 图像编码器 + LAION aesthetic predictor 线性回归头（`sa_0_4_vit_l_14_linear.pth`）。
- **计算步骤**：
  1. 取全部帧，提取归一化的 CLIP ViT-L/14 特征；
  2. 线性头输出每帧约 0–10 的审美分；
  3. 每帧分数除以 10 做线性归一化；
  4. 单视频分 = 所有帧的均值；
  5. 模型分 = 各视频分的均值。

```text
S_aesthetic = (1/N) · Σ_v (1/T_v) · Σ_t  Aesthetic(f_t) / 10
```

---

### 3.7 Imaging Quality（成像质量）

- **含义**：生成帧的低层失真（过曝、噪声、模糊、压缩伪影等），只看画质、不看内容与美学。
- **评测模型**：MUSIQ（在 SPAQ 数据集上训练的 image quality assessment 模型）。
- **计算步骤**：
  1. 取全部帧；长边超过 512 时等比缩放到长边 512，再除以 255；
  2. MUSIQ 逐帧输出约 0–100 的质量分；
  3. 单视频分 = 帧均值 / 100；
  4. 模型分 = 各视频均值。

```text
S_imaging = (1/N) · Σ_v (1/T_v) · Σ_t  MUSIQ(f_t) / 100
```

---

## 4. Video-Condition Consistency（9 维）

> 视频是否符合文本 prompt。分为 Semantics（6 维）、Style（2 维）、Overall Consistency（1 维）。

**公共说明**：Object Class / Multiple Objects / Spatial Relationship / Color 四个语义维度统一使用 **GRiT**（dense captioning + object detection 联合模型，权重 `grit_b_densecap_objectdet.pth`），对 **16 个均匀采样帧**逐帧检测/描述；若视频短边 > 768，则缩放到短边 720。

### 4.1 Object Class（物体类别）

- **含义**：prompt 指定的单个物体类别是否被生成出来。
- **计算步骤**：
  1. 均匀采 16 帧送入 GRiT，得到每帧检测到的类别集合；
  2. 目标类别在该帧出现记 1；
  3. 视频分 = 命中帧数 / 采样帧数；
  4. 模型分 = 所有视频所有采样帧上的 **micro 平均**（总命中帧 / 总帧数）。

---

### 4.2 Multiple Objects（多物体）

- **含义**：能否在**同一画面**同时正确生成多个不同类别的物体（组合能力）。
- **计算步骤**：
  1. `auxiliary_info` 给出 “A and B”；
  2. 每帧的检测集合**同时包含 A 和 B** 才算命中；
  3. 其余同上：按帧统计命中比例，模型分做帧级 micro 平均。

---

### 4.3 Human Action（人物动作）

- **含义**：人物主体的动作是否与 prompt 指定动作一致。动作集选自 Kinetics-400 中 100 个语义重叠最小的动作。
- **评测模型**：UMT（Unmasked Teacher，ViT-L/16，Kinetics-400 400 类，`l16_ptk710_ftk710_ftk400_f16_res224.pth`）。
- **计算步骤**：
  1. 每视频均匀采 16 帧，Resize 256 → CenterCrop 224 → 归一化；
  2. 模型输出 400 类 sigmoid 置信度，取 top-5；
  3. 保留置信度 **≥ 0.85** 的类别作为候选；
  4. 若目标动作在候选中，则该视频得 1，否则 0；
  5. 模型分 = 视频级准确率（正确视频数 / 总视频数）。
- **工程细节**：目标动作标签从**视频文件名**解析（如 `a person is <action>-0.mp4`），自定义评测时需遵守 VBench 的文件命名规则。

---

### 4.4 Color（色彩）

- **含义**：指定物体的颜色是否与 prompt 一致。
- **计算步骤**：
  1. 16 帧送入 GRiT，得到每帧若干 `(caption, class)` 对；
  2. 只看**检测到目标物体**的帧：
     - caption 含目标颜色 → `color_flag`；
     - caption 含 12 个常见颜色词之一（white / red / pink / blue / silver / purple / orange / green / gray / yellow / black / grey）→ `object_flag`，视为该物体带颜色描述；
  3. 视频分 = `color_flag` 帧数 / `object_flag` 帧数；
  4. **只统计至少有一帧检测到目标物体的视频**；模型分 = 这些视频得分的平均。

---

### 4.5 Spatial Relationship（空间关系）

- **含义**：两个物体的相对空间关系（left of / right of / top of / bottom of）是否与 prompt 一致。
- **计算步骤**：
  1. 16 帧送入 GRiT，得到两类目标物体的 bbox；
  2. 对每帧中任意一对检测到的目标实例 $b_1, b_2$，计算中心点距离 $\Delta x, \Delta y$ 与两框 IoU；
  3. 轴向判定：
     - left / right 关系：需 $|\Delta x| > |\Delta y|$；
     - top / bottom 关系：需 $|\Delta y| > |\Delta x|$；
  4. 单对物体得分：

```text
score(b₁, b₂) =
    1            若轴向满足且 IoU < 0.1
    0.1 / IoU    若轴向满足且 IoU ≥ 0.1
    0            若轴向不满足
```

  5. 帧分 = 所有候选对得分与 0 的最大值；视频分 = 帧分均值；模型分 = 所有视频所有帧的均值（micro）。

- **实现说明（重要）**：官方 v0.1.5 实现里只检查了“主轴分离 + IoU 惩罚”，**没有校验 $\Delta x, \Delta y$ 的正负号**，即并未真正区分左 / 右、上 / 下；候选物体对也未区分 A/B 身份。它实际测的是“两物体沿指定轴错开且不重叠”；需要严格方向判断时应自行补符号校验。

---

### 4.6 Scene（场景）

- **含义**：生成的场景是否与 prompt 描述的场景一致（如 prompt 是 “ocean”，生成结果应是 ocean 而不是 river）。
- **评测模型**：Tag2Text（Swin-B，输入 384×384）。
- **计算步骤**：
  1. 均匀采 16 帧；
  2. Tag2Text 逐帧生成 caption；
  3. 若场景描述里的**每个词都出现在 caption 中**（不要求词序）则该帧命中；
  4. 视频分 = 命中帧数 / 采样帧数；模型分 = 所有视频采样帧上的命中比例（micro）。

---

### 4.7 Appearance Style（外观风格）

- **含义**：画面外观风格是否匹配 prompt 指定风格（oil painting、black and white、watercolor、cyberpunk、Van Gogh 风格等）。
- **评测模型**：CLIP ViT-B/32。
- **计算步骤**：
  1. 从 prompt 中抽取风格描述（存于 `auxiliary_info.appearance_style`）；
  2. 对**全部帧**逐帧计算图像特征与风格文本特征的余弦相似度（源码取 `logits_per_text / 100`，等价于归一化特征点积）；
  3. 模型分 = 所有帧相似度的平均（micro over frames）。

```text
S_appearance = mean_{v,t}  cos( CLIP_img(f_t), CLIP_txt(style) )
```

---

### 4.8 Temporal Style（时序风格）

- **含义**：时间维度上的风格，例如相机运动（zoom in/out、pan left/right）、slow motion、camera shaking、racking focus 等。
- **评测模型**：ViCLIP（InternVid-10M 预训练，`ViClip-InternVid-10M-FLT.pth`）。
- **计算步骤**：
  1. 均匀采 **8 帧**；
  2. ViCLIP 分别编码视频与风格文本，特征归一化后计算余弦相似度；
  3. 模型分 = 各视频平均。

---

### 4.9 Overall Consistency（整体一致性）

- **含义**：视频与文本在语义与风格上的整体一致性，作为综合辅助指标。
- **计算步骤**：与 Temporal Style 相同的链路（ViCLIP + 均匀 8 帧 + 视频-文本余弦相似度），但文本使用**完整 prompt**；模型分 = 各视频平均。

---

## 5. 汇总速查表

| # | 维度 | 分组 | 评测工具/模型 | 帧输入 | 单视频得分 | 模型聚合 |
|---|---|---|---|---|---|---|
| 1 | Subject Consistency | 时序质量 | DINO ViT-B/16 | 全帧 | 当前帧与首帧、前一帧 cos 均值（负值截断） | 帧对 micro |
| 2 | Background Consistency | 时序质量 | CLIP ViT-B/32 | 全帧 | 同上（CLIP 特征） | 帧对 micro |
| 3 | Temporal Flickering | 时序质量 | 无（像素 MAE） | 全帧，静态场景 | (255 − 相邻帧 MAE) / 255 | 视频 macro |
| 4 | Motion Smoothness | 时序质量 | AMT-S 插帧 | 全帧（抽偶数帧） | (255 − 插值误差 MAE) / 255 | 视频 macro |
| 5 | Dynamic Degree | 时序质量 | RAFT 光流 | ~8 fps | 0/1（是否 dynamic） | 视频 macro（占比） |
| 6 | Aesthetic Quality | 帧级质量 | CLIP ViT-L/14 + LAION 线性头 | 全帧 | 帧审美分 / 10 的均值 | 视频 macro |
| 7 | Imaging Quality | 帧级质量 | MUSIQ（SPAQ） | 全帧（长边 ≤ 512） | 帧质量分 / 100 的均值 | 视频 macro |
| 8 | Object Class | 语义 | GRiT | 16 帧 | 目标类别命中帧比例 | 帧 micro |
| 9 | Multiple Objects | 语义 | GRiT | 16 帧 | 多目标同时命中帧比例 | 帧 micro |
| 10 | Human Action | 语义 | UMT（Kinetics-400） | 16 帧 | 0/1（top-5 且 ≥ 0.85 是否含目标动作） | 视频 macro |
| 11 | Color | 语义 | GRiT | 16 帧 | 目标颜色帧 / 有颜色描述的物体帧；仅统计出现过物体的视频 | 视频 macro |
| 12 | Spatial Relationship | 语义 | GRiT | 16 帧 | 帧内最佳物体对得分（轴向 + IoU） | 帧 micro |
| 13 | Scene | 语义 | Tag2Text | 16 帧 | 场景词全命中帧比例 | 帧 micro |
| 14 | Appearance Style | 风格 | CLIP ViT-B/32 | 全帧 | 帧-文本 cos 均值 | 帧 micro |
| 15 | Temporal Style | 风格 | ViCLIP | 8 帧 | 视频-文本 cos | 视频 macro |
| 16 | Overall Consistency | 综合 | ViCLIP | 8 帧 | 视频-完整 prompt cos | 视频 macro |

---

## 6. 总分聚合：Quality / Semantic / Total

每个维度先按上表得到 [0, 1] 的模型级分数（排行榜通常 ×100 展示），再聚合成：

```text
Quality Score  = (S_subject + S_background + S_flicker + S_smoothness
                  + S_aesthetic + S_imaging + 0.5 × S_dynamic) / 6.5

Semantic Score = mean(S_object, S_multiple, S_human_action, S_color,
                      S_spatial, S_scene, S_appearance,
                      S_temporal_style, S_overall)

Total Score    = (4 × Quality Score + Semantic Score) / 5
```

- 7 个 Quality 维度等权，**唯独 Dynamic Degree 权重为 0.5**（分母 6.5），因为它与时序一致性存在 trade-off；
- 9 个 Semantic 维度等权；Quality 与 Semantic 按 **4:1** 加权；
- 论文正文主要报告**逐维度**结果（雷达图）；论文对每个维度验证了 VBench win ratio 与人类 pairwise win ratio 的 Spearman 相关，说明各维度与人类感知高度对齐；
- 论文雷达图里的 0.3–0.8 归一化仅用于可视化，不参与总分。

---

## 7. 实现与复现注意事项

1. **全是代理指标**：分数取决于 DINO / CLIP / GRiT / Tag2Text / UMT / ViCLIP / AMT / RAFT / MUSIQ / LAION predictor 等外部模型，每个模型都有偏差与词表限制（例如 GRiT 的类别词表、Tag2Text 的 caption 词法、UMT 仅支持 Kinetics-400 的 400 类）。
2. **采样与聚合口径不统一**：
   - 时序类维度基本用全帧；语义类维度多为 16 帧（ViCLIP 类为 8 帧）；
   - 有的按帧 micro 平均（Object Class / Multiple Objects / Scene / Spatial Relationship / Appearance Style），有的先视频内平均再跨视频 macro 平均（Flickering / Smoothness / Aesthetic / Imaging / Human Action / Style / Temporal Style / Overall Consistency / Color）；
   - 复现时务必对齐官方实现。
3. **Dynamic Degree 是二值阈值指标**：只回答“是否够动态”，不衡量运动多少；阈值随分辨率缩放，依赖 prompt 集与帧率，方差较大，且与一致性指标存在此消彼长。
4. **Spatial Relationship 缺少方向符号校验**（v0.1.5）：只校验主轴分离与 IoU 惩罚。
5. **Human Action 依赖文件名**：动作标签从文件名解析，自定义视频需遵循 VBench 命名约定。
6. **计算成本**：完整评测要下载多个大模型；官方支持通过 `dimension_list` 只跑关心的维度，也支持多卡分布式聚合。
7. **版本演进**：
   - **VBench++**（arXiv:2411.13503）扩展到 T2V + I2V，增加自适应比例图像套件（Image Suite）与可信性维度；
   - **VBench-2.0** 转向“内在忠实性”（物理、常识、人类保真等 18 个维度）。
   引用与对比时需明确使用的版本。

---

## 8. 对 VideoQC 的启发

1. **维度分工**：T1 时序可参考其「主体 / 背景 / 闪烁 / 平滑 / 运动」拆法；VBench 主体用 DINO、背景用 CLIP——VideoQC 当前 T2.1 与 T3.1 都用 CLIP ViT-B/32，主体与背景会共线，后续可补 DINO 特征并在 P3 中让 T1 / T2 特征独立入模。
2. **防静态作弊**：VideoQC 的 T1 与 T6（`flow_magnitude`）需联动约束（T6 过低时惩罚 / 联合建模），避免 reward 被静止视频刷高——这与我们 dev10 中 `frozen` / 低运动样本的观察一致。
3. **人工对齐协议**：10 条人工初判可先照搬「逐维单独标注、只关注该维」+「60 条预标注校准包」规则；后续扩标按维度分别算胜率 / Spearman ρ，而不是只算总分相关。
4. **量纲锚定**：VBench 用 Empirical Min / Max 做跨维归一化；VideoQC 合成 reward 前可给 T1–T7 设经验上下界 / 锚点样本，避免不同维度量纲不同导致加权失真。
5. **指标口径对齐**：本文第 2–6 节的模型、帧采样、micro / macro 聚合口径可直接作为 P1 指标实现与报告中的对照依据（尤其 T1 时序维度与 T5 OCR / T3 语义类维度）。

---

## 9. 参考资料

- [VBench 论文（arXiv:2311.17982）](https://arxiv.org/abs/2311.17982)
- [VBench 项目主页](https://vchitect.github.io/VBench-project/)
- [VBench++ 论文（arXiv:2411.13503）](https://arxiv.org/html/2411.13503)
- [VBench 代码仓库](https://github.com/Vchitect/VBench)
- [T2V-Turbo（VBench Quality 权重说明）](https://arxiv.org/html/2405.18750)
- [M4V（VBench 总分 4:1 公式）](https://arxiv.org/html/2506.10915v1/)
- [SparSTAR（VBench 聚合说明）](https://arxiv.org/html/2608.10519v3)
