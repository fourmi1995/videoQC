# 常用生成评测指标术语表（IS / FID / FVD / CLIPSIM）

> **用途**：解释图像/视频生成领域最常出现的 4 个「语料级」指标，明确它们与 VideoQC 在线门禁指标（T1–T7 实例级）的边界；避免把「一批对一批的分布距离」误当成「单条可用性评分」。
> **关联**：`docs/reading_notes.md`（VBench / VideoScore / DiT / Flow Matching 的结论来源）、`docs/metric_definitions.md §8`（不纳入在线门禁的说明）。
> **日期**：2026-12-20 · **状态**：知识性文档（不改变任何指标口径与配置）

---

## 0. 先分清两类指标

| 类别 | 代表 | 比较对象 | 能否给单条视频打分 | VideoQC 里的位置 |
|---|---|---|---|---|
| **分布级 / 语料级** | IS、FID、FVD | 生成集整体分布 ⇄ 真实参考集分布 | ❌ 不能（需成百上千样本） | 仅离线对比生成器时可参考；**不作门禁** |
| **实例级** | CLIPSIM、CLIP-I 类 | 单条视频/单帧 ⇄ 它的 prompt（或参考图） | ✅ 可以 | T3.1 `clip_i` 就是这一族（抽帧 vs prompt） |

> 一个直观判断：**换掉一条视频，FID/FVD 几乎不变；CLIPSIM 会立刻变。** 在线闸门要的是后者。

---

## 1. IS · Inception Score

**出处**：Salimans et al., *Improved Techniques for Training GANs*（NeurIPS 2016, arXiv:1606.03498）。

**定义**：用 ImageNet 预训练的 Inception-v3 给每张生成图算类别概率 `p(y|x)`：

$$\mathrm{IS} = \exp\!\left(\mathbb{E}_{x\sim p_g}\left[D_{KL}\big(p(y|x)\,\|\,p(y)\big)\right]\right),\qquad p(y)=\mathbb{E}_{x\sim p_g}\,p(y|x)$$

- 单张图分类置信度高 → `p(y|x)` 熵低（像真实物体）；
- 整个生成集类别多样 → `p(y)` 熵高；
- 两者差距越大 IS 越高。

**要点 / 局限**
- **不需要真实数据**，只看生成集 → 容易被「刷分」（专门生成分类器最自信的样本）；
- **完全不看 prompt**，忽略文本条件；对 ImageNet 1000 类之外的生成内容失效；
- 现代文生图/文生视频评测已基本不用 IS，主要作为历史背景理解。

---

## 2. FID · Fréchet Inception Distance

**出处**：Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*（NeurIPS 2017, arXiv:1706.08500）。

**做法**：把真实图、生成图都送进 Inception-v3，取 pool3 特征（2048 维），分别用高斯分布 $\mathcal N(\mu_r,\Sigma_r)$、$\mathcal N(\mu_g,\Sigma_g)$ 拟合，计算两个高斯之间的 Fréchet 距离：

$$\mathrm{FID}=\|\mu_r-\mu_g\|^2+\mathrm{Tr}\!\left(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\right)$$

**逐项含义**

| 符号 | 含义 |
|---|---|
| $\mu_r,\ \mu_g$ | 真实图、生成图的 2048 维特征均值向量 |
| $\Sigma_r,\ \Sigma_g$ | 两边的特征协方差矩阵（2048×2048），描述散布与维度相关性 |
| $\|\mu_r-\mu_g\|^2$ | 两团点云「中心」距离平方 → **质量/内容偏移** |
| $\mathrm{Tr}(\cdot)$ | 矩阵迹（对角线元素之和；对协方差即各方向方差之和） |
| $(\Sigma_r\Sigma_g)^{1/2}$ | 矩阵乘积的平方根；对齐共同主轴后逐方向取「几何平均」的协方差 |

**一维直觉**（$\Sigma$ 退化为方差 $\sigma^2$）：

$$\mathrm{FID}_{1d}=(\mu_r-\mu_g)^2+(\sigma_r-\sigma_g)^2$$

多维对角协方差时同理，对 2048 维求和：$\sum_i[(\mu_{r,i}-\mu_{g,i})^2+(\sigma_{r,i}-\sigma_{g,i})^2]$。

**怎么读**
- 第一项变大 → 生成分布均值偏离（偏色、偏风格、类别集中……）；
- 第二项变大 → 协方差失配：**模式塌缩**（$\Sigma_g$ 远小于 $\Sigma_r$）或散布异常（$\Sigma_g$ 过大）都会被惩罚；
- FID = 0 当且仅当两边分布相同；数学上等于两个高斯之间的 **2-Wasserstein 距离平方**；
- **越低越好**。

**必看的坑**
- 需要**真实参考集**，且样本量要够（几千张量级；常报 FID-30k / FID-50k）；小样本估计有偏、方差大；
- 对**预处理**（缩到 299×299、归一化）、**Inception 权重版本**、样本数极其敏感 → 只有同一套 evaluator + 同样样本量下可比，跨论文数字不可直接比；
- 不看 prompt，**不测文本跟随**，也不能用于单张图/单条视频的可用性判断。

---

## 3. FVD · Fréchet Video Distance

**出处**：Unterthiner et al., *Towards Accurate Generative Models of Video: A New Metric & Challenges*（arXiv:1812.01717）。

**定义**：FID 的视频版——把 Inception 换成视频特征提取器（最常用在 Kinetics-400 上预训练的 **I3D**；也有 VideoMAE 等变体），对视频片段提特征后，套用与 FID 完全相同的 Fréchet 距离公式。

**要点 / 局限**
- **越低越好**；同时反映画质、多样性和**时序一致性**；
- 对 **fps、分辨率、片段长度、抽帧方式、特征提取器、样本量** 都敏感；
- 不同提取器（I3D vs VideoMAE）的结果**不可比**；通常需要几百到上千段真实视频作参考，计算慢、吃显存；
- 报告时必须写清：`FVD (I3D, Kinetics-400) + 数据集 + 片段长度/帧率 + 样本量`。

---

## 4. CLIPSIM · CLIP Similarity

**出处**：CLIP（Radford et al., 2021, arXiv:2103.00020）；作为图文对齐指标常用形式见 CLIPScore（Hessel et al., 2021, arXiv:2104.08718）。

**定义**：用 CLIP 编码文本 prompt 与图像（视频取各帧），算余弦相似度，对帧取平均：

$$\mathrm{CLIPSIM}=\frac{1}{T}\sum_{t=1}^{T}\cos\!\big(E_{\text{text}}(\text{prompt}),\ E_{\text{img}}(x_t)\big)$$

常用变体 CLIPScore：`2.5 × max(0, cos) × 100`。

**要点 / 局限**
- **越高越好**；衡量「文本—生成内容是否对齐（指令跟随）」；
- **不需要参考图**，可单条计算；
- 只测语义对齐：**不测画质、不测多样性、不测时序运动是否合理**；
- 分数尺度依赖 CLIP backbone，跨模型权重不可直接比较；
- 对细粒度细节（数量、动作顺序、文字渲染）不敏感。

> 区分：**CLIP-I** 是图–图相似度（两张图之间），**CLIPSIM** 是图–文相似度（生成内容与 prompt 之间）。VideoQC 的 T3.1 `clip_i` 实现的是「抽帧 vs prompt」的 CLIP 余弦，属于 CLIPSIM 这一族。

---

## 5. 横向对照

| 指标 | 测什么 | 需要参考数据 | 粒度 | 方向 | 主要坑 |
|---|---|---|---|---|---|
| IS | 质量 + 多样性（ImageNet 域） | 否 | 一批 | ↑ | 易刷分、不看 prompt |
| FID | 特征分布质量 + 多样性 | 是（图像） | 一批 | ↓ | 样本量 / 预处理 / 版本敏感 |
| FVD | 视频画质 + 多样性 + 时序 | 是（视频） | 一批 | ↓ | 对 fps / 分辨率 / 抽帧 / 提取器敏感，贵 |
| CLIPSIM | 文本跟随 / 语义对齐 | 否 | 单条 / 一批 | ↑ | 不测质量与时序，CLIP 版本有关 |

---

## 6. 在 VideoQC 里的使用边界

1. **在线门禁 / 单条评分：不用 IS / FID / FVD。** 它们是分布级指标，需要参考集与足够样本量，对「这一条视频能不能用」没有直接对应关系（见 `docs/metric_definitions.md §8`：「不纳入在线门禁」）。
2. **单条语义对齐：用 T3.1 / T3.2。** T3.1 `clip_i`（CLIPSIM 家族的实例级用法）+ T3.2 VLM rubric 补足 CLIP 对动作/细节/语义缺失不敏感的短板。
3. **离线模型对比（可选）**：只有在比较「生成器整体水平」时才考虑 FID / FVD；必须固定 evaluator、样本量、抽帧/分辨率与模型版本，并在报告里写明口径，数值不可跨口径比较。
4. **为什么不做单一标量**：VBench 与 VideoScore 都指出 IS / FID / FVD / CLIPSIM 与人类判断不一致、单分数掩盖强弱项（见 `docs/reading_notes.md` 第 1、2 节）——这正是 VideoQC 采用「多维 + 人工对齐 + 三档决策」的原因。
5. 若未来离线评测引入 FID / FVD：同步更新 `configs/metrics.yaml` 版本与 `report.meta.models`，并升 `docs/metric_definitions.md` 版本号。

---

## 7. 参考

- VBench: *Comprehensive Benchmark Suite for Video Generative Models* — arXiv:2311.17982（对 IS/FID/FVD/CLIPSIM 的批评与 16 维拆解）
- VideoScore: *Building Automatic Metrics to Simulate Fine-grained Human Feedback for Video Generation* — arXiv:2406.15252（分布指标不能评价单个输出）
- IS: Salimans et al., *Improved Techniques for Training GANs* — arXiv:1606.03498
- FID: Heusel et al., *GANs Trained by a Two Time-Scale Update Rule...* — arXiv:1706.08500
- FVD: Unterthiner et al., *Towards Accurate Generative Models of Video* — arXiv:1812.01717
- CLIP: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* — arXiv:2103.00020
- CLIPScore: Hessel et al., *CLIPScore: A Reference-free Evaluation Metric for Image Captioning* — arXiv:2104.08718
