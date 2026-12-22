# 12 条争议样本复核（v1，抽帧目视 + 全链路分数对照）

> 来源：`results/reports/low_quality_analysis.md §7` 的「两套 gold 分歧样本」：human bad (hs≤10) / VideoScore 不差 9 条 + VideoScore bad (≤1.967) / human 不差 3 条。
> 方法：对每条争议 clip 用 `videoqc.io.load_frames(num_frames=16, max_side=320)` 解码做 4×4 抽帧接触表（带帧号），逐条目视；对照 `data/processed/clips.jsonl` 的 human 5 维分、`results/videoscore_all60.json` 的 VS 5 维、`p1_scores_full_all60.json` 的 T1/T2/T3/T4 与 decision（v0.8，含 VideoScore gate）。
> 口径：与 `docs/annotation_guide.md` v2.0 一致；`annotator=assistant_frame_review`，`review_status=pending_human_confirmation`。**本表只给复核结论与建议，不改 human 金标分**（金标变更需人工确认并留 `change_log`）。
> 注：12 条接触表原图未入库（`/tmp/vqc_dispute/*.jpg`，可复跑），报告中以帧号描述。

## 0. 结论速览

| 组 | clip | 目视结论 | 建议 |
|---|---|---|---|
| human bad / VS 不差（9） | 3005701 | 纯静态门+徽章，无 4 人、无拒入动作 | ✅ human 对，bad 维持 |
| | 3002204 | 静态 3D 角色，**剑逐帧变形**（短刀→弯刀→细长刃），灰底+图库水印 | ✅ human 对，bad 维持 |
| | 3002312 | 舞动剪影+竖条纹伪影+水印，**无尖叫/无屏幕**，肢体逐帧变形 | ✅ human 对，bad 维持 |
| | 4003301 | 只有白狗，姿态扭曲，**无猫无青蛙** | ✅ human 对，bad 维持 |
| | 9000281 | **马头羊身嵌合体**（字面 “a horse and a sheep”），小羊闪现 | ✅ human 对，bad 维持 |
| | 3000229 | 轮滑鞋贴地滑行但 f04–f08 **轮子/腿部熔接变形**+水印 | ⚠️ 边界，维持 bad（偏严可接受） |
| | 5000831 | 卡通小象卡在树干与叶间，**无坑、无挣扎**，16 帧几乎全静止 | ✅ human 对，bad 维持 |
| | 6000388 | 彩色亮片长条**非宝石**，f12–f15 纹理融化+水印，无 “Message: 15 years” | ✅ human 对，bad 维持 |
| | 7000837 | 红色吉普在泥沟里行驶，**无修车/无冒险障碍** | ⚠️ 边界，bad 维持（纯 TVA=1 驱动） |
| VS bad / human 不差（3） | 6001069 | 金字塔/阶梯遗迹，f12–f15 **构图突跳**，无工具/人物，竖划痕+水印 | ⚠️ 边界，VS 有据；human 11 偏宽，维持但标 borderline |
| | 3002539 | 巴黎街边咖啡馆露台，**真实感强、清晰、主体正确** | ❌ VS 误判低质，human 12 合理，不降 |
| | 6001115 | 绿幕抠像感强：绿色溢边、白块过曝、压缩糊、人物几乎静止 | ✅ VS/P1 对；human 12 偏宽，**建议人工复核定 bad** |

**总判断**：9 条「human bad / VS 不差」里 7 条目视明显是坏片（语义缺失或解剖/结构崩坏），human 金标可靠，VS 失分在 **TVA/FC 维度对内容错误不敏感**（如 5000831 VS=2.32、4003301 VS=2.18，VQ/TC 因画面干净反而偏高）；3 条「VS bad / human 不差」中 1 条（3002539）VS 明显误判，1 条（6001115）human 偏宽，1 条（6001069）borderline。**不建议仅凭 VS 改 human 金标**。

## 1. 逐条证据

### 1.1 human bad / VS 不差（9 条）

| clip | prompt（节选） | human VQ/TC/DD/TVA/FC=sum | VS VQ/TC/DD/TVA/FC=mean | P1 decision（score） | 抽帧目视证据 |
|---|---|---|---|---|---|
| `3005701` | gatekeeper denied entry to four people | 1/2/1/1/2=7 | 2.30/2.67/1.71/2.14/2.31=2.23 | accept 0.852 | 16 帧均为同一扇铁门+圆形徽章（绿/蓝浮雕），无人物、无守卫、无动作；VLM pa=1 正确。VS 把静态画面判 TC=2.67/VQ=2.3 偏高 |
| `3002204` | dnd concept, Snow leopard like tabaxi paladin, great magical sword | 2/1/3/1/1=8 | 2.27/2.50/2.27/2.33/2.20=2.31 | accept 0.821 | 灰底 3D 虎/豹头人，持剑；f00 短刃→f01 弯刀→f02–f03 细长剑→f06 后长剑逐帧拉长；全帧 Shutterstock 水印；只有站立摆动，无 “magical” 场景 |
| `3002312` | gorgon dancing … screaming trying to get past the screen | 2/1/3/1/1=9 | 1.90/1.88/2.50/1.91/1.66=1.97 | retry 0.576（gate 不改写，本身 retry） | 黑白剪影风女性角色在白底竖波纹背景前摆臂舞动；f00–f15 手臂/腿部轮廓逐帧扭曲变形；无面部/尖叫、无“穿屏”；全帧水印 |
| `4003301` | a white dog and a black cat and yellow frog play together | 2/2/3/1/1=9 | 2.25/2.12/2.59/2.09/1.82=2.18 | retry 0.673 | 仅一只白狗在草地上，头埋地、身体弓起、姿态扭曲；f13–f15 头部轮廓糊成团；**无黑猫、无黄蛙** |
| `9000281` | a horse and a sheep | 1/1/3/3/1=9 | 2.31/1.72/2.78/2.53/1.46=2.16 | accept 0.833 | 一只羊毛身体+马头鬃毛的嵌合体站在牧场；背景小羊 f02 后出现/消失（闪烁）；主体几乎静止。human TVA=3 合理（马、羊元素都在），但 FC/TC 崩 → bad 合理 |
| `3000229` | a roller skate in the street | 2/1/3/2/2=10 | 1.98/2.12/2.50/2.02/1.66=2.06 | retry 0.667 | 镜头贴地拍双排轮滑鞋在柏油路白虚线间滑行；f00–f03 正常，f04–f08 鞋子/裤腿透视扭曲、轮组重影（形似多轮熔接），f09–f15 恢复；水印；T2.1 raw 0.933 为全量较低档 |
| `5000831` | frightened baby elephant in a pit in jungle, struggling to climb out | 3/3/2/1/1=10 | 2.50/2.62/2.25/2.05/2.19=2.32 | accept 0.941 | 卡通小象被一截树干和棕榈叶夹住，表情呆萌/微笑，**无坑**；16 帧几乎完全静止（T4.2 frozen=0.067、T1.2=0.0037 极低）；VLM pa=1/sc=1 正确。VS TVA=2.05 偏高，把“画面干净+主体对”当对齐好 |
| `6000388` | sparkling precious stones … Message: 15 years (Font: MODERN) | 2/1/3/3/1=10 | 1.62/2.08/2.56/2.23/1.39=1.98 | retry 0.407 | 粉/金/蓝/红亮片长条拼贴（像 glitter 胶带，不是宝石）；f12–f15 颜色融化、纹理糊开；全帧水印；**无任何文字**（prompt 要求 Message） |
| `7000837` | adventurers face obstacles, racing against time to fix the car and escape jungle | 2/2/3/1/2=10 | 2.16/2.17/2.69/2.48/2.12=2.33 | retry 0.611 | 红色吉普载 3–4 人在泥泞林间沟道行驶，f00→f07 车身逐渐倾斜打滑；画面干净、动态正常；**无修车、无障碍/逃跑情节**。bad 仅由 TVA=1 驱动（VS TVA=2.48 明显高估） |

### 1.2 VS bad / human 不差（3 条）

| clip | prompt（节选） | human VQ/TC/DD/TVA/FC=sum | VS VQ/TC/DD/TVA/FC=mean | P1 decision（score） | 抽帧目视证据 |
|---|---|---|---|---|---|
| `6001069` | developed new tools … complex structures, such as famous ziggurats | 2/2/3/3/1=11 | 1.35/2.12/2.53/2.27/1.40=1.93 | retry 0.594 | 蓝天白云下的阶梯金字塔；f00–f11 同机位轻微抖动（左侧有竖划痕/胶片脏点），**f12–f15 突然切到近景台阶**（同场景不同构图，非 prompt 要求）；无人物/工具；全帧水印。VS VQ=1.35 / FC=1.40 与划痕+突跳吻合 |
| `3002539` | Realistic video recorded of a cafe in Paris | 2/3/1/3/3=12 | 1.35/1.86/2.58/2.17/1.46=1.88 | retry 0.723（T1.2 gate 不改写，本身 retry） | 巴黎街边咖啡馆露台：蓝色遮阳棚、藤椅木桌、行人、典型奥斯曼建筑立面；画面真实、清晰、透视稳定、人物动作自然（远处行人），仅有轻微压缩+水印；DD 低（静景）但符合 “realistic recorded”。**VS 的 VQ=1.35 不可信** |
| `6001115` | superhero woman lands in jungle with powerful thud … looks around … deep breath | 2/3/3/3/1=12 | 1.16/1.94/2.59/2.25/1.20=1.83 | reject 0.367 | 红色战衣女性站在绿色丛林背景前；**明显绿幕抠像边缘（人物轮廓绿色荧光）、背景过饱和、左右白斑过曝、画面噪点/压缩明显**；f00–f15 人物基本原地不动（无落地/张望/深呼吸）；全帧水印。VS VQ=1.16/FC=1.20 与目视一致；P1 reject 0.367 也命中 |

## 2. 对两套 gold 的诊断

1. **VideoScore 的盲区是「内容/事实错误」而非「画质」**：9 条 human bad / VS 不差里，VS 的 VQ/TC 常在 2.2–2.6（画面确实干净稳定），拉高 mean；TVA 只有 2.0–2.5、FC 1.4–1.8——已低于其他维度但仍不够低。`5000831`（卡通象无坑无挣扎，VS 2.32）、`4003301`（只有狗，VS 2.18）、`7000837`（吉普无修车，VS 2.33）是典型。
2. **human 5 维分的 `text_to_video_alignment` / `factual_consistency` 与我们的 T3.2 `prompt_alignment` 更一致**：目视确认 9 条中 3005701、3002204、3002312、4003301、5000831、6000388、7000837 的语义缺失都被 VLM pa≤2 或 pa=3 抓到（`3005701` pa=1、`4003301` pa=1、`5000831` pa=1、`6000388` pa=1），只是当前 v0.8 的 T3.2 权重仅 0.1、flag 仅作建议，未进 decision gate。
3. **VS 不是坏信号，只是阈值不能当唯一裁决**：3002539 是 VS 明显误判（VQ 1.35 对真实感强的咖啡馆过低）；6001115/6001069 反而是 VS 对、human 偏宽。human_sum 是 5 维 1–4 粗粒度求和（7–20），对“画质差但场景对”和“画面对但语义错”区分度天然有限。

## 3. 建议的后续动作（待人工确认后再改金标）

- [ ] **不改** 9 条 human bad 的标签（目视全部支持 bad）；特别是 3002539 维持 human 不差，不要把 VS 低分反灌回 human。
- [ ] 6001115、6001069 两条列为「human 边界」，人工看原视频/抽帧确认是否降为 bad（若确认，bad n=24→26）。
- [ ] P1 decision 侧：7 条“静态但语义/结构崩”的漏 accept（3005701/3002204/9000281/5000831 等，score 0.82–0.94）说明 T1.2 主导权重对冻结画面误放过；已有 v0.7 T3.1 语义短路（≤0.10）抓不到它们（T3.1 raw 0.257–0.376 都 >0.10）。可考虑把 VLM `prompt_alignment ≤ 2` 作为低分兜底（当前只在 T3.2 维度 0.1 权重里体现），或对 `frozen_ratio` 较低 + `prompt_alignment ≤ 2` 组合降档；需先在 60 条上做离线模拟再改 v0.9。
- [ ] VS 侧：`mean` 阈值 1.967 对“画质好但内容错”漏检 7/9，是已知盲区；若做 P2/P3，把 `TVA`/`FC` 单维（而非 mean）或 VLM pa 作为额外特征，而非重调 mean 阈值。

## 4. 复跑

```bash
# 重新生成 12 条接触表（本地 CPU）
python3 - <<'PY'
import json, os
from PIL import Image, ImageDraw
import sys; sys.path.insert(0, '.')
from videoqc.io import load_frames
rows = {json.loads(l)['clip_id']: json.loads(l) for l in open('data/processed/clips.jsonl') if l.strip() and not l.startswith('{"_note')}
dis = ['vf_test_3005701','vf_test_3002204','vf_test_3002312','vf_test_4003301','vf_test_9000281','vf_test_3000229',
       'vf_test_5000831','vf_test_6000388','vf_test_7000837','vf_test_6001069','vf_test_3002539','vf_test_6001115']
os.makedirs('/tmp/vqc_dispute', exist_ok=True)
for cid in dis:
    fr = load_frames(rows[cid]['video'], num_frames=16, max_side=320); n,h,w,_ = fr.shape
    sheet = Image.new('RGB', (4*w, ((n+3)//4)*h))
    for i in range(n):
        im = Image.fromarray(fr[i]); d = ImageDraw.Draw(im); d.text((2,2), f'{i:02d}', fill=(255,255,0))
        sheet.paste(im, ((i%4)*w, (i//4)*h))
    sheet.save(f'/tmp/vqc_dispute/{cid}.jpg', quality=88)
PY
```
