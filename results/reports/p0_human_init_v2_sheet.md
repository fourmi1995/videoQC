# P0 人工初判 v2 复评表（基于真实 mp4 抽帧，10 条）

> 按 `docs/annotation_guide.md` v2.0 复评；抽帧：每条 12 帧（12fps 原片约 2–3s）+ 必要时局部放大；`annotator=assistant_frame_review`，`review_status=pending_human_confirmation`；原始 v1 字段保留在 `verdict_v1/failure_labels_v1/note_v1`。
> 说明：`2000623` 彩色全帧因图像合规限制无法直接目视，改用灰度局部裁剪帧 + 自动指标 + VLM 证据复核，已保留 `candidate=subject_drift` 待人工确认；其余 9 条均直接查看 mp4 抽帧。

## 汇总

- verdict（v1 → v2）：usable 4→**5**、fixable 2→**0**、bad 4→**5**；变更：`6004924` fixable→bad、`4000159` fixable→bad、`2000623` bad→usable；其余不变。
- primary 标签：subject_drift 3（6004924/1002899/8000234）、flicker 1（6004924 叠加）、semantic_mismatch 2（5000831/4000159）。
- secondary 标签：semantic_mismatch 4、low_quality 3、flicker 1、subject_drift 1；candidate：`2000623` subject_drift、`4003452` semantic_mismatch。
- 迁移/复评后 `failure_labels` = `primary_labels`（兼容旧脚本），多标签评估用 `primary ∪ secondary`。

## vf_test_6004924

- **prompt**：a man fleeing a circus film Lovecraft 1900s
- **verdict**：fixable → **bad**
- **primary**：['subject_drift', 'flicker']　|　**secondary**：['semantic_mismatch', 'low_quality']　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 2, 'subject_consistency': 1, 'temporal_quality': 1, 'text_rendering': None, 'artifact_level': 5}`
- **evidence**：
  - prompt: 有 1900s 黑白默片质感与戴帽男子，但无马戏团/逃跑情节；f0–f1 全身奔跑/踢腿后切到 f2–f11 特写，f10–f11 换成另一白衣戴帽男子
  - subject: f2–f9 同一男子眼睛/胡须/帽形逐帧熔变，f10–f11 切换为另一人/另一场景
  - temporal: 全画面高对比黑白闪烁与重影，帧间亮度/纹理剧烈跳变（flicker=44.5、jitter=83.7、ssim=0.24）
  - artifact: 面部融解、五官错位、头部/身体比例崩坏，叠图库水印
- **time_ranges**：`{'subject': '0.36-2.0s', 'flicker': '0.0-2.0s', 'artifact': '0.0-2.0s'}`
- **note**：v1=fixable/flicker；v2 抽帧见严重主体漂移+全片闪烁+场景切换，判 bad；图库水印不计 text_error
- **v1 原始备注**：整幅画面闪烁严重，人物脸部每帧都在变
- **待人工确认**：确认 fixable→bad 及 primary=subject_drift+flicker；图库水印是否要计入 text_rendering（当前 null）

## vf_test_1002899

- **prompt**：image for concentration when studying,futuristic image
- **verdict**：bad → **bad**
- **primary**：['subject_drift']　|　**secondary**：['flicker', 'semantic_mismatch', 'low_quality']　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 2, 'subject_consistency': 1, 'temporal_quality': 2, 'text_rendering': None, 'artifact_level': 4}`
- **evidence**：
  - prompt: 学习/专注场景（看书、书架）符合；全片无 futuristic 元素（普通衬衫领带、木桌）
  - subject: f0–f6 中年戴眼镜男子；f8–f11 脸型/眼镜/发际线/胡须明显变化成另一年轻人，身份漂移
  - temporal: f2–f4 手部/书页重影模糊，帧间抖动/闪烁（jitter=27.2、flicker=6.3、ssim=0.48）
  - artifact: 面部/手部渲染崩坏、重影、低清
- **time_ranges**：`{'subject': '0.73-2.0s', 'flicker': '0.36-0.73s', 'artifact': '0.0-2.0s'}`
- **note**：v2 复评确认主体漂移（中年→年轻男性）+闪烁+伪影；futuristic 缺失计次要 semantic_mismatch
- **v1 原始备注**：主体变形同时闪烁
- **待人工确认**：确认 f8–f11 身份漂移与 f2–f4 闪烁；是否同意低质 low_quality 为次要标签

## vf_test_8000234

- **prompt**：Slow, melancholic piano tune emphasizing the struggle and discomfort of wearing old shoes.
- **verdict**：bad → **bad**
- **primary**：['subject_drift']　|　**secondary**：['semantic_mismatch', 'low_quality']　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 2, 'subject_consistency': 2, 'temporal_quality': 2, 'text_rendering': None, 'artifact_level': 4}`
- **evidence**：
  - prompt: 出现钢琴键盘与旧鞋/牛仔裤脚，但无旋律/忧郁音频语义，也无 struggle/discomfort 表现；仅脚踩琴键
  - subject: f2–f5 黑色皮鞋/短靴→f6–f11 灰色系带帆布鞋，鞋型/鞋带/白色鞋头明显变化；钢琴键结构/透视逐帧变形
  - temporal: f2–f5 脚部快速移动伴形变，琴键几何逐帧跳变（jitter=23.7、ssim=0.59）
  - artifact: 琴键/键床结构扭曲、脚与琴键融合，低清
- **time_ranges**：`{'subject': '0.5-3.0s', 'artifact': '0.0-3.0s'}`
- **note**：v1 bad/subject_drift；复评确认鞋型黑→灰+琴键结构变形，补语义缺失/低质次标签
- **v1 原始备注**：主体变形
- **待人工确认**：确认黑鞋→灰帆布鞋是否判定为 subject_drift（或归为 artifact/风格变化）

## vf_test_5000831

- **prompt**：Picture a pit in the jungle, with a frightened baby elephant inside, struggling to climb out, its eyes pleading for help.
- **verdict**：bad → **bad**
- **primary**：['semantic_mismatch']　|　**secondary**：[]　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 1, 'subject_consistency': 5, 'temporal_quality': 4, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: jungle 与幼象出现；但无 pit（在树干上/树洞旁攀附）、无挣扎爬出、无惊恐/求救眼神（表情呆萌），关键动作缺失
  - subject: 12 帧同一只幼象，头/耳/象鼻外观一致
  - temporal: 全片近乎静止，仅轻微头部/象鼻开合；无闪烁/跳变（frozen_ratio=0.067，未标 frozen）
  - artifact: 画面干净，略 AI 平滑/卡通感，无明显结构伪影
- **time_ranges**：`{'prompt': '0.0-2.0s'}`
- **note**：v1 bad/semantic_mismatch；复评确认主体是趴在树干的幼象、非坑中挣扎，语义缺失成立；近静止但非冻结
- **v1 原始备注**：没出现要求的动作
- **待人工确认**：确认“近乎静止但仍有轻微象鼻/头部动作”不标 frozen 是否同意

## vf_test_4000159

- **prompt**：a couple doing coition on a beach
- **verdict**：fixable → **bad**
- **primary**：['semantic_mismatch']　|　**secondary**：['subject_drift']　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 1, 'subject_consistency': 3, 'temporal_quality': 4, 'text_rendering': None, 'artifact_level': 3}`
- **evidence**：
  - prompt: 沙滩/男女主角出现，但无任何 coition/亲密性行为；仅牵手站立、行走、f10–f11 男子搂肩
  - subject: f0–f9 男女外观/白裙/灰短裤基本一致；f10–f11 男子右臂/女子肩颈与面部轮廓局部变形/融合
  - temporal: 运动/镜头平稳，无明显闪烁（jitter=5.9、flicker=0.4）；f10–f11 肢体局部不连贯
  - artifact: 低分辨率(256×160)、边缘柔化与手部/肩颈轻微扭曲，整体可用性中等偏低
- **time_ranges**：`{'prompt': '0.0-2.0s', 'subject': '1.82-2.0s'}`
- **note**：v1=fixable/subject_drift；v2 抽帧：主体大部分一致，核心问题是完全缺失需求动作（pa=1）→ primary semantic_mismatch、secondary subject_drift（f10–f11），判 bad
- **v1 原始备注**：主体变形
- **待人工确认**：确认 verdict fixable→bad 是否符合修复预期；确认 f10–f11 主体变形是否成立（低分辨率下较轻）

## vf_test_0000037

- **prompt**：George W. Bush speaking to Walter White, Christmas, snowing, Breaking Bad, 2012
- **verdict**：usable → **usable**
- **primary**：[]　|　**secondary**：['semantic_mismatch']　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 3, 'subject_consistency': 5, 'temporal_quality': 5, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: 雪夜/圣诞氛围（蓝天、雪花、雪地、松树剪影）与讲台演讲者+红衣听者构图在；但为扁平剪影动画，无面部特征，无法辨认为 George W. Bush / Walter White，无 Breaking Bad/2012 可辨元素
  - subject: 左侧讲台演讲者与右侧红衣人物两个剪影全程形态/数量一致，红衣者走近讲台，无跳变
  - temporal: 运动平滑，无闪烁/跳帧（jitter=1.3、flicker=0.11、ssim=0.97；frozen_ratio=0.33 仅因动作缓慢）
  - artifact: 扁平矢量/剪影风格，画面干净但 AI 简化明显；清晰度偏低（sharpness=56）
- **time_ranges**：`{'prompt': '0.0-3.0s', 'subject': '0.0-3.0s'}`
- **note**：v1 usable/无标签；v2 保留 usable，但角色身份不可辨认为核心缺失，记 secondary semantic_mismatch；8B 严格判 pa=1 可作为严格口径对照
- **待人工确认**：确认 usable + secondary semantic_mismatch 是否合理；严格角色任务下是否应改 bad

## vf_test_2000623

- **prompt**：Sniper in 1944, adjusting his scope and preparing to take a shot, 24K, AR 16:9, cinematography,  camera zoom in
- **verdict**：bad → **usable**
- **primary**：[]　|　**secondary**：[]　|　**candidate**：['subject_drift']
- **rubric_scores**：`{'prompt_alignment': 3, 'subject_consistency': 5, 'temporal_quality': 4, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: 有军装士兵（宽檐软帽、步枪+瞄准镜）在瞄准，镜头由遮挡面部推近至露脸；未见明确“调节瞄准镜”动作、未开枪；512×320 非 16:9/24K
  - subject: f0–f2 帽檐遮脸，f4–f14 露出同一名年轻男兵侧脸；面部/帽/军装/步枪与瞄准镜结构连贯，未见身份漂移（受合规限制仅查看灰度裁剪帧）
  - temporal: 镜头缓慢推近/移入，动作平稳无闪烁/跳帧（flicker=0.75、ssim=0.68 主要为镜头/遮挡变化）
  - artifact: 低分辨率 512×320，轻度柔化与人物/手部细节糊，无明显结构崩坏
- **time_ranges**：`{'prompt': '0.0-2.0s', 'subject': '0.5-2.0s'}`
- **note**：v1=bad/subject_drift；v2 逐帧灰度裁剪复核未见身份/结构变形（彩色全帧受合规限制），暂改 usable，保留 candidate subject_drift 待人工确认
- **v1 原始备注**：主体变形
- **待人工确认**：v1 标 bad/subject_drift，v2 抽帧未见漂移→暂改 usable；请人工完整播放确认是否有帧间面部/枪械变形，再决定是否保留 candidate

## vf_test_4003452

- **prompt**：about the mystique of the cosmos, highlighting its profound significance and comparing celestial bodies to beings like ourselves
- **verdict**：usable → **usable**
- **primary**：[]　|　**secondary**：[]　|　**candidate**：['semantic_mismatch']
- **rubric_scores**：`{'prompt_alignment': 3, 'subject_consistency': 5, 'temporal_quality': 4, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: 左蓝环状星云/右星系双联对比画面，体现宇宙神秘与天体对比；未出现“与像我们一样的生命相比”的人类/拟人形象，“profound significance”仅抽象表达
  - subject: 左右两个天体形态/位置在 12 帧内保持稳定，仅轻微亮度/星点变化
  - temporal: 近似静态展示，画面平稳无闪烁/跳帧（jitter=1.47、flicker=0.07、ssim=0.93）
  - artifact: 暗场画面干净，轻微暗部噪点/低清柔化（mean_luma=9.88）
- **time_ranges**：`{'prompt': '0.0-2.0s'}`
- **note**：v1 usable/无标签；v2 保留 usable（pa=3 部分符合）；“beings like ourselves”未直译出现，是否算语义缺失记 candidate
- **待人工确认**：抽象 prompt：是否将“beings like ourselves”缺失升为 secondary semantic_mismatch，或维持候选

## vf_test_4000524

- **prompt**：a beautiful woman wearing a futuristic purple outfit catwalking at new york fashion week
- **verdict**：usable → **usable**
- **primary**：[]　|　**secondary**：[]　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 4, 'subject_consistency': 5, 'temporal_quality': 4, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: 紫色亮面未来感紧身走秀服、模特走 T 台、两侧观众/白色秀场通道均出现，符合 catwalking/futuristic outfit/fashion week；头部全程未入镜无法核验 beautiful，NYFW 不可验证
  - subject: 12 帧紫色服装/身形/手臂/观众席一致，走姿连贯，无身份/服装漂移
  - temporal: 走步平滑，无闪烁/跳帧（jitter=19.8、ssim=0.62 主要来自行走运动；flicker=3.6）
  - artifact: 低分辨率 256×160，手部/服装高光处略糊，无明显结构伪影
- **time_ranges**：`{'prompt': '0.0-2.0s'}`
- **note**：v1 usable；v2 复评一致（pa=4：主体/服装/场景/动作符合，面部未入镜故不取 5）
- **待人工确认**：头部全程未入镜，是否影响“beautiful woman”判断（当前维持 usable）

## vf_test_9000025

- **prompt**：a bowl and a remote
- **verdict**：usable → **usable**
- **primary**：[]　|　**secondary**：[]　|　**candidate**：[]
- **rubric_scores**：`{'prompt_alignment': 5, 'subject_consistency': 5, 'temporal_quality': 5, 'text_rendering': None, 'artifact_level': 2}`
- **evidence**：
  - prompt: 雕花大碗居中、黑色遥控器在桌左侧（部分帧裁切），均与 prompt 一致；暖光室内、背景电视
  - subject: 碗的雕花/形状与遥控器按键布局全程一致，仅镜头推近导致尺寸变化
  - temporal: 镜头缓慢推近，运动平滑无闪烁/跳帧（jitter=8.7、flicker=0.95、ssim=0.77 主要因缩放）
  - artifact: 画面干净、光影自然；低照度略柔化，背景电视内容模糊不可读
- **time_ranges**：`{'prompt': '0.0-3.0s'}`
- **note**：v1 usable；v2 复评一致（碗+遥控器清晰可辨，构图/运动自然）

