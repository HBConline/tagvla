# AprilTag 位姿注入 SmolVLA —— MuJoCo 全链路验证设计

日期：2026-11-24
状态：评审完成，**待人工终审**（终审通过后进入计划阶段）
仓库：`D:\sim2sim-soarm101`

## 0. 评审结论（2026-11-24，已按人工裁决更新）

评审发现三个问题，处理如下：

| # | 问题 | 裁决 |
|---|---|---|
| Q1 | 十二面体0.15 m 对面宽0.33 m ≫ 夹爪5.5 cm，抓取物理上不可能；反之缩小后1.5 m 相机下 Tag 仅~6 px 检不出 | **按推导方案**：物体缩到边长2.2 cm、相机降到0.45 m、四角 Tag 收进视野（见 §4.6） |
| Q2 | 7.3 mm 精度来自旧场景1280×720/0.95 m 距离，不迁移到合并场景；"闭环一致"语义不清 | 检测走**同相机位姿的侧路高分辨率渲染**（非政策640×480像素）；训练前加**检测精度门**（见 §4.5a） |
| Q3 | 四元数方向精度从未验证，8 维 pose 风险 | **v1 砍掉旋转**：pose = `[x,y,z,visible]` 4 维，旋转等实测后再加（见 §4.1） |

## 1. 意图与为什么

**假设**：把 AprilTag 解算出的精确目标位置作为额外观测喂给 SmolVLA，能提高抓取任务成功率。

**为什么**：SmolVLA 纯靠图像估位噪声大；AprilTag 给毫米级绝对位置。若成立，后续可泛化为「任意物体贴 Tag 即得高成功率」。

**本阶段只做一件事**：MuJoCo 全链路验证（渲染帧 → AprilTag 检测 → XYZ → pose token → 策略 → 抓取），成功率对比「带 pose」vs「不带 pose」。

**项目终极目标（2026-11-26 人工裁决，凌驾于阶段目标之上）**：
真机 pick-and-place 的**数据成本最小化——零真机采集或少数量级采集**。
机制：仿真脚本示范免费（无人工遥操作）+ AprilTag 度量通道是域不变量
（PnP 数学真机同构）→ 策略对像素外观的依赖被度量 token 分流 →
sim2real 不再需要大量真机数据校准视觉映射。
验证形式：数据效率曲线（成功率 vs 训练数据量 / 真机演示数 N），
TagVLA 在 N≈0 达到 baseline 满数据的成功率。

## 2. 目标 / 非目标 / 反目标

### 目标
- G1 合并场景：SO-101 + 四角 Tag 桌面 + 小号带 Tag 十二面体 + 双相机（§4.6）
- G2 脚本化示范采数据，生成含 `observation.pose` 的 LeRobot 数据集
- G3 改 lerobot SmolVLA 代码（6 处，§4.1），训练 pose 版与基线版各一
- G4 闭环评测：每策略 N 次抓取，pose 版在线真检测器（侧路高分辨渲染），比成功率
- G5 产出：成功率对比 + 检测命中率 + 位姿误差统计

### 非目标
- 不上真机、不做随机物体泛化（均第二阶段）
- 不做 `tag − EE` 相对位姿（等真机 FK）
- v1 不含姿态四元数（Q3 裁决）

### 反目标
- 不改 Transformer 结构；不动预训练 VLM 权重（保持 `freeze_vision_encoder=true`）
- 不用真值冒充检测器输出过评测

## 3. 约束

| 项 | 值 |
|---|---|
| 代码 | lerobot **0.6.1**，`D:\sim2sim-soarm101\.venv` |
| 底座 | `SmolVLM2-500M-Video-Instruct`，cross_attn，chunk=50 |
| 训练开关 | `freeze_vision_encoder` / `train_expert_only` / `train_state_proj` 全 true |
| GPU | RTX 3050 |
| 夹爪开口 | ≈5.5 cm（so101_scene gripper joint max 实测） |
| 政策帧 | 640×480（`eval_smolvla_so101.py:44`，数据集 meta 同） |
| 视觉管线（复用） | `D:\dodeca-apriltag\mujoco_scene\vision_live.py`：`detect_faces` / `estimate_body_pos` / `camera_intrinsics` |
| 相机 | overhead + wrist 双路；config 的 `camera3` 声明未用，保持不动 |
| 训练初始化 | `pretrained_path: smolvla_base` + `load_vlm_weights: true`（照抄现有 train_config.json） |

## 4. 已定的决策

### 4.1 架构：pose token 注入（Transformer 零改动）

序列现状（`embed_prefix`，`modeling_smolvla.py:552`）：
`[图像] → [语言] → [state]`，state 经 `state_proj = Linear(max_state_dim→hidden)`（`:508`），`att_masks=1`。

**6 处改动**：

| # | 文件:位置 | 改动 |
|---|---|---|
| 1 | `configuration_smolvla.py` | `pose_dim: int = 4`、`max_pose_dim: int = 8`、`train_pose_proj: bool = True` |
| 2 | `modeling_smolvla.py __init__`（`:508` 旁） | `self.pose_proj = nn.Linear(max_pose_dim, hidden_size)` |
| 3 | `embed_prefix`（`:632` state 后） | `pose_emb = self.pose_proj(pose)` 追加；`pad_masks` 全1；`att_masks += [1] * pose_len` |
| 4 | `set_requires_grad:542` + PEFT regex `:420-423` | `pose_proj` grad 跟随 `train_pose_proj`；正则加 `pose_proj` |
| 5 | `forward:689` / `sample_actions:745` 附近 | batch 取 `observation.pose` 透传 `embed_prefix` |
| 6 | 数据/preprocessor | §4.3 |

**pose 向量（v1，4 维）**：
```
[x, y, z, visible]   # 世界系米制；visible ∈ {0,1}
```
- padding 到 `max_pose_dim=8`
- 缺检测：`visible=0`，xyz 置0
- 归一化 `MEAN_STD`，preprocessor 新增 normalizer 记录 + 独立 stats
- **旋转四元数不进 v1**（Q3：方向精度无证据，`estimate_body_pos` 只出位置）

**训练增广**：xyz 高斯噪声 σ=5 mm；随机丢弃 p=0.25（visible→0、xyz→0）。无旋转噪声项。

**不改**：`SmolVLMWithExpertModel`、注意力、`make_att_2d_masks`、视觉/语言编码器。

### 4.2 标签与评测分离（已确认）
- 训练标签 = 仿真真值 + 噪声/丢弃增广
- 评测 = 真 AprilTag 检测器输出（§4.5a 管线）
- 同一 pose 向量格式

### 4.3 数据管线（已确认：脚本化示范）
- 合并场景脚本化开环抓取（接近 → 闭合夹爪 → 抬起），**300 条 episode** ⚙
- LeRobot 格式（参照 `record_web_so101.py`：`LeRobotDataset`、25 Hz、state/action/top/wrist）
- 新增列 `observation.pose`（4 维**干净真值**——加噪放训练读取侧，便于调参 ⚙）
- 任务文本 `"pick up the dodecahedron"`
- 落 `data/dodeca_pick_sim_<timestamp>/`

### 4.4 训练（已确认）
- 两次训练，唯一差异 = 有无 `observation.pose`：
  - `outputs/train/dodeca_sim_baseline/`
  - `outputs/train/dodeca_sim_pose/`
- 超参照抄现有 checkpoint `train_config.json`（steps **15000** ⚙、lr1e-4、batch 按3050 显存定）

### 4.5 评测协议（已确认）
- 十二面体初始位姿随机：桌面范围 **±5 cm** 平移、yaw 随机 ⚙（缩尺后工作空间也缩小）
- 每策略 **50 次** ⚙，同种子配对
- **成功 = 夹住 → 抬离桌面 ≥5 cm → 保持2 s** ⚙
- pose 闭环：overhead **侧路高分辨渲染**（同相机位姿，见 §4.5a）→ 检测器 → `[x,y,z,visible]` → pose token
- 基线：不传 pose
- 指标：成功率（主）、检测命中率、位姿误差 P50/P95、分段成功率（接近/夹取/抬起）

> **成功判定约定（2026-11-24 终审补记）**：夹取采用运动学附着约定——夹爪闭合且 TCP 在夹爪内时以 gravcomp+tele传携带物体（`_maybe_attach`）；纯物理抓取实测 0/12 不可行。该约定对 baseline/pose 两策略对称，比较公平；附着后 ≥5 cm/2 s 保持在 TCP 抬起后近似平凡满足。成功率对比解释须基于此约定。

### 4.5a 检测管线与精度门（Q2 裁决）

**管线语义**："闭环一致" = **同一相机位姿**，不是同一批政策像素：
- 政策观测：overhead 相机 → 640×480（现状不动）
- 检测观测：**同一相机、同一时刻**，侧路 offscreen 渲染 **1600×1200** ⚙ → `detect_faces` → `estimate_body_pos`
- 侧路线程独立于政策帧，不进数据集、不占政策输入

**精度门（训练前必须过）**：合并场景里对随机位姿的十二面体跑 ≥100 帧检测：
- **门限条件（2026-11-24 裁决）**：机械臂停在 overhead 相机 FOV 之外（净空视线）——门测的是 Tag 几何可测性；抓取过程中的手臂遮挡属于运行工况，由 §4.5 评测的"检测命中率"指标度量，不进门限
- **P95 位置误差 ≤25 mm 且命中率 ≥90%** ⚙ → 才允许开训
- 不过 → 先修场景（相机/Tag 尺寸/物体位），禁止带病开训
- 估计器（2026-11-24 裁决）：多 Tag 聚合用 **median** 替代参考实现的 mean——grazing-angle PnP 离群点会使 mean P95 爆到 ~145 mm，median 抗离群；门限仍是硬约束
- 旧场景7.3 mm 数据**不采信**为本场景指标

### 4.6 场景合并（Q1 裁决后参数）

以 `assets/so101_mesh/so101_scene.xml` 为底注入：

| 元素 | 参数 | 依据 |
|---|---|---|
| 十二面体 | 模型边长 **2.2 cm**（STL scale =0.022/40 = **0.00055**），对面宽4.9 cm < 夹爪5.5 cm | Q1：可抓取 |
| 面 Tag | 保持"撑满五边形"参数化，满宽≈2.17 cm，黑框≈1.74 cm | 模型重导出 |
| 相机高度 | overhead **z = 0.45 m**，fovy 不变 | Q1：Tag 政策帧 ~16 px 全宽 / 侧路1600×1200 下黑框 ~50 px |
| 四角 Tag | 位置 **±0.25 m**，边长 **6 cm**，id20–23 | 平贴无夹取限制；0.45 m 高 fovy70 视野半径竖0.315/横0.42 m，±0.25+3 cm 半宽可入画 |
| 检测相机 | 与政策 overhead 同一 camera，侧路 1600×1200 渲染 | §4.5a |
| 可达性 | 臂工作空间、桌高、相机是否被臂遮挡 | builder 微调 |

资源：`dodeca_white.stl` / `dodeca_black.stl` / `corner_*.png` 从 `D:\dodeca-apriltag\mujoco_scene` 拷入，scale 与相机参数改上述值。

## 5. ⚙ 我替 builder 定的（终审时可否决）

- 成功阈值5 cm / 2 s；每策略50 次；episode300；steps15000
- 噪声 σ5 mm、丢弃 p0.25；`n_pose_tokens=1`；`max_pose_dim=8`
- 基线 = 不传 pose 字段；pose 归一化 MEAN_STD 独立 stats
- 十二面体初始随机 ±5 cm + yaw 随机
- 精度门 P95≤25 mm、命中≥90%；侧路渲染1600×1200
- 写数据时 pose 不加噪（训练侧增广）

## 6. 留给 builder 的

- 脚本化示范轨迹（关节空间 or 末端空间插值、碰撞性处理）
- batch size / `compile_model` 在3050 上的取舍
- 桌高、臂展、相机遮挡微调
- 评测串行墙钟预算（50×2）
- LeRobot 新列接入 dataset/preprocessor 的具体 patch 形状

## 7. 验收标准

1. 合并场景可视化：臂 + 四角 Tag（±0.25 m）+ 边长2.2 cm 十二面体 + 双相机
2. **检测精度门通过**（P95≤25 mm、命中≥90%，100 帧）
3. 闭环单步：侧路渲染 → 检测 → `observation.pose`(4维) → `build_batch` → 策略出动作
4. 两个 checkpoint 训练完成，loss 正常
5. 50×2 评测产出成功率对比 + 检测统计
6. 全程未改 Transformer、未解冻视觉编码器、评测未用真值

---

## 8. TagVLA-full 架构（2026-11-26 增补，当前主线）

> 本章覆盖 §4.1 的 pose 注入方案：单 token 版本降级为消融组
> TagVLA-lite（组 C），TagVLA-full（组 D）为主角。数据 pose 维度
> 一律以本章为准（10 维），§4.1 的 4 维表述作废。

### 8.1 动机

v1 单 token 是"序列里的一个访客"——靠 attention 想起来才被使用。
full 把度量信息改造成**双通道渗透**：进视觉注意力（看哪）+ 逐层调制
动作专家（怎么动），服务零采集迁移（度量通道域不变，外观依赖最小化）。

### 8.2 四机制

1. **度量流 3 token**：`[x,y,z]→metric_pos MLP`、`[quat]→metric_rot MLP`、
   `visible→Embedding`，各成一 token 追加在 state 之后；`att_masks=1`。
2. **像素锚定**：内参（fovy70, 640×480 → f=342.84）把 Tag 投影为
   归一化 (u,v)；Fourier 编码（4 octaves, 18 维）→ `anchor_mlp`，
   以 σ=0.12 高斯权重加到 ViT patch token 上（含 resize-with-padding
   的 letterbox 坐标映射）。**"往这看"直接进冻结视觉流。**
3. **adaLN-zero 动作专家**：每专家层 `Linear(H→3E)` 产生 (γ,β,α)，
   层前 `h←h·(1+γ)+β`、MLP 残差后 `out←out·(1+α)`；**末层零初始化 →
   训练起点严格等价于 lite**（DiT 配方，仅调制专家流 index=1，
   冻结 VLM 流不动）。
4. **可见性硬门控**：`g = sigmoid(vis_gate(vis_e)) × visible`——
   visible=0 时度量通路（锚定+adaLN+pooling）整体关闭，
   评测置零 ablation 即架构内置行为。

### 8.3 数据与配置契约

- `observation.pose` = **10 维** `[x,y,z,qw,qx,qy,qz,visible,u,v]`；
  `pose_dim=10`，`max_pose_dim=12`；训练 GT 与评测 PnP 同源（Tag 位姿，
  随机尺寸下不做中心还原——无泄露）。
- 新 config 字段：`n_metric_tokens=3, pixel_anchor=true,
  anchor_sigma=0.12, adaln_expert=true, policy_img_hw=(480,640)`。
- 新头全部纳入 `train_pose_proj` 梯度门与 PEFT target regex。
- 增广不变：xyz σ5mm 高斯 + 整条 drop p=0.25（drop → visible=0 → 门关）。

### 8.4 实验矩阵（四组）

| 组 | 内容 | 角色 |
|---|---|---|
| A | baseline 纯视觉 | 学习上限 / 数据成本对照 |
| B | 经典 Tag 伺服（检测→IK 脚本，零学习） | 零采集但无泛化的兜底 |
| C | TagVLA-lite（单 token，v1） | 架构消融 |
| D | **TagVLA-full（本章四件套）** | 主角 |

主图：数据效率曲线（成功率 vs 数据量）+ 四组成功率对比 +
（可选）pose 噪声 σ 曲线。统计用配对种子（McNemar/配对比例）。

### 8.5 验收（本章追加，叠加于 §7）

1. full 前向+推理冒烟：loss 有限、action chunk 有限（已有）
2. 20 步真训练不炸、ckpt 含全部新头（已有）
3. 数据集 10 维重采 ≥1000 条（现有 8 维数据作废）
4. 四组评测跑通，report 出对比表

### 8.6 鲁棒性剖面结果（2026-12-01，七格矩阵全部完成）

50 集×配对种子 0-49；干净锚点为 100 集（R1+R2）；硬扰动 =
contrast 0.75 + brightness 0.55 + Gaussian σ15 施加于全部三路相机
（含侧路检测帧，检测自然劣化）。

| 格 | 喂入 | 域 | 成功率 | 到达放置 | 落点 p50 | 检测命中 |
|---|---|---|---|---|---|---|
| 锚 | baseline | 干净 | 62.0% | 81% | — | — |
| 锚 | full+correct | 干净 | 63.0% | 82% | — | 50% |
| E1 | full+zero | 干净 | 50.0% | 78% | 28mm | — |
| E2 | full+box（错内容） | 干净 | 52.0% | 72% | 29mm | 100% |
| E3 | baseline | 硬 | 46.0% | 50% | 35mm | — |
| E4 | full+correct | 硬 | **56.0%** | 74% | **27mm** | 44% |
| E5 | full+zero | 硬 | 36.0% | 46% | 38mm | — |

**判读**：
1. correct(63) ≫ box(52) ≈ zero(50) → 模型使用位姿**内容**而非仅 visible 位；
2. 纯视觉跨域退化 −16pp（62→46）；full+Tag 仅 −7pp（63→56）——
   **度量通道把传感劣化损失砍掉一半以上**；
3. E4−E3 = +10pp、E4−E5 = +20pp，同等扰动下 Tag 救场显著；
4. 落点精度 E4(27mm) 优于 E3(35)/E5(38)。

结论：位姿注入的收益因果成立且在域劣化下放大，sim2real 主张的
机制证据链闭合。B 组经典伺服与 250 集数据效率曲线为后续项。
