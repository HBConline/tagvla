# AprilTag Pose → SmolVLA 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 MuJoCo 里闭环验证「AprilTag 精确位置作为额外观测能提高 SmolVLA 抓取成功率」——合并场景、采脚本示范、打 pose 补丁、双策略训练、50×2 对比评测。

**Architecture:** 场景合并（SO-101 + 小号十二面体 + 四角 Tag）→ 侧路高分辨渲染检测（同相机位姿）→ lerobot SmolVLA 加 pose token（`pose_proj` 线性层，序列里 state 后追加，`att_masks=1`，Transformer 零改动）→ 脚本示范 LeRobot 数据集带 `observation.pose` → 两份 yaml 训练 → 闭环评测比成功率。

**Tech Stack:** lerobot 0.6.1（`D:\sim2sim-soarm101\.venv`）、MuJoCo、pupil-apriltags、PyTorch、RTX 3050、`lerobot-train`

**Spec:** `D:\sim2sim-soarm101\docs\superpowers\specs\2026-11-24-apriltag-pose-smolvla-design.md`（本计划从 spec 推出，执行者两份都要读）

## Global Constraints

- lerobot **0.6.1**，一切运行用 `D:\sim2sim-soarm101\.venv\Scripts\python.exe`
- `freeze_vision_encoder=true`、`train_expert_only=true`、`train_state_proj=true` 不得改
- `pose_dim=4`（`[x,y,z,visible]`）、`max_pose_dim=8`、`n_pose_tokens=1`、`train_pose_proj=true`
- 场景：十二面体边长 **0.022 m**（mesh scale **0.00055**）、相机 z **0.45 m**、四角 Tag **±0.25 m / 边长0.06 m / id 20–23**
- 侧路检测渲染 **1600×1200**，与政策 overhead **同一 camera 位姿**（非同一批政策像素）
- 精度门：≥100 帧、**P95 ≤25 mm**、**命中率 ≥90%**，不过不许开训
- 训练增广：xyz σ=**5 mm**、丢弃 p=**0.25**；写数据不加噪
- 评测：**50 次/策略**、同种子配对、成功=抬起 **≥5 cm 保持2 s**、十二面体初始 **±5 cm + yaw 随机**
- episode **300**、steps **15000**、任务文本 `"pick up the dodecahedron"`
- **不改** Transformer 结构/注意力/视觉编码器；**评测禁用真值**；项目**无 git**（不设 commit 步骤，任务完成 = 测试通过 + 产物落盘）

## Review Focus

以下失败模式无任务天然覆盖，各挂到拥有它的任务上：

1. **基线与 pose 配置漂移**（超参不一致 → 对比无效）→ Task 5 测试：两份 yaml 除 pose 相关字段外逐项相等
2. **推理期 pose 缺失**（检测掉线 → 崩溃或脏值）→ Task 3 测试：`prepare_pose` 对缺失 key 返回 `pose_dim` 维零向量（visible=0）；Task 6 测试：评测器强制丢帧一次不崩且 visible=0 进入 batch
3. **精度门被绕过**（带病开训烧 GPU）→ Task 6 测试：runner 在 gate 产物缺失或 fail 时拒绝启动训练前评测；gate 本身是 Task 2 的验证步骤
4. **场景缩放错误**（夹爪夹不住 / Tag 出视野）→ Task 1 测试：mesh bbox 与 `2.227×0.022 < 0.055` 夹爪约束、相机 z、四角位置断言
5. **政策帧与检测帧混淆**（拿640×480 去检测 → 精度崩）→ Task 2 测试：侧路渲染 shape=(1200,1600) 且 K 的 fx 由该分辨率+同 fovy 推出；Task 6 断言检测输入来自侧路渲染

---

### Task 1: 合并场景 + 物理可行性

**Files:**
- Create: `scripts/merge_dodeca_scene.py`
- Create: `assets/so101_mesh/dodeca_scene.xml`（以 `so101_scene.xml` 为底）
- Create: `assets/so101_mesh/dodeca_white.stl`、`dodeca_black.stl`（拷贝自 `D:\dodeca-apriltag\mujoco_scene\assets\`）
- Create: `assets/textures/corner_0.png`…`corner_3.png`（同源拷贝）
- Create: `assets/so101_mesh/dodeca_scene_faces.npz`（12 面 centre/normal/u，单位 m，body 系）
- Test: `tests/test_scene_merge.py`
- Setup: `uv pip install --python .venv/Scripts/python.exe pytest`（并入本任务）

**Interfaces:**
- Produces: `dodeca_scene.xml`（相机名沿用 `overhead_cam`/`wrist_cam`，四角 geom material corner0–3，dodeca body 名 `dodeca`）；`dodeca_scene_faces.npz` 含 `centres(12,3) normals(12,3) us(12,3)`——Task 2 消费

- [ ] **Step 1: 写失败测试** `tests/test_scene_merge.py`
  - `test_scene_exists_and_loads`: `MjModel.from_xml_path("assets/so101_mesh/dodeca_scene.xml")` 不抛错，且存在 body `dodeca`、camera `overhead_cam`
  - `test_graspable`: `2.227 * 0.022 < 0.055`（对面宽 < 夹爪开口，spec Q1 常数）
  - `test_mesh_scale`: white mesh geom 的 `mesh_scale` ≈ `0.00055`，由 geom 包围盒推得 vertex-span ∈ `[0.060, 0.063]` m（`2×1.401×0.022`）
  - `test_camera_and_corners`: `cam_pos[overhead_cam].z == 0.45`；四个 corner geom 的 xy ∈ `{(±0.25,±0.25)}`
  - `test_faces_npz`: npz 三数组 shape=(12,3)，`|normals|≈1`，`|centres|≈0.0246`（inradius of edge0.022）
- [ ] **Step 2: 跑测确认失败** `D:/sim2sim-soarm101/.venv/Scripts/python.exe -m pytest tests/test_scene_merge.py -v` → FAIL（文件不存在）
- [ ] **Step 3: 实现 `scripts/merge_dodeca_scene.py`**：读 `so101_scene.xml` 文本注入 dodeca body（两个 mesh geom + freejoint，pos 桌面可抓高度）、四角 plane+texture、相机 z 改0.45；拷贝资产；用 `dodeca_apriltag_model.face_frames(40)` × `0.00055` 写 npz（`sys.path` 加 `D:\dodeca-apriltag`，docstring 注明外部依赖）
- [ ] **Step 4: 跑测通过** 同上命令 → PASS
- [ ] **Step 5: 产物落盘** 脚本重跑一遍确认幂等，输出清单贴进任务记录

---

### Task 2: 侧路检测模块 + 精度门

**Files:**
- Create: `scripts/apriltag_pose.py`
- Create: `scripts/pose_gate.py`
- Test: `tests/test_apriltag_pose.py`、`tests/test_pose_gate.py`

**Interfaces:**
- Consumes: Task 1 的 `dodeca_scene.xml`、`dodeca_scene_faces.npz`
- Produces:
  - `render_side(model, data, cam_name, width=1600, height=1200) -> np.ndarray`（RGB uint8）
  - `camera_K(model, cam_name, width, height) -> np.ndarray (3,3)`
  - `pose_from_rgb(rgb, K, faces_npz, tag_s_m: float) -> np.ndarray(4,)`（`[x,y,z,visible]`，世界系 m；无检出 → visible=0）
  - gate 产物 `outputs/pose_gate.json`：`{"p95_mm": float, "hit_rate": float, "n": int, "pass": bool}`

- [ ] **Step 1: 写失败测试** `tests/test_apriltag_pose.py`
  - 单帧已知位姿：加载合并场景，dodeca 置 `(0.03,-0.02,0.02)`，`pose_from_rgb` 返回 xyz 与 GT 距离 **<10 mm**、`visible==1`
  - `test_render_shape_and_K`: `render_side` 输出 `(1200,1600,3)`；`camera_K` 的 `fx ==0.5*1200/tan(fovy/2)`（fovy 读自 model）
  - `test_missing_tag_visible_zero`: 场景移走 dodeca → 返回 `visible==0`
- [ ] **Step 2: 跑测确认失败** → FAIL（模块不存在）
- [ ] **Step 3: 实现 `scripts/apriltag_pose.py`**：`detect_faces`/`solve_tag_pose`/`estimate` 逻辑**内联拷贝**自 `D:\dodeca-apriltag\mujoco_scene\vision_live.py`（含多阈值+OTSU+四向翻转）；**聚合用 median 替代 mean**（spec §4.5a 裁决：grazing-angle 离群点抗性）；**门限条件=机械臂停在 overhead FOV 外**（spec §4.5a 裁决），PnP 用黑框边长 `0.8 × TAG_S_M`，其中模块常量 `TAG_S_M = 39.4 * 0.00055`（与 spec §4.6 同源，写死在 `apriltag_pose.py` 顶部）；四元数不输出
- [ ] **Step 4: 跑测通过** → PASS
- [ ] **Step 5: 写失败测试** `tests/test_pose_gate.py::test_gate_100_frames`：随机采样100 个桌面位姿（±5 cm、yaw 随机），逐帧检测，断言 `P95≤25 && hit≥0.90`（测试体即门）
- [ ] **Step 6: 跑测** → 若 FAIL：按 spec §4.5a 修场景（相机/Tag 尺寸）后重跑，**禁止改门限**；PASS 后运行 `scripts/pose_gate.py` 落 `outputs/pose_gate.json`
- [ ] **Step 7: 落盘** gate json + pytest 输出存任务记录

---

### Task 3: SmolVLA pose 补丁（6 处）

**Files:**
- Modify: `.venv/Lib/site-packages/lerobot/policies/smolvla/configuration_smolvla.py`
- Modify: `.venv/Lib/site-packages/lerobot/policies/smolvla/modeling_smolvla.py`（`:508` 附近、`set_requires_grad:542`、PEFT `:420-423`、`prepare_state:409` 后、`forward` 调用链、`_get_action_chunk` 调用链、`embed_prefix:552`）
- Test: `tests/test_pose_patch.py`、`tests/test_pose_forward_smoke.py`

**Interfaces:**
- Produces: `SmolVLAConfig.pose_dim/max_pose_dim/train_pose_proj`；`SmolVLAPolicy.prepare_pose(batch) -> Tensor | None`；`VLAFlowMatching.pose_proj: nn.Linear(max_pose_dim, hidden)`；`embed_prefix(..., state=None, pose=None)`；`VLAFlowMatching.forward(..., pose=None)`、`sample_actions(..., pose=None)`（pose 全部**关键字参数**，保持旧位置参数兼容）
- Consumes: batch key `"observation.pose"` shape `(B,4)`；缺 key 或 config 未声明 → `prepare_pose` 返回 `None` → `embed_prefix` 跳过

- [ ] **Step 1: 写失败测试** `tests/test_pose_patch.py`
  - `test_config_fields`: `SmolVLAConfig()` 默认 `pose_dim==4, max_pose_dim==8, train_pose_proj==True`
  - `test_prepare_pose_pads`: 构造仅含 `observation.state` 的假 batch + config 声明 pose feature → `prepare_pose` 输出 shape `(B,8)`，前4维透传、后4维0
  - `test_prepare_pose_missing_key_zeros`: config 声明 pose 但 batch 无 key → 前4为0（**visible=0**），shape `(B,8)`
  - `test_prepare_pose_undeclared_none`: config `input_features` 无 pose → 返回 `None`
  - `test_peft_regex_covers_pose`: `_get_default_peft_targets()["target_modules"]` 正则 `re.search` 能匹配字符串 `"model.pose_proj.weight"`
  - 注：`prepare_pose` 测试不加载 VLM——用 `SmolVLAPolicy.__new__(SmolVLAPolicy)` 绕过 `__init__`，只挂 `config`
- [ ] **Step 2: 跑测确认失败** → FAIL（字段/方法不存在）
- [ ] **Step 3: 实现 config + `prepare_pose` + PEFT regex + `set_requires_grad`**（前4项，签名见 Interfaces）
- [ ] **Step 4: 跑测通过** `pytest tests/test_pose_patch.py -v` → PASS
- [ ] **Step 5: 写失败集成测试** `tests/test_pose_forward_smoke.py::test_forward_with_and_without_pose`：加载 `checkpoints/smolvla_base`（本地，`HF_HUB_OFFLINE=1`），随机 batch（1×480×640 图、state(1,6)、pose(1,4) 可选），CPU 或 cuda 各跑一次 `policy.forward` → loss 为有限标量；`pose=None` 路径同样通过（证明基线兼容）
- [ ] **Step 6: 跑集成测试** → 首次 FAIL（`embed_prefix` 未知 kwarg / 字段缺失），补 `embed_prefix` 追加 pose token 段 + `forward`/`sample_actions`/`_get_action_chunk`/`policy.forward` 透传 → PASS
  - pose token 段规格：`pose_emb = self.pose_proj(pose)`，2D→`[:,None,:]`，append `embs`/`pad_masks`（全1）、`att_masks += [1]*pose_len`，紧随 state 块
- [ ] **Step 7: 落盘** 测试输出 + 改动 diff 摘要（无 git，用 `fc`/文件哈希记录被改两文件）

---

### Task 4: 脚本化示范 → LeRobot 数据集（带 pose）

**Files:**
- Create: `scripts/collect_dodeca_demos.py`
- Test: `tests/test_collect_demos.py`

**Interfaces:**
- Consumes: Task 1 `dodeca_scene.xml`
- Produces: `data/dodeca_pick_sim_<YYYYMMDD_HHMMSS>/`（LeRobot 格式）；每帧含 `observation.state(6)`、`action(6)`、`observation.images.top/wrist`、**`observation.pose(4)` 干净真值**；episode 数可配 `--episodes`（默认300，smoke 用2）

- [ ] **Step 1: 写失败测试** `tests/test_collect_demos.py::test_smoke_dataset`：跑 `collect_dodeca_demos.py --episodes 2 --out data/_pose_test`（子进程或函数调用），然后 `LeRobotDataset` 加载 → `len>=2`；取一帧断言 `observation.pose.shape==(4,)`、`visible==1`、xyz 与该帧 MuJoCo GT 距离 `<1e-6`（真值、未加噪）
- [ ] **Step 2: 跑测确认失败** → FAIL（脚本不存在）
- [ ] **Step 3: 实现 `scripts/collect_dodeca_demos.py`**：
  - 脚本控制器：关节空间插值 家位 → 十二面体上方 → 下降 → 闭合夹爪 → 抬起 ≥5 cm（开环，参照 spec §4.3；碰撞用 MuJoCo 实际状态判定，卡死则 abort 该 episode 重采）
  - 每帧 `dataset.add_frame({...})`，pose 来自 `data.xpos[dodeca]` + 四元数→**只取 xyz + visible=1**（写干净真值，spec §5⚙）
  - 声明 `observation.pose` 特征：`{"dtype": "float32", "shape": (4,), "names": ["x","y","z","visible"]}`，写法照抄 `record_web_so101.py` 里 state 的声明处
  - 桌面位姿随机：xy ±5 cm、yaw 随机（spec §4.5⚙）
- [ ] **Step 4: 跑测通过** → PASS；删掉 `data/_pose_test`
- [ ] **Step 5: 采满300条** `--episodes 300`，记录耗时与 abort 率贴任务记录

---

### Task 5: 双训练配置 + smoke

**Files:**
- Create: `dodeca_sim_baseline.yaml`、`dodeca_sim_pose.yaml`（仓库根，对齐 `smolvla_smoke.yaml` 格式）
- Create: `scripts/pose_augment.py`
- Test: `tests/test_train_configs.py`、`tests/test_pose_augment.py`

**Interfaces:**
- Consumes: Task 3 的 config 字段、Task 4 的数据集
- Produces: 两份 yaml；smoke checkpoint `outputs/train/dodeca_sim_smoke{,_pose}/`

- [ ] **Step 1: 写失败测试** `tests/test_train_configs.py`
  - `test_differs_only_by_pose`: 加载两 yaml（yaml.safe_load），断言除 `dataset.repo_id`/`output_dir` 及 pose 开关外**逐键相等**（batch_size、steps、lr、policy.path…）
  - `test_pose_yaml_declares_feature`: pose yaml 的 policy 配置路径解析后 `input_features` 含 `observation.pose` shape `[4]`（实现方式：若 yaml 无法直接表达，改断言「冒烟训练产物 config.json 含该键」——以实际 lerobot-train 注入路径为准，先查 `lerobot/scripts/lerobot_train.py` 再定断言落点，**这一步允许 builder 选注入点，但断言必须存在**）
  - `test_smoke_checkpoint_has_pose_norm`: pose smoke 跑完后 `policy_preprocessor.json` 含 `observation.pose` 的 normalizer 条目
  - `test_pose_augmentation`: 对同一干净 pose 向量批（如4096×4）跑增广函数10 次 → 统计：xyz 抖动样本的位移均值 ∈ `[3,7]` mm（目标 σ=5）、`visible==0` 比例 ∈ `[0.15,0.35]`（目标 p=0.25）；baseline 配置不挂此增广（断言其 yaml/processor 无该步）
- [ ] **Step 2: 跑测确认失败** → FAIL（yaml/增广不存在）
- [ ] **Step 3: 实现两份 yaml + pose 增广**：基于 `smolvla_smoke.yaml` 扩展——`steps:15000`（smoke 覆盖为20）、`dataset.repo_id: local/dodeca_pick_sim_*`、`output_dir: outputs/train/dodeca_sim_{baseline,pose}`；pose 版确保 pose feature 进 config（查 `lerobot_train.py` 后选：yaml 覆写 / config kwargs / 数据集 meta 驱动）
  - **增广实现**（spec §5⚙，只挂 pose 版）：独立模块 `scripts/pose_augment.py` 提供 `augment_pose(pose: Tensor, sigma_m=0.005, drop_p=0.25, gen=None) -> Tensor`——xyz 加 σ=5 mm 高斯、以 p=0.25 整条置零（含 visible=0）；由 preprocessor 步或 dataloader 包装调用，写数据侧不动（spec §5⚙）
- [ ] **Step 4: 配置测试 PASS**（前两条 + `test_pose_augmentation` 对 `scripts/pose_augment.py`）；跑 smoke：`lerobot-train dodeca_sim_pose.yaml` steps20 → 第三条断言 PASS；baseline smoke 同样 steps20 loss 有限
- [ ] **Step 5: 正式训练（长任务，非测试）** 两份 yaml steps15000 各跑一次，记录 GPU 时长；中断可续（lerobot 续训按其原生行为）
- [ ] **Step 6: 落盘** 两个 checkpoint 路径 + loss 曲线截图/日志

---

### Task 6: 闭环评测 + 实验报告

**Files:**
- Create: `scripts/eval_dodeca_sim.py`
- Test: `tests/test_eval_chain.py`

**Interfaces:**
- Consumes: Task 2 `render_side`/`pose_from_rgb`/gate json、Task 3 policy、Task 5 checkpoints、Task 1 scene
- Produces: `outputs/eval_dodeca/{baseline,pose}/results.json`（每次 trial：success、阶段、检测命中、位姿误差）；`outputs/eval_dodeca/report.md`（成功率对比表）

- [ ] **Step 1: 写失败测试** `tests/test_eval_chain.py`
  - `test_gate_blocks_eval`: 删除/篡改 `outputs/pose_gate.json` 为 `pass:false` → `eval_dodeca_sim.py` 启动即退出非零（spec 反目标3 + Review Focus3）
  - `test_single_step_chain_stub`: stub policy（返回零动作）跑1 trial → 产出 `results.json`，含 `success: bool`、`pose_hit: bool`、`pose_err_mm: float|null`；**断言 pose 来自 `pose_from_rgb`（侧路1600×1200），不是政策帧**（mock 计数 `render_side` 调用≥1、政策帧 shape 不传入检测）
  - `test_forced_drop_visible_zero`: mock `pose_from_rgb` 返回 visible=0 → 链路不崩，trial 记录 `pose_hit:false`
- [ ] **Step 2: 跑测确认失败** → FAIL
- [ ] **Step 3: 实现 `scripts/eval_dodeca_sim.py`**
  - 复用 `sim_smolvla_so101.py` 的 render/state/actuation 骨架（import 或抄写，dodeca 替换 red_cube）
  - 每步：侧路 `render_side` → `pose_from_rgb` → `build_batch` 附加 `observation.pose`（baseline 不附）→ policy 出动作
  - 成功判定：夹住→抬 ≥5 cm→保持2 s（spec §4.5⚙）；每策略50 trial、同种子列表配对；初始位姿 ±5 cm+yaw 随机
  - `--trials N --ckpt PATH --pose/--no-pose` 参数化
- [ ] **Step 4: 跑测通过** → PASS（stub）
- [ ] **Step 5: 正式评测** `--trials 50` ×2 策略（长任务）
- [ ] **Step 6: 报告** `report.md`：成功率对比、检测命中率、位姿 P50/P95、分段成功率；贴出与 spec §7 验收逐条核对

---

## 执行顺序与依赖

```
Task1 场景 ──┬─→ Task2 检测+门 ──┐
             ├─→ Task4 数据 ──────┼─→ Task5 训练 ─→ Task6 评测
             └─→ Task3 补丁 ──────┘
```
Task 2/3/4 可在 Task 1 后并行；Task 5 依赖 3+4；Task 6 依赖 2+5。
