# SO-101 sim 预训 + 真机微调 路线图（MuJoCo 版）

日期：2026-11-01
目标：MuJoCo 批量合成示教预训 ACT → 真机 70 集微调，补数据饥渴、磨夹爪时机、压抖动。
基线：v2（008000）真机裸配失败（夹爪没夹 + 很抖）；v1（012000）裸配成功率 ~50-65%。
原则：一次只动一个变量；每阶段有验收，不达标不进下一阶段；评估一律裸配第一版（已锁定）。

## 路线选择（先读）

| 路线 | 投入 | 预期 | 适合 |
|---|---|---|---|
| A. sim 预训 + 真机微调（本文） | ~1 周工程 | 数据不再卡脖子，后续任务可复用 | 要长期做操作任务 |
| B. 继续真机示教 + 续训（v3 方向） | ~2h GPU + 人力录 | 直接提升当前任务 | 只把这个抓取磨到高成功率 |

A 的收益主要在"下个任务不用再录 100 集"；当前任务最快解仍是 B。两者可并行：v3 续训挂后台，白天做 A 阶段 0-1。

## 阶段 0 — MuJoCo 数字对齐（0.5-1 天）

sim 和真机必须像，否则预训白做。

1. 场景：`assets/so101_mesh/so101_scene.xml`（真机网格）+ 方块 body（红方块一行加回）+ 浅色地面 + 世界三轴（外观偏好已定）。
2. 舵机模型辨识：
   - 真机发关节阶跃（`scripts/probe_servos.py` 改造，REG_GOAL_POS 突变 300 tick），录 REG_PRESENT_POS 响应曲线；
   - MuJoCo 用 `<position>` actuator 跑同一阶跃，调 `kp / kv / joint damping / frictionloss / armature` 至响应曲线重合（超调、上升时间、稳态误差三项）。
3. 相机对齐：顶/腕相机位姿参数化（`scripts/mirror_cameras.py` 的锁跟随思路），fovy 用棋盘格/已知尺寸方块反推；腕相机允许 ±2° 抖动随机化。
4. 动作链对齐：同一 ticks↔rad 换算（`ticks_to_rad` 全 6 关节统一），slew 限速 80 tick/step（eval 同款）。

验收：同一条关节轨迹在 sim 与真机各录一遍视频并排，关节误差目视 < 5%；相机画面构图一致（方块像素大小差 < 15%）。

## 阶段 1 — 合成示教批量生成（1-2 天）

新脚本 `scripts/gen_sim_demos.py`，产出与 `record_web_so101.py` 同构的 LeRobot v3 数据集。

1. 轨迹脚本化：PRE / GRASP / LIFT / PLACE 四段关节角。逆解沿用 `ros2/moveit/ik_grasp.py` 的 scipy least_squares 思路（尖端 z 朝下约束），直接搬到 MuJoCo 端离线算，最小 jerk 平滑。
2. 参数随机化，目标 N = 200-500 集：
   - 方块位置工作空间内 ±5 cm、yaw ±30°；
   - 初始关节角 ±0.05 rad；
   - 速度缩放 0.8-1.2×（示教时长自然变化）；
   - 夹爪开合时机 ±10 帧。
3. 视觉域随机化（关键，直接对着 reality gap 打）：
   - 地面/方块颜色与纹理池随机、光照方向与强度随机；
   - 相机位姿 ±2°/±5mm；
   - 训练期图像增广：色彩抖动、高斯噪声、运动模糊、随机遮挡。
4. 导出格式：videos/<feature>/chunk-000/file-NNN.mp4（av1）+ data/.../file-NNN.parquet，帧 dict = task + 2 图像 + observation.state + action（rad），fps 25。与真机集 schema 完全一致，后续可直接 concat。

验收：loader 能训；抽 20 帧目视覆盖真机工作空间；夹爪开窗占比 15-20%（与真机 70 集统计一致）。

## 阶段 2 — sim 预训（一夜 GPU）

1. 数据：合成集 200-500 集从零训 ACT（不热启动）。
2. 命令骨架：lerobot-train，batch_size=4，steps 20000-30000（按合成集大小定 epoch ≈ 3），save_freq 2000，output_dir=outputs/act_so101_sim_pretrain。
3. 速度预期：3050 上 ~0.7 s/step，30000 步 ≈ 6h，挂夜。

验收：MuJoCo 闭环 rollout（写 scripts/eval_act_sim.py，同一策略在 sim 里跑）持出方块位置成功率 > 80%。不过关说明合成数据不行，回阶段 1，别急着微调。

## 阶段 3 — 真机微调（2-3h GPU）

1. 热启动从 sim 预训 ckpt（v2 已验证的命令行，`--policy.pretrained_path` 指到 sim ckpt）。
2. 数据配方（按序试，一次只动一个）：
   - 3a. 纯真机 70 集，12000 步（epoch ≈ 3）——归一化统计以真机数据为准；
   - 3b. 若 3a 抖：真机 70 + 合成 100 混合，防灾难遗忘。
3. 输出 outputs/act_so101_sim2real。

验收：真机裸配 3 把，与 v1 基线同场景对比（成功数、抖动、夹爪时机）。

## 阶段 4 — 闭环归因

5 把定成功率。失败模式归因表：

| 失败模式 | 归因 | 回调 |
|---|---|---|
| 夹爪开窗太短/时机错 | 相位没学锐 | 阶段 1 加大夹爪时机随机化 + 检查开窗占比 |
| 抖 | 动作分布漂移 / 欠训 | 微调加步数或混合成数据 |
| 推走方块 | 位置偏 / 接触 gap | 阶段 0 复核相机与轨迹 |

## 风险（诚实版）

1. 视觉 gap 最大：MuJoCo 渲染 ≠ USB 摄像头。腕相机近景缓和；预训后真机若崩，优先查归一化统计与增广强度，再考虑冻结 vision backbone 低层微调。
2. 接触物理 gap：sim 抓不准。但 ACT 学的是位置轨迹不是力，影响可控。
3. 工程量：阶段 0-1 是真花时间的地方（脚本 + 标定 + 渲染一夜）。若只想要当前任务成功率，路线 B 更划算。

## 与现有资产的复用清单

- `scripts/record_web_so101.py`：frame dict / schema / 单位换算 —— 合成导出照抄
- `scripts/eval_act_so101.py`：真机评估标准（裸配锁定）
- `scripts/cam_worker.py`：相机名与分辨率约定（"Web  Camera" 双空格 / "DSJ-2062-309"，640×480）
- `ros2/moveit/ik_grasp.py`：PRE/GRASP/LIFT 离线逆解思路
- `vendor/so101_sim`（tuul-ai）：MuJoCo 端模型与任务类
- `assets/servo_calib.json` / `gripper_calib.json`：零位与夹爪行程
- v2 热启动命令行：微调阶段直接换 pretrained_path
