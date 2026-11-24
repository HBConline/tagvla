# supermimic_vibed 调研纪要（2026-10-31）

来源：https://github.com/zita-ch/supermimic_vibed（gh-proxy clone，本地副本 `D:\sim2sim-soarm101\vendor\supermimic_vibed`，12 MB）。
WebSearch 暂搜不到论文（太新），以下信息以 repo README / MILESTONES 为准。

## 一句话

CoRL 2026 论文 *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World
Model*（arXiv 2610.28480，Q. Liao / Y. Shao / J. Long / K. Zakka / R. Horowitz / P. Abbeel /
K. Sreenath）的**非官方复现**。官方代码未放出，作者 Chong Zhang（ETH Zurich）照论文从零实现，
MIT 协议。自称 1 小时 AI 速写、未经审查（"slop"），但复现结果与论文对齐。

## 名字先澄清——mimic 不是示教模仿

"mimic" = **跟踪动捕参考动作**（motion tracking RL）：G1 人形 29-DoF 跟踪 40 段 LAFAN1 动捕
重定向片段（跳舞/跳跃/摔倒起身/冲刺，共 2.45 h）。**不是**遥操作示教模仿（ACT / GR00T 那类
imitation from demos）。与我们正在采的 SO-101 示教数据是两个物种，别混。

## 核心思想：策略在"想象"里训练

- 传统 PPO：仿真采样 + 更新，仿真贵，样本效率低。论文 PPO baseline 18 h × 8 GPU 达不到 0.82。
- SuperMimic：训一个**可微世界模型** f_ω（MLP 2048×3，预测帧局部状态增量 + 解析 reward /
  observation / termination 头），策略优化全在世界模型里滚（BPTT 梯度穿过模型回传），
  仿真只负责往 replay buffer 采数据。
- 结果：单卡 RTX PRO 6000 **1.47 h** 达 eval return **0.829**、**40/40 全部片段无失败**
  （论文：H100 1.2 h 达 0.82）。约 10 倍以上省卡时。

## 训练循环（supermimic/train.py，352 行可通读）

1. **collect**：4096 并行 env 在 Newton / MuJoCo-Warp 上跟踪参考动作采样，入 replay buffer
   （1000 步/env）。
2. **wm_update**：取 k=8 步自回归窗口拟合世界模型，loss = 归一化平方误差（每分量带误差地板
   ERR_FLOOR 防除小数）。
3. **policy_update**：4096 条想象 rollout × H=32 步；J = Σ γᵗ·c_t·r_t + γ^H·c·critic bootstrap
   （c = 软生存权重），loss = −J.mean()，BPTT 更新策略；critic 用 GAE(λ=0.95) 目标
   5 epoch × 4 minibatch。
4. 节奏：UTD 0.4（每次迭代 2.5 个仿真步）、500 迭代纯世界模型 warmup、torch.compile +
   bf16 MLP matmul（状态积分/FK/reward 保持 fp32）。

策略结构：motion encoder MLP(2048,1024,512,256)→z∈R³² + 共享 decoder；观测 = (q−q₀, q̇,
IMU ω, 投影重力, a_{t−1}) 10 帧历史 + K=10 帧未来参考作目标。

## 复现要点 / 坑（MILESTONES.md 是模范日志：21 步全带时间戳）

- **资产转换链**：URDF→MJCF（urdf_to_mjcf.py）→USD（mjcf_to_usd.py）。kit-less importer 在
  Isaac Lab 进程内会炸（PhysxJointAPI schema 未注册），必须**离线**转好 USD 再 spawn
  （`UsdFileCfg(variants={"Physics": "mujoco"})`）。与我们 sim2sim 资产对齐同族经验。
- **FK 对账**：torch FK 与仿真 link pose/速度对齐到 1e-6（tools/test_env.py 验证）——"仿真与
  数学模型一致"是测量出来的，不是假设。
- **虚拟内存 ulimit -v 会炸**：Isaac Lab + Warp 预留 ~430 GB *虚拟*地址空间（RSS 才 3 GB），
  限内存用容器 cgroup `--memory`，别用 ulimit。
- MJWarp 摔倒时罕见约束溢出 → njmax=500 / nconmax=128。
- rootless docker 忽略 `--cpuset-cpus`，钉核用 taskset。
- Ground plane 的 OmniClient S3 下载被墙/stall → 预缓存 data/ground（download_ground.sh），
  与我们 GroundPlaneCfg 遇到的同一堵墙。

## 技术栈与我们的撞车点

| 项 | supermimic_vibed | 我们 |
|---|---|---|
| 物理 | Newton + MuJoCo-Warp（kit-less，无 Kit/PhysX） | jumper = MuJoCo Warp；本地 Isaac Lab 3.0 + Newton Featherstone 已装 |
| Isaac Lab | 3.0.0 @ 46d6cc3，Docker Linux | 本地 Windows 3.0（跑冒烟绿） |
| 控制频率 | 50 Hz | SO-101 50 Hz / jumper 50 Hz |
| GPU | RTX PRO 6000（论文 H100） | 本地 3050 4GB 跑不动（4096 env G1）；云 4090 24GB 缩 env 未验证 |

跑法（等云卡）：tools/setup.sh（拉 IsaacLab 46d6cc3 + kitless 镜像）→ tools/download_data.sh
（HF `lvhaidong/LAFAN1_Retargeting_Dataset` 的 g1/ 40 个 CSV + G1 URDF）→ ./run_train.sh。
数据许可：LAFAN1 CC BY-NC-ND（Ubisoft La Forge）、G1 描述 BSD-3（Unitree）、代码 MIT。

## 与我们路线的关系（结论）

1. **SO-101 ACT（明天）**：无关。ACT = 行为克隆示教；SuperMimic = RL + 世界模型。别混线。
2. **jumper**：同为 MuJoCo-Warp 生态。SuperMimic 演示 model-based BPTT 对 PPO 的样本效率碾压
   （1.5 GPU·h vs 18 GPU·h×8 卡）。jumper 将来做动作跟踪/模仿类任务时是方向标。
3. **sim2sim 主线**：URDF→MJCF→USD 转换、kit-less 跑法、Newton 配置、FK 对账方法都可抄。
4. **学习价值**（RL 新手向，详见 docs/study.html 调研课 L2）：世界模型、想象训练（Dreamer 系）、
   BPTT、UTD、replay buffer、return-based reset 课程（50% 均匀 / 40% softmax(−25G/Gmax) /
   10% past-softmax）——一个 2300 行 repo 全齐，可通读。

## 行动方案：G1 动捕模仿秀（2026-11-01 立）

目标：云训 SuperMimic tracker，策略搬回本地 MuJoCo 3.17，menagerie G1 跟着 LAFAN1 动捕
跳舞/跳跃/摔倒起身/冲刺。顺序刻意：先本地零训练热身把资产坑踩完，再花钱租卡。

### 阶段 0 · 本地热身（不租卡，先做，约半天~1 天）

1. **LAFAN1 运动学回放**：CSV（root pos + root quat xyzw + 29 关节角，30fps）逐帧写 qpos 到
   menagerie G1 `scene.xml`（30 joints/29 actuators，正好 29-DoF）。踩掉三个坑：
   关节映射**按名字**（CSV 无表头就按 URDF 文档顺序）；quaternion **xyzw→wxyz**（MuJoCo 用
   wxyz）；free joint 索引按名字查（镜像脚本老铁律）。
2. **actuator 对齐**：训练用 BeyondMimic 执行器（ωn 10Hz、ζ=2、motor armature、
   action scale 0.25·τmax/Kp 位置目标）。menagerie 默认增益不同——不改的话策略上线**静默漂**、
   不报错。把 robot.py 里的增益写进 MJCF，或统一 ctrl 语义后再比。

### 阶段 1 · 云训练（Linux + Docker，租 4090 24GB 试水）

3. 一次性密码进连接串，装完立刻换 key（安全铁律）。`tools/setup.sh` 拉 IsaacLab 46d6cc3 +
   建 kitless 镜像；`tools/download_data.sh` 拉 HF LAFAN1 g1/ 40 CSV + G1 URDF。
4. `./run_train.sh lafan1_main`，tmux 看进度。OOM 就减 `--num_envs`（2048/1024，回报可能降）。
   ckpt 每 2000 it，跑到 it 14000（PRO 6000 1.5h 实测；4090 估 3-6h）。

### 阶段 2 · 策略回本地（约半天）

5. `ckpt_014000.pt` + `data/lafan1_g1` + G1 URDF 拷回 D 盘。写 replay 脚本：torch 加载 policy，
   搬 `motion.py`/`kinematics.py`（纯 torch，Windows 可跑），50Hz 循环 obs→policy→ctrl。
   obs 构造照 train.py：(q−q0, q̇, IMU ω, 投影重力, a_{t−1}) 10 帧历史 + K=10 未来参考帧
   + motion_anchor_ori_b（参考 root 相对朝向 6D）。eval 条件：friction 1.0、无噪声、确定性策略。
6. **验收**：dance / jumps / fallAndGetUp / sprint 各跑一段不摔；画面浅色地面 + 世界坐标三轴
   （观感偏好）。先过 FK 对账（torch FK vs MuJoCo link pose ≈1e-6）再看跟踪。

许可提醒：LAFAN1 是 CC BY-NC-ND（非商业）。学习/演示 OK；求职作品集视频标注来源，别挂商业名头。
