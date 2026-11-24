# 三仓库调研纪要（2026-10-29）

来源：用户给的三个 GitHub 链接，README 全文在本目录（gh-proxy 下载）。
关联主线：sim2sim（Isaac Lab 训练 → MuJoCo 验证 → 真机 SO-101）+ 求职 VLA 工程师路线（docs/learning-roadmap-vla.md）。

## 1. newton-physics/newton — GPU 物理引擎

- **是什么**：NVIDIA Warp 上的 GPU 加速物理引擎，主后端 = MuJoCo Warp（mujoco_warp）。
  发起方：Disney Research + Google DeepMind + NVIDIA，Linux Foundation 项目，Apache-2.0。
  本质是 warp.sim（已废弃）的继任者，支持可微分、OpenUSD、Windows x86-64。
- **硬件门槛**：Turing+（compute 7.5+），本机 RTX 3050 达标。`pip install "newton[examples]"` 即装。
- **机器人示例**：官方自带 `robot_g1`、`robot_h1`、anymal、ur10、panda、allegro_hand 等。
- **对项目的意义**：
  - MuJoCo Warp = MuJoCo 的 GPU 批量版（同引擎家族），在其上训练再回放原版 MuJoCo，
    物理保真度比 Isaac→MuJoCo 跨引擎更高——是 sim2sim 的"近亲路线"。
  - 与 mjlab（见下）构成免云卡的本地 GPU RL 训练栈。

## 2. NVIDIA/Isaac-GR00T — 开源 VLA 基座模型（N1.7 GA）

- **是什么**：开源视觉-语言-动作（VLA）模型，做人形/操作技能。架构 = VLM 主干
  （Cosmos-Reason2-2B，Qwen3-VL 架构）+ flow-matching DiT 动作头（去噪出连续动作）。
  Apache-2.0，可商用。参数 3B 级（GR00T-N1.7-3B）。
- **N1.7 关键新点**：
  - 相对末端执行器（EEF）动作空间：动作 = 相对当前位姿的 delta，跨本体泛化的核心。
  - 20K 小时 EgoScale 人类视频预训练——人手操作先验直接迁移到机器人。
  - 状态/动作维度 29→132，action horizon 16→40，DiT 32→16 层。
- **硬件门槛（重要）**：推理 16GB+ VRAM；微调推荐 40GB+（H100/L40；A6000 也行但慢）。
  本机 3050 4GB 完全不够——**租卡规格要从 ≥8GB 提到 24GB（推理）/ 40GB+（微调）**。
- **⭐ 与本项目直接命中**：官方自带 **SO100 arm 微调示例**！
  - `demo_data/cube_to_bowl_5`（SO100，5 条演示）+ embodiment tag `NEW_EMBODIMENT`
  - `examples/SO100/README.md` 完整流程；SO-101 与 SO-100 运动学相同（见项目记忆）。
  - 数据格式 = LeRobot v2 + `meta/modality.json`（状态/动作/视频字段映射）。
- **G1 路线**：`UNITREE_G1_SONIC` embodiment + GEAR-SONIC 全身控制器（NVlabs/GR00T-WholeBodyControl），
  VLA 出隐动作 token，全身控制器解码成全身关节指令（含腿/臂/手）。
- **工作流**：准备数据（LeRobot 格式）→ 零样本推理 → 微调（launch_finetune.py）→ 开环/仿真评估
  → 部署（Gr00tPolicy + TensorRT/ONNX）。运行频率：RTX PRO 6000 约 40Hz、Jetson Thor 28Hz。
- **坑**：VLM 主干是 HF gated 模型，要先在 HF 页面申请 + login；torchcodec 只支持 FFmpeg 4-7。

## 3. KingKongRobotics/jumper — 22-DoF 螃蟹机器人 + AI 创作工具箱

- **是什么**：22 自由度螃蟹机器人 Jumper 的 AI 工具箱：提示词生成外观（.skin）、
  训练动作（.app）、造场景（.map）。训练栈 = **mjlab + rsl_rl + MuJoCo + MuJoCo Warp**。
- **玩法**：在 AI 编码助手里打开仓库，一句话设计外观/训练步态/建场景。支持 Colab GPU 训练、
  ONNX 导出、MP4 回放。Apache-2.0（维护者自有部分）。
- **彩蛋**："Get a free Jumper" 螃蟹机器人挑战赛 2026（beunlimited.me/zh/events/crab-robot-challenge-2026），
  可能白嫖硬件。
- **对项目的意义**：
  - **mjlab**（mujocolab/mjlab）= MuJoCo Warp 上的 RL 训练实验室，用的也是 rsl_rl
    ——和 Isaac Lab 同一套 PPO 代码，学习一次两处用。
  - 整仓就是"提示词 → RL 训练 → 导出部署"的端到端样板，和 VLA 求职作品集气质吻合。

## 综合判断（路线拼图）

| 层 | 现有 | 三仓库补充 |
|---|---|---|
| 物理/训练 | Isaac Lab（云卡，行业关键词） | Newton/mjlab/MuJoCo Warp（本地 3050 可跑小任务，免云卡快迭代） |
| sim2sim 验证 | MuJoCo 本地 | 不变；Newton 训练出的策略回放 MuJoCo 保真度更高（同引擎） |
| VLA 模型 | （空缺） | GR00T N1.7 = 拼图的最后一块：SO100 官方示例直接可跑微调 |
| 真机 | SO-101（COM4） | SO100/SO101 同运动学，GR00T 演示数据可参考 |

**建议顺序**：主线不改（Isaac Lab reach → sim2sim），把 GR00T SO100 微调列为 VLA 终章；
云卡规格按 GR00T 提档（推理 ≥24GB / 微调 ≥40GB）；mjlab/Newton 作本地快迭代备选；
jumper 挑战赛看兴趣。

## 概念速查（详见 docs/study.html 后续课程）

- **VLA**：视觉-语言-动作模型，输入图像+语言指令，输出机器人动作。
- **flow-matching DiT**：扩散 Transformer 动作头，用流匹配（比 DDPM 更快的去噪训练）生成连续动作序列。
- **相对 EEF 动作空间**：动作表达为相对当前末端位姿的增量，跨机器人/人手数据可共享。
- **Embodiment tag**：GR00T 里标记"这是哪种机器人"的数据标签，决定 modality.json 怎么解读。
