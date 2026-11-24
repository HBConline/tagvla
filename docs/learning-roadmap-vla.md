# VLA 求职学习路线（按手头设备定制）

> 生成于 2026-10-28。目标岗位：纬致芯创 VLA 算法工程师 / 莫刻具身智能实习生。
> 原则：每个阶段标注跑在哪台设备上；学习与结果同权重。

## 设备盘点

| 设备 | 角色 |
|---|---|
| 本地 RTX 3050 4GB + Win11 | 小模型训练、推理、MuJoCo、标定、数据采集 |
| 租云 GPU（24GB 级，按需开，2 个窗口） | Isaac Lab 训练、SmolVLA 微调 |
| 真机 SO-ARM101 从臂 + 腕/俯双相机 | 数据闭环主战场、评测部署 |
| MuJoCo 数字孪生（已有） | 仿真演示数据、Sim2Sim 验证 |
| 橙派（无 GPU） | 不算力；可选端侧故事延伸 |

总时长：兼职每周 20-25h 约 **20 周**；全职可压到 **10-12 周**。
3050 红线：不训 VLM/VLA 全参、不碰 7B+、Isaac Lab 不上本地。

---

## P0 基础补课（3 周）[本地 3050]

1. PyTorch：张量/autograd/训练循环/DataLoader。资源：《动手学深度学习》前 5 章 + pytorch.org 教程。**2 周**
2. miniGPT：照 nanoGPT 手写一遍 Transformer 训练循环。**产出：可跑的 miniGPT repo。**
3. 数学速补（每周 3-5h 并行）：线代求导/特征值、概率期望贝叶斯、SGD/Adam。3Blue1Brown + 花书对应章。
4. 工程习惯：git flow、pytest、ruff、项目结构。**并行**

注意：Python 3.14 可能踩 torch 兼容坑，先建 `python=3.12` 的 conda env（vla）再装。

## P1 机器人基础 + 标定（2 周）[真机 + 本地]

1. 运动学：DH/正逆解/雅可比。《机器人学导论》Craig 前 4 章；对 SO-101 URDF 手推正解，写 `so101_fk.py` 用 `mj_forward` 验证。**1 周**
2. 相机内外参 + 手眼标定：棋盘格标定双相机内参（OpenCV），腕部相机做 eye-in-hand 外参。**产出：两份标定 yaml。** 3-4 天
3. LeRobot 官方舵机精确校准，替换 2048 瞎猜（标定教训已踩过）。**1 天**
4. ROS2 入门：WSL2 + Ubuntu + ROS2 Humble，node/topic/service/tf2 跑通，MoveIt 只看概念。4-5 天

## P2 模仿学习 + 真机数据闭环（3-4 周）[真机 + MuJoCo + 本地/云]

1. 理论精读：BC、DAgger、ACT、Diffusion Policy。3 天
2. **LeRobot 全流程（岗 1 硬需求原文）**：真机遥操作采 50-100 条抓放演示，数据规范/清洗/版本管理。**1 周**
3. 训 ACT（Diffusion Policy 可选）：LeRobot 自带训练脚本，小配置本地 3050，OOM 就开云窗口。**产出：真机小评测成功率。** 1-1.5 周
4. 仿真演示数据混入：数字孪生采 sim 演示与真机数据混合增强。3 天

## P3 强化学习 + Isaac Lab（3 周）[云 GPU 窗口 1]

1. RL 基础：Spinning Up 精读 PPO/SAC，Sutton&Barto 13/17 章。4 天
2. Isaac Lab（云 Ubuntu）：KyleM73/so101_isaac reach 任务跑通 PPO。**1 周**
3. 课程学习 + 域随机化调 grasp 任务。4 天
4. **Sim2Sim**：策略导出回本地 MuJoCo 验证——本项目终点线。3 天

## P4 VLA 核心（5 周）[云 GPU 窗口 2 + 本地推理]

1. VLM 基础：CLIP/BLIP/LLaVA、ViT、decoder-only LLM 结构。4 天
2. 论文串烧 + 对比笔记：RT-1 → RT-2 → OpenVLA → π0/π0.5 → SmolVLA。4 天
3. **SmolVLA 微调（核心弹药）**：用 P2 自采 SO-101 数据集 fine-tune SmolVLA（LeRobot 官方集成）。**产出：真机 VLA 抓取 demo 视频。** 2 周
4. π0 推理：OpenPI 只跑 inference demo（训练要多卡 A100，不碰）。3 天
5. 后训练（岗 1 原文）：SFT/LoRA/PEFT/RL 后训练论文 + 在 SmolVLA 上实操 LoRA。4 天
6. 前沿持续阅读（每周 2-3h）：世界模型（dreamzero/motus）、视频生成预训练、Open X-Embodiment。——岗 2 的 dreamzero/motus 要求也在此覆盖。

## P5 Sim2Real + 部署 + 训练工程（2 周）[真机 + 本地]

1. 域随机化清单落地（光照/纹理/物块），real2sim 简易场景重建（单物块级，不上 3DGS）。4 天
2. 量化/蒸馏/端侧：ONNX 导出 + INT8（tflite 经验迁移），3050 推理 benchmark。4 天
3. 分布式训练概念（岗 1 加分）：DDP 双进程实操 + FSDP/ZeRO 读文档。2 天
4. 真机评测：策略跑真机 100 次抓取统计成功率，写评测脚本。4 天

## P6 求职冲刺（2 周）[全设备]

1. 作品集：GitHub（sim2sim + LeRobot 数据集 + SmolVLA demo）+ README + 演示视频。1 周
2. 简历逐条映射岗 1 关键词：VLA/真机数据闭环/后训练/Sim2Real/标定。2 天
3. 自我介绍两版话术 + 面试题库（运动学、BC vs RL、VLA 架构）。2 天
4. 开源 PR：LeRobot 或 OpenPI 的 good-first-issue——岗 1 加分项直接命中。3-4 天
5. 岗 2 专属：dreamzero/motus 复现计划 1 页纸。1 天

---

## 云租策略

只租两窗口：P3 约 2 周 + P4 约 2 周，4090/A5000 24GB 级。预算估 300-600 元。

## 论文清单（按读序）

ACT、Diffusion Policy、ALOHA、RT-1、RT-2、OpenVLA、π0、π0.5、SmolVLA、DreamZero/Motus（岗 2）、Spinning Up。

## 岗位覆盖自查

- 岗 1 全条目：VLA 端到端（P4）、数据采集闭环（P2）、后训练（P4-5）、Sim2Real/real2sim（P3/P5）、ROS/标定/运动学（P1）、分布式（P5-3）、量化蒸馏端侧（P5-2）、开源贡献（P6-4）、世界模型/OXE（P4-6）。
- 岗 2 全条目：环境搭建与复现（P2/P4）、运动控制适配（P3-4）、文档（P6）、真机经验（全程）、LLM 编程工具（全程）。
- 诚实短板：无顶会论文——用复现 + 开源 PR + demo 视频补；C++ 不做（Python 即可满足"至少一种"）。
