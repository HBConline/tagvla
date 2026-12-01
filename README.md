# TagVLA

**基于 SmolVLA 的 AprilTag 位姿 token 注入机械臂抓取系统**

[![CI](https://github.com/HBConline/tagvla/actions/workflows/ci.yml/badge.svg)](https://github.com/HBConline/tagvla/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

面向 SO-101 机械臂的 pick-and-place 抓取放置系统。核心目标：**真机 sim2real 零数据采集**——
全部训练数据由脚本化仿真自动生成，真机侧通过 AprilTag 实时提供物体精确位姿，以域不变量弥合
仿真渲染与真实画面的视觉差距。

## 架构

```mermaid
flowchart LR
    subgraph sensing [感知]
        CAM1[俯视相机] --> PnP[AprilTag36h11 + PnP]
        CAM2[腕部相机] --> PnP
        PnP --> P10[10D 位姿 x,y,z,quat,visible,u,v]
    end
    subgraph model [TagVLA-full]
        P10 --> TOK[3 个度量 token]
        P10 --> ANCH[像素锚定 Fourier+高斯]
        TOK --> VLM[SmolVLA VLM 前缀]
        ANCH --> VLM
        VLM --> EXP[动作专家 + adaLN-zero 调制]
        VLM --> GATE[可见性硬门控]
        EXP --> ACT[6 关节动作]
    end
    ACT --> ARM[SO-101 / 仿真闭环]
```

四机制（相对原版 SmolVLA 的增量）：

| 机制 | 作用 |
|---|---|
| 度量 token ×3 | 10D 位姿编码进 VLM 前缀，与视觉/语言表征融合 |
| 像素锚定 | u,v →18 维 Fourier → 高斯聚光灯写入视觉补丁 |
| adaLN-zero | 位姿逐层调制动作专家（DiT 配方，零初始化） |
| 可见性门控 | sigmoid × 硬掩码，Tag 丢失时安全降级 |

## 主要结果（仿真闭环，50 集×配对种子）

| 条件 | 成功率 | 说明 |
|---|---|---|
| baseline 纯视觉（干净） | 62.0% | 100 集锚点 |
| **TagVLA-full（干净）** | **63.0%** | 100 集锚点 |
| full 位姿置零 | 50.0% | 通道内容因果证据 |
| full 错误位姿 | 52.0% | 反事实对照 |
| baseline（传感劣化） | 46.0% | 纯视觉 −16pp |
| **full（传感劣化）** | **56.0%** | **仅 −7pp，Tag 缓冲退化** |
| full 置零（传感劣化） | 36.0% | 同扰动最差 |

传感劣化 = contrast×0.75 + brightness×0.55 + Gaussian σ15 施加于全部相机。
结论：位姿注入收益因果成立，且在域劣化下把损失砍掉一半以上——sim2real 主张的机制证据。

## 仓库结构

```
tagvla/
├── configs/                  # 训练配置（baseline / pose-full）
├── lerobot_patches/          # ★ 对 lerobot 0.6.1 的架构补丁（核心贡献）
│   ├── policies/smolvla/     #   configuration / modeling / smolvlm_with_expert
│   ├── processor/            #   零方差归一化恒等修复
│   └── scripts/              #   lerobot_train（pose 增广接线）
├── scripts/                  # 场景生成、采集、评测、标定、真机工具
│   ├── merge_dodeca_scene.py #   MuJoCo 场景（三池化物体+盒+Tag 纹理）
│   ├── collect_dodeca_demos.py # 脚本化示范采集（50Hz / 10D 标签）
│   ├── eval_dodeca_sim.py    #   闭环评测（--pose-feed / --domain / --resume）
│   ├── hand_eye_calib.py     #   真机手眼标定
│   └── real_look.py          #   真机物体定位（stage-1）
├── tests/                    # 34 项单测
├── tools/                    # 批量评测/训练驱动脚本
├── docs/superpowers/specs/   # 设计 spec（§8 TagVLA-full）
└── .github/workflows/ci.yml  # CI：补丁覆盖 + pytest
```

## 快速开始

```bash
# 1. 环境
git clone https://github.com/HBConline/tagvla.git
cd tagvla
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "lerobot[training,dataset]==0.6.1" opencv-python mujoco scipy pytest pyyaml

# 2. 应用架构补丁（必须，否则无 pose 通道）
python - <<'PY'
import shutil, lerobot
from pathlib import Path
src = Path("lerobot_patches"); dst = Path(lerobot.__file__).parent
for f in src.rglob("*.py"):
    rel = f.relative_to(src)
    shutil.copy2(f, dst / rel)
    print("patched", rel)
PY

# 3. 测试
pytest tests/ -q

# 4. 训练（需数据集，见 docs spec）
lerobot-train --config_path configs/dodeca_sim_pose.yaml

# 5. 评测（配对种子闭环）
python scripts/eval_dodeca_sim.py --trials 50 --pose --ckpt <ckpt> --seed 0 --out outputs/eval
```

## 真机适配（进行中）

- 双相机内外参标定：`scripts/apriltag_pose.py` + 手眼 `scripts/hand_eye_calib.py`
- 物体定位 stage-1：`scripts/real_look.py`
- 打印用 Tag 尺寸按 `POOL_TAG_S_M=0.022`（物体）/ 0.08（盒）约定

## 路线图

- [x] 仿真数据管线（1000 集 / 50Hz / 430,216 帧 / 10D 标签）
- [x] TagVLA-full 四机制 + 归一化 NaN 修复
- [x] 七格鲁棒性剖面（消融 × 域扰动）
- [x] 真机内外参 / 手眼标定
- [ ] 经典 Tag 伺服基线（B 组）
- [ ] 250 集数据效率曲线
- [ ] 真机闭环抓取实测

## 引用

```bibtex
@software{tagvla2026,
  title  = {TagVLA: AprilTag Pose Token Injection for Sim2Real Pick-and-Place},
  author = {Hong Bichen},
  year   = {2026},
  url    = {https://github.com/HBConline/tagvla}
}
```

## License

[MIT](LICENSE)
