# SO-ARM101 · MuJoCo Web Viewer

浏览器里控制 SO-101 机械臂（MuJoCo WASM + Three.js）。

## 启动

```bash
cd web_viewer
python serve.py 8765        # 必须用这个服务器（带 COOP/COEP 头，wasm 多线程需要）
# 打开 http://127.0.0.1:8765/
```

> 直接双击 index.html 或用普通 http.server 会因缺 COOP/COEP 头而线程报错。

## 操作

| 操作 | 效果 |
|---|---|
| 画面左键拖 / 右键拖 / 滚轮 | 旋转 / 平移 / 缩放 |
| 右侧滑条 | 6 关节目标位置（rad） |
| 方向键 ←→ | 微调选中关节点（Shift 加速） |
| ↑↓ 或数字 1-6 | 选择关节 |
| 回零位 / 挥手机 / 开合爪 | 预设动作 |
| 暂停 | 冻结仿真 |

## 实现要点

- `so101_web.xml`：把原场景的5个 `gear=0` 电机换成 **position 执行器**（浏览器里没有
  Python 的 `servo_model.py` 回调），并强制 `timestep=0.0005 + implicitfast`
  —— 否则臂会重力下垂并高频振荡（0.002s 下执行器饱和极限环）。
- wasm 用 npm `mujoco@3.1.6`（**不要用3.1.16**，其多线程构建在 Windows 上会崩渲染进程）。
- 渲染：`mjv_updateScene` → Three.js（坐标 z-up→y-up 由 `armGroup.rotation.x=-π/2` 完成）。
- 自检：`_headed_test.py`（playwright + 系统 Edge，断言 MODEL_OK、键盘/按钮改变 qpos、无页面错误）。

## 与桌面版的关系

桌面版 `dist/so101_mujoco_pack/`（start.bat + viewer.py + servo_model.py）保留
gear=0 + Python 舵机回调的高保真动力学；本 web 版是轻量交互演示，动力学用
position 执行器近似。
