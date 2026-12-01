# 贡献指南

## 开发流程
1. 从 `feat/apriltag-pose` 拉功能分支：`git checkout -b feat/<topic>`
2. 提交前本地验证：`pytest tests/ -q`（34 项全绿）
3. 开 PR，说明动机、改动点与验证方式；CI 通过后合并

## 代码规范
- Python：类型标注、显式错误处理、函数 <50 行；命名 snake_case
- 提交信息：`<type>: <description>`，type ∈ feat|fix|refdocs|test|chore|perf|ci
- 不提交：数据集、checkpoint、调试截图（见 .gitignore）

## 架构补丁约定
`lerobot_patches/` 与 `lerobot==0.6.1` 一一对应；改动补丁时：
1. 更新对应文件并保持与 site-packages 实测 sha 一致
2. README 快速开始中的覆盖脚本无需变更（按路径整目录覆盖）
3. 在 PR 中注明补丁动机（对照上游 issue/设计 spec 章节）

## 测试
- 新功能/修 bug 先写测试（RED → GREEN → refactor）
- 评测协议变更必须保持配对种子可复现
