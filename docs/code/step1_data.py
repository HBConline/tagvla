# 第1步：认识张量——数据长什么样
import torch

# 造 100 个样本：x 随机，y = 3x + 2（这是我们想让模型"发现"的规律）
x = torch.rand(100, 1)   # 100行1列，取值 [0,1)
y = 3 * x + 2

print("x 的形状:", x.shape)        # torch.Size([100, 1])
print("y 的形状:", y.shape)
print("x 前 3 行:\n", x[:3])       # 切片和 numpy 一样
print("y 前 3 行:\n", y[:3])
print("验证规律 y = 3x+2:")
print((y[:3] - (3 * x[:3] + 2)))   # 应该全是 0
