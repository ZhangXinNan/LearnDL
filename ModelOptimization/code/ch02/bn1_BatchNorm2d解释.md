

BN 在推理时做的是什么： 对每个元素计算
y = γ·(x − μ) / √(σ² + ε) + β

其中 μ 和 σ² 是训练时统计出的 running_mean 和 running_var，推理时都是常数。

Params = 24： 只有 γ 和 β 是可学习参数，每个通道各 1 个，所以是 2×12。running_mean 和 running_var 属于 buffer，不计入 parameters()，所以没有算在里面，但它们实际上也占 24 个数。

FLOPs = 4n： 每个元素依次做减 μ、除以 √(σ²+ε)、乘 γ、加 β 这 4 次运算，6,348 个元素一共是 25,392 次。√(σ²+ε) 每个通道只算一次，可以忽略。

这里口径不太一致，我直接说明：

按 conv 那里"一次乘加算 1"的严格口径，BN 应该是 MAdd = 4n、FLOPs ≈ 2n，因为"减和除"、"乘和加"可以各配成一对。torchstat 用的正是 2n。我们的代码把 FLOPs 也写成 4n，所以比 torchstat 多了 2n，这就是之前说的 1% 差异的一部分。
实际部署时会先把常数合并成 y = a·x + b（a = γ/√(σ²+ε)，b = β − a·μ），每个元素只剩 1 次乘加。再进一步，BN 还会被融合进前面的 conv 的权重和 bias 里，这时 BN 的开销直接变成 0。TensorRT、ONNX Runtime 都是这样处理的。

MemRead = (n + 24)×4： 读入 6,348 个输入，再加上 γ、β。如果把 running_mean 和 running_var 也算进去，应该再加 24×4 = 96 B，这一项我们的代码和 torchstat 都没算，差别很小。

MemWrite = n×4： 输出和输入形状相同，写出 6,348 个 fp32。

如果你想统一成严格口径，把代码里 BN 的 FLOPs 改成 2 * n_out、MAdd 保持 4n 即可。


