我想统计和比较我当前电脑上CPU/MPS常用的性能分析结果
```python
import torch
import torch.profiler
from simpleconv3 import SimpleConv3


net = SimpleConv3(2)


with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True, with_stack=True, profile_memory=True, with_flops=True) as prof:
    # for imagepath in imagepaths:
    for _ in range(10000):
        image = torch.randn(1, 3, 48, 48)
        predict = net(image)
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))
```

你这段代码有几处会让结果失真：
- 没有切到 `eval()` 和 `no_grad()`，测的其实是训练模式，还会额外构建计算图。
- `randn` 放在循环里面，生成随机数的时间也被计入了。
- 没有预热，前几次运行的初始化开销会混进结果。
- profiler 套了 10000 次循环，开销大、输出也很臃肿。

另外，MPS 是异步执行的，计时之前必须先调用 `torch.mps.synchronize()`，否则测出来的只是"提交任务"的时间。

下面这个脚本分两步：先在 CPU 和 MPS 上分别测不同 batch 下的延迟和吞吐，输出一张 Markdown 表；再分别打印两个设备上的 profiler 算子表。我没有实际运行过，如果报错就把错误发给我。


**预期会看到的现象：** 这个模型很小，batch=1 时 CPU 大概率比 MPS 快，因为 MPS 每次调度 GPU 都有固定开销。batch 变大以后 MPS 的吞吐会反超。这正好对应 Roofline 里"太小的工作量喂不饱加速器"的结论。

**读 profiler 表的提示：**
- `torch.profiler` 在 Mac 上只能记录 CPU 一侧的时间。MPS 那张表里看到的主要是提交任务的开销，GPU 上真正的执行时间要用 `torch.mps.profiler.profile()` 配合 Xcode Instruments 的 Metal System Trace 去看。
- 表里 `Total MFLOPs` 那一列只统计 conv 和 linear，可以拿来和之前手算的 FLOPs 对一下。profiler 按"乘和加各算 1 次"计数，所以数值应该接近手算 FLOPs 的 2 倍。