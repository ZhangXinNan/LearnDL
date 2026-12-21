import copy, torch, torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity
from torch.nn.utils.fusion import fuse_conv_bn_eval
import torch.utils.benchmark as benchmark
from simpleconv3 import SimpleConv3

def fuse(net):
    net = copy.deepcopy(net).eval()
    for c, b in [("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3")]:
        setattr(net, c, fuse_conv_bn_eval(getattr(net, c), getattr(net, b)))
        setattr(net, b, nn.Identity())
    return net

dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = SimpleConv3(2).eval()
fused = fuse(net)
x = torch.randn(1, 3, 48, 48)
with torch.no_grad():
    print("max |diff| after fusion:", (net(x) - fused(x)).abs().max().item())

# 1) torch.utils.benchmark
results = []
for bs in [1, 8, 32]:
    for d in ["cpu"] + (["mps"] if dev == "mps" else []):
        for tag, m in [("原始", net), ("融合BN", fused)]:
            mm = copy.deepcopy(m).to(d); xx = torch.randn(bs, 3, 48, 48, device=d)
            t = benchmark.Timer(stmt="with torch.no_grad(): m(x)", globals={"m": mm, "x": xx, "torch": torch},
                                label="SimpleConv3", sub_label=f"{d} {tag}", description=f"bs={bs}")
            results.append(t.blocked_autorange(min_run_time=0.5))
benchmark.Compare(results).print()

# 2) torch.profiler + record_function + chrome trace
with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True,
                              profile_memory=True, with_flops=True) as p:
    for _ in range(100):
        with record_function("forward"):
            net(x)
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))
print(p.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=8))
p.export_chrome_trace("trace_cpu.json")
