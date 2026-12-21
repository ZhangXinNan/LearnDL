import time, torch
from torch.profiler import profile, ProfilerActivity
from simpleconv3 import SimpleConv3

def sync(dev):
    if dev == "mps": torch.mps.synchronize()

@torch.no_grad()
def bench(dev, bs, warmup=50, iters=500):
    net = SimpleConv3(2).to(dev).eval()
    x = torch.randn(bs, 3, 48, 48, device=dev)
    for _ in range(warmup): net(x)
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters): net(x)
    sync(dev)
    ms = (time.perf_counter() - t) / iters * 1e3
    return ms, bs / ms * 1e3

@torch.no_grad()
def prof(dev, bs=1, iters=100):
    net = SimpleConv3(2).to(dev).eval()
    x = torch.randn(bs, 3, 48, 48, device=dev)
    for _ in range(20): net(x)
    sync(dev)
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True,
                 profile_memory=True, with_flops=True) as p:
        for _ in range(iters): net(x)
        sync(dev)
    print(f"\n#### profiler: {dev}, batch={bs}\n")
    print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))

if __name__ == "__main__":
    torch.set_num_threads(torch.get_num_threads())  # 可改成 1 来对比单线程
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    print(f"torch {torch.__version__}, CPU threads = {torch.get_num_threads()}\n")
    print("| device | batch | latency (ms/iter) | throughput (img/s) |")
    print("|---|--:|--:|--:|")
    for bs in [1, 8, 32, 128, 512]:
        for d in devs:
            ms, ips = bench(d, bs)
            print(f"| {d} | {bs} | {ms:.4f} | {ips:.0f} |")
    for d in devs:
        prof(d)
