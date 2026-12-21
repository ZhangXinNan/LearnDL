
import torch
import torch.nn as nn


def layer_stats(net, input_size, dtype_bytes=4):
    rows = []

    def hook(m, inp, out):
        x = inp[0]
        params = sum(p.numel() for p in m.parameters(recurse=False))
        n_in, n_out = x.numel(), out.numel()
        if isinstance(m, nn.Conv2d):
            k = m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
            flops = k * n_out + (n_out if m.bias is not None else 0)
            madd = (2 * k - 1) * n_out + (n_out if m.bias is not None else 0)
        elif isinstance(m, nn.Linear):
            flops = m.in_features * n_out + (n_out if m.bias is not None else 0)
            madd = (2 * m.in_features - 1) * n_out + (n_out if m.bias is not None else 0)
        elif isinstance(m, nn.BatchNorm2d):
            flops = 2 * n_out * (2 if m.affine else 1)
            madd = flops
        elif isinstance(m, (nn.ReLU, nn.ReLU6)):
            flops, madd = n_out, n_out
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
            ks = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0] * m.kernel_size[1]
            ks = ks * ks if isinstance(m.kernel_size, int) else ks
            flops, madd = (ks - 1) * n_out, (ks - 1) * n_out
        else:
            flops, madd = 0, 0
        rows.append(dict(name=m._name, type=type(m).__name__,
                         in_shape=list(x.shape[1:]), out_shape=list(out.shape[1:]),
                         params=params, madd=madd, flops=flops,
                         read=(n_in + params) * dtype_bytes,
                         write=n_out * dtype_bytes))

    hooks = []
    for name, m in net.named_modules():
        if len(list(m.children())) == 0:
            m._name = name
            hooks.append(m.register_forward_hook(hook))
    net.eval()
    with torch.no_grad():
        net(torch.randn(1, *input_size))
    for h in hooks:
        h.remove()
    '''
    def h(n, unit=""):  # 人类可读格式
        for s, u in [(1e9, "G"), (1e6, "M"), (1e3, "K")]:
            if n >= s: return f"{n/s:.2f}{u}{unit}"
        return f"{n}{unit}"

    def mb(b): return f"{b/1024**2:.3f} MB"
    '''

    lines = ["| Layer | Type | Input | Output | Params | MAdd | FLOPs | MemRead | MemWrite |",
             "|---|---|---|---|--:|--:|--:|--:|--:|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['type']} | {r['in_shape']} | {r['out_shape']} | "
                     f"{r['params']:,} | {r['madd']:,} | {r['flops']:,} | "
                     f"{r['read']:,} | {r['write']:,} |")
    T = {k: sum(r[k] for r in rows) for k in ["params", "madd", "flops", "read", "write"]}
    # lines.append(f"| **Total** | | | | **{T['params']:,}** | **{h(T['madd'])}** | "
                #  f"**{h(T['flops'])}** | **{mb(T['read'])}** | **{mb(T['write'])}** |")
    lines.append(f"| **Total** | | | | **{T['params']:,}** | **{T['madd']:,}** | "
                 f"**{T['flops']:,}** | **{T['read']:,}** | **{T['write']:,}** |")
    lines.append(f"\n- 参数内存：{T['params'] * dtype_bytes}")
    lines.append(f"- 总访存 (Read + Write)：{T['read'] + T['write']}")
    lines.append(f"- 算术强度 FLOPs/Byte：{T['flops'] / (T['read'] + T['write']):.2f}")
    md = "\n".join(lines)
    print(md)
    return md


if __name__ == '__main__':
    from simpleconv3 import SimpleConv3
    net = SimpleConv3(2)
    md = layer_stats(net, (3, 48, 48))
    with open("simpleconv3_stats.md", "w") as f:
        f.write(md)
