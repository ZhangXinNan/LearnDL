
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleConv3(nn.Module):
    def __init__(self, nclass):
        super(SimpleConv3, self).__init__()
        self.conv1 = nn.Conv2d(3, 12, 3, 2)
        self.bn1 = nn.BatchNorm2d(12)
        self.conv2 = nn.Conv2d(12, 24, 3, 2)
        self.bn2 = nn.BatchNorm2d(24)
        self.conv3 = nn.Conv2d(24, 48, 3, 2)
        self.bn3 = nn.BatchNorm2d(48)
        self.fc1 = nn.Linear(48 * 5 * 5, 1200)
        self.fc2 = nn.Linear(1200, 128)
        self.fc3 = nn.Linear(128, nclass)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(-1, 48 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


if __name__ == '__main__':
    from torchsummary import summary
    from thop import profile
    net = SimpleConv3(2)
    x = torch.randn(1, 3, 48, 48)

    summary(net, input_size=(3, 48, 48))   # 原来写成了 input_isze

    n_params = sum(p.numel() for p in net.parameters())
    print("输入数据参数量：", x.numel())
    print("模型参数量：", n_params, f"≈ {n_params*4/1024**2:.2f} MB (fp32)")

    # 用 hook 统计每层输出激活值的数量（前向时要存下来，反向时会用到）
    acts = []
    hooks = [m.register_forward_hook(lambda m, i, o: acts.append(o.numel()))
             for m in net.modules() if len(list(m.children())) == 0]
    macs, _ = profile(net, inputs=(x,), verbose=False)
    for h in hooks: h.remove()
    print("前向与反向计算内存参数量：", sum(acts), f"≈ {sum(acts)*4/1024**2:.3f} MB")
    print(f"MACs: {macs/1e6:.2f}M, FLOPs ≈ {2*macs/1e6:.2f}M")


