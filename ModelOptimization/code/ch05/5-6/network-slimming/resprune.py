#coding:utf8
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision import datasets, transforms
from models import *
from mydataset import MyDataset
os.environ["OMP_NUM_THREADS"] = "1"

## 剪枝配置参数
parser = argparse.ArgumentParser(description='PyTorch Slimming CIFAR prune')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA training')
parser.add_argument('--depth', type=int, default=164,
                    help='depth of the resnet')
parser.add_argument('--percent', type=float, default=0.5,
                    help='scale sparse rate (default: 0.5)')
parser.add_argument('--model', default='checkpoints/checkpoint.pth.tar', type=str, metavar='PATH',
                    help='path to the model')
parser.add_argument('--save', default='pruned/', type=str, metavar='PATH',
                    help='path to save pruned model (default: none)')
args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

## 结果文件夹
resultdir = args.save + str(args.percent)
if not os.path.exists(resultdir):
    os.makedirs(resultdir)

## 定义模型载入参数
nclass = 20
model = resnet(depth=args.depth, nclass=nclass)
checkpoint = torch.load(args.model,map_location=lambda storage,loc: storage)
model.load_state_dict(checkpoint['state_dict'])
if args.cuda:
    model.cuda()

## 通道BN参数的数量
total = 0
for m in model.modules():
    if isinstance(m, nn.BatchNorm2d):
        total += m.weight.data.shape[0]

## 收集BN缩放系数
bn = torch.zeros(total)
index = 0
for m in model.modules():
    if isinstance(m, nn.BatchNorm2d):
        size = m.weight.data.shape[0]
        bn[index:(index+size)] = m.weight.data.abs().clone()
        index += size

## 根据绝对值对BN缩放系数进行排序，根据裁剪比例获得阈值
y, i = torch.sort(bn)
thre_index = int(total * args.percent)
thre = y[thre_index]
print('prun th='+str(thre))

pruned = 0
cfg = []
cfg_mask = []
for k, m in enumerate(model.modules()):
    if isinstance(m, nn.BatchNorm2d):
        weight_copy = m.weight.data.abs().clone()
        mask = weight_copy.gt(thre).float() ##获得掩膜
        pruned = pruned + mask.shape[0] - torch.sum(mask) ## 累加被剪枝的通道数量
        m.weight.data.mul_(mask) ## 根据掩膜调整缩放系数
        m.bias.data.mul_(mask) ## 根据掩膜调整偏置系数
        cfg.append(int(torch.sum(mask))) ## 获得当前层保留的通道数
        cfg_mask.append(mask.clone()) ## 保存当前层掩膜
        print('layer index: {:d} \t total channel: {:d} \t remaining channel: {:d}'.
            format(k, mask.shape[0], int(torch.sum(mask))))
    elif isinstance(m, nn.MaxPool2d):
        cfg.append('M')

## 计算整体的剪枝率
pruned_ratio = pruned/total

print('Pre-processing Successful!')

## 数据
data_dir = './data'
image_size = 256
crop_size = 224
nclass = 20
    
data_transforms = {
        'val': transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
        ])
    }

# 构建MyDataset实例
val_data = MyDataset(data_dir=data_dir, filelist="data/GHIM-20/val_shuffle.txt", transform=data_transforms['val'])

## 创建数据指针，设置batch大小，shuffle，多进程数量
test_loader = torch.utils.data.DataLoader(val_data,batch_size=4,shuffle=False,num_workers=1)

## 对预剪枝后的模型计算准确率
def test(model):
    kwargs = {'num_workers': 1, 'pin_memory': True} if args.cuda else {}
    model.eval()
    correct = 0
    for data, target in test_loader:
        if args.cuda:
            data, target = data.cuda(), target.cuda()
        data, target = Variable(data, volatile=True), Variable(target)
        output = model(data)
        pred = output.data.max(1, keepdim=True)[1]
        correct += pred.eq(target.data.view_as(pred)).cpu().sum()

    print('\nTest set: Accuracy: {}/{} ({:.1f}%)\n'.format(
        correct, len(test_loader.dataset), 100. * correct / len(test_loader.dataset)))
    return correct / float(len(test_loader.dataset))

acc = test(model)

## 真正进行剪枝
print(cfg)
newmodel = resnet(depth=args.depth)
if args.cuda:
    newmodel.cuda()

## 计算参数量
num_parameters = sum([param.nelement() for param in newmodel.parameters()])
savepath = os.path.join(resultdir, "prune.txt")
with open(savepath, "w") as fp:
    fp.write("Configuration: \n"+str(cfg)+"\n")
    fp.write("Number of parameters: \n"+str(num_parameters)+"\n")
    fp.write("threshold:"+str(thre))
    fp.write("Test accuracy: \n"+str(acc))

old_modules = list(model.modules())
new_modules = list(newmodel.modules())
layer_id_in_cfg = 0
start_mask = torch.ones(3) ##数据层通道数
end_mask = cfg_mask[layer_id_in_cfg]
conv_count = 0

for layer_id in range(len(old_modules)):
    m0 = old_modules[layer_id]
    m1 = new_modules[layer_id]
    if isinstance(m0, nn.BatchNorm2d):
        idx1 = np.squeeze(np.argwhere(np.asarray(end_mask.cpu().numpy()))) ##返回非0的数组元素
        if idx1.size == 1:
            idx1 = np.resize(idx1,(1,))

        if isinstance(old_modules[layer_id + 1], channel_selection): ##如果后接channel_selection层，当前BN层不进行实际裁剪，因为是瓶颈网络层的输入层，会影响跳层连接，但是后面接的卷积层会进行裁剪，所以添加了一个通道选择操作
            m1.weight.data = m0.weight.data.clone()
            m1.bias.data = m0.bias.data.clone()
            m1.running_mean = m0.running_mean.clone()
            m1.running_var = m0.running_var.clone()

            # We need to set the channel selection layer.
            m2 = new_modules[layer_id + 1]
            m2.indexes.data.zero_()
            m2.indexes.data[idx1.tolist()] = 1.0

            layer_id_in_cfg += 1
            start_mask = end_mask.clone()
            if layer_id_in_cfg < len(cfg_mask):
                end_mask = cfg_mask[layer_id_in_cfg]
        else:
            m1.weight.data = m0.weight.data[idx1.tolist()].clone()
            m1.bias.data = m0.bias.data[idx1.tolist()].clone()
            m1.running_mean = m0.running_mean[idx1.tolist()].clone()
            m1.running_var = m0.running_var[idx1.tolist()].clone()
            layer_id_in_cfg += 1
            start_mask = end_mask.clone()
            if layer_id_in_cfg < len(cfg_mask):  # do not change in Final FC
                end_mask = cfg_mask[layer_id_in_cfg]
    elif isinstance(m0, nn.Conv2d):
        if conv_count == 0: ##第一个卷积层，不进行裁剪
            m1.weight.data = m0.weight.data.clone()
            conv_count += 1
            continue
        if isinstance(old_modules[layer_id-1], channel_selection) or isinstance(old_modules[layer_id-1], nn.BatchNorm2d):
            # 如果在BN或者channel_selection之后，进行裁剪
            conv_count += 1
            idx0 = np.squeeze(np.argwhere(np.asarray(start_mask.cpu().numpy())))
            idx1 = np.squeeze(np.argwhere(np.asarray(end_mask.cpu().numpy())))
            print('In shape: {:d}, Out shape {:d}.'.format(idx0.size, idx1.size))
            if idx0.size == 1:
                idx0 = np.resize(idx0, (1,))
            if idx1.size == 1:
                idx1 = np.resize(idx1, (1,))
            w1 = m0.weight.data[:, idx0.tolist(), :, :].clone() ## 取输入维度

            # 如果是瓶颈模块中的最后一个卷积层，那么输出通道不要裁剪，以便和瓶颈模块的输入通道一致；如果不是，则正常裁剪
            if conv_count % 3 != 1: 
                w1 = w1[idx1.tolist(), :, :, :].clone() ## 取输出维度
            m1.weight.data = w1.clone() ## 权重赋值，覆盖之前的维度
            continue

        # 对于下采样卷积层，没有和BN配合使用，因此不需要裁剪
        m1.weight.data = m0.weight.data.clone()

    elif isinstance(m0, nn.Linear): ## 全连接层，当作1*1卷积
        idx0 = np.squeeze(np.argwhere(np.asarray(start_mask.cpu().numpy())))
        if idx0.size == 1:
            idx0 = np.resize(idx0, (1,))
        m1.weight.data = m0.weight.data[:, idx0].clone()
        m1.bias.data = m0.bias.data.clone()

torch.save({'cfg': cfg, 'state_dict': newmodel.state_dict()}, os.path.join(resultdir, 'pruned.pth.tar'))

print(newmodel)
model = newmodel
test(model)
