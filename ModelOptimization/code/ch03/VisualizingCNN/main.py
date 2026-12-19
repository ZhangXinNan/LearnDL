#coding:utf8
import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision.transforms import transforms
import numpy as np
import cv2
from functools import partial
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

from models import Vgg16Conv
from models import Vgg16Deconv
from utils import decode_predictions

## 图片预处理
def load_images(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])
    
    img = transform(img)
    img.unsqueeze_(0)
    return img

## 创建钩子，获取特征图
def store(model):
    def hook(module, input, output, key):
        if isinstance(module, nn.MaxPool2d):
           model.feature_maps[key] = output[0]
           model.pool_locs[key] = output[1]
        else:
           model.feature_maps[key] = output
    
    for idx, layer in enumerate(model._modules.get('features')):    
        layer.register_forward_hook(partial(hook, key=idx))

## 可视化deconv的结果
def vis_layer(layer, vgg16_conv, vgg16_deconv):
    num_feat = vgg16_conv.feature_maps[layer].shape[1]
    new_feat_map = vgg16_conv.feature_maps[layer].clone()

    # 选择激活值最大的
    act_lst = []
    for i in range(0, num_feat):
        choose_map = new_feat_map[0, i, :, :]
        activation = torch.max(choose_map) ##所有图中最大的激活值
        act_lst.append(activation.item())

    act_lst = np.array(act_lst)
    mark = np.argmax(act_lst)
    choose_map = new_feat_map[0, mark, :, :]

    ## 保存最大激活通道值
    map_image = choose_map.data.numpy()
    map_image = (map_image - map_image.min()) / (map_image.max() - map_image.min()) * 255
    map_image = map_image.astype(np.uint8)
    print('feature map value'+str(np.unique(map_image)))
    max_activation = torch.max(choose_map)

    print("mark="+str(mark))
    print("max activation="+str(max_activation))

    # 非最大激活通道置为0
    if mark == 0:
        new_feat_map[:, 1:, :, :] = 0
    else:
        new_feat_map[:, :mark, :, :] = 0
        if mark != vgg16_conv.feature_maps[layer].shape[1] - 1:
            new_feat_map[:, mark + 1:, :, :] = 0
   
    ## 非极大值抑制，只保留最大激活点的值，其他值置为0 
    choose_map_max = torch.where(choose_map==max_activation,choose_map,torch.zeros(choose_map.shape))

    new_feat_map[0, mark, :, :] = choose_map_max
    print("new_feat_map max="+str(torch.max(new_feat_map[0, mark, :, :])))    
   
    ## 进行反卷积，直到输入图像层 
    deconv_output = vgg16_deconv(new_feat_map, layer, vgg16_conv.pool_locs)

    new_img = deconv_output.data.numpy()[0].transpose(1, 2, 0)  # (H, W, C)
    new_img = (new_img - new_img.min()) / (new_img.max() - new_img.min()) * 255
    new_img = new_img.astype(np.uint8)
    
    return new_img,map_image,int(max_activation),mark
    
if __name__ == '__main__':
    
    img_path = './data/8.jpg'

    ## 前向传播
    img = load_images(img_path)
    vgg16_conv = Vgg16Conv()
    vgg16_conv.eval()
    store(vgg16_conv) ##钩子
    conv_output = vgg16_conv(img)
    pool_locs = vgg16_conv.pool_locs
    print('Predicted:', decode_predictions(conv_output, top=3)[0])
    
    ## 反卷积模型
    vgg16_deconv = Vgg16Deconv()
    vgg16_deconv.eval()

    plt.figure(num=None, figsize=(16, 12), dpi=80)
    plt.subplot(2, 4, 1)
    plt.title('original picture')
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))    

    for idx, layer in enumerate([14, 17, 19, 21, 24, 26, 28]): ##conv3_3,conv4_1,conv4_2,conv4_3,conv5_1,conv5_2,conv5_3
    ## for idx, layer in enumerate(vgg16_conv.conv_layer_indices):        
        plt.subplot(2, 4, idx+2)
        img,featuremap,activation,channelindex = vis_layer(layer, vgg16_conv, vgg16_deconv) ##从某一层开始，反向得到特征图和激活值
        cv2.imwrite('results/image_'+str(layer)+'.jpg',img)
        cv2.imwrite('results/feature_'+str(layer)+'_'+str(channelindex)+'.jpg',featuremap)
        plt.title(f'{layer} layer, the max activations is {activation}')
        plt.imshow(img)
        # plt.colorbar()

    # plt.show()
    plt.savefig('result.jpg')
    print('result picture has save at ./result.jpg')
