import torch
from models import *
nclass = 20
mynet = simpleconv5(nclass)
#mynet = resnet(nclass=nclass,depth=20)
print(mynet)

modelpath = 'model_best.pth.tar'
mynet.load_state_dict(torch.load(modelpath,map_location='cpu')['state_dict'])
mynet.train(False)
dummy_input = torch.randn((1,3,224,224))
torch.save(mynet,"model.pth")
torch.onnx.export(mynet, dummy_input, "model_best.onnx", verbose=False)
