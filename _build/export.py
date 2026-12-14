import torch, numpy as np
from naf_arch import NAFNet
net=NAFNet(img_channel=3,width=32,middle_blk_num=1,enc_blk_nums=[1,1,1,28],dec_blk_nums=[1,1,1,1])
sd=torch.load('NAFNet-GoPro-width32.pth',map_location='cpu',weights_only=False)
sd=sd.get('params',sd)
print(net.load_state_dict(sd,strict=True))
net.eval()
T=256
x=torch.rand(1,3,T,T)
torch.onnx.export(net,x,'nafnet_gopro_w32.onnx',opset_version=17,input_names=['input'],output_names=['output'],dynamo=False)
import onnxruntime as ort
sess=ort.InferenceSession('nafnet_gopro_w32.onnx',providers=['CPUExecutionProvider'])
o=sess.run(None,{'input':x.numpy()})[0]
with torch.no_grad(): r=net(x).numpy()
print('maxdiff',np.abs(o-r).max())
