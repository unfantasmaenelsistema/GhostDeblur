import torch, numpy as np, sys
from srvgg_arch import SRVGGNetCompact
net=SRVGGNetCompact(num_in_ch=3,num_out_ch=3,num_feat=64,num_conv=32,upscale=4,act_type='prelu')
sd=torch.load('../../../NAFDeblur/_build/realesr-general-x4v3.pth',map_location='cpu',weights_only=False)
sd=sd.get('params',sd)
print(net.load_state_dict(sd,strict=True)); net.eval()
T=128
x=torch.rand(1,3,T,T)
torch.onnx.export(net,x,'../models/realesr_general_x4v3.onnx',opset_version=17,input_names=['input'],output_names=['output'],dynamo=False)
import onnxruntime as ort
s=ort.InferenceSession('../models/realesr_general_x4v3.onnx',providers=['CPUExecutionProvider'])
o=s.run(None,{'input':x.numpy()})[0]
with torch.no_grad(): r=net(x).numpy()
print(o.shape,'maxdiff',np.abs(o-r).max())
