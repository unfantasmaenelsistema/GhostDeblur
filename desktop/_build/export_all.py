import torch, numpy as np, os, sys, onnxruntime as ort
W='C:/Users/jpm_7/Desktop/CLAUDE/NAFDeblur/_build/'; OUT='../models/'
def load(net,f,key=None):
    sd=torch.load(W+f,map_location='cpu',weights_only=False)
    for k in (key,'params_ema','params'):
        if k and k in sd: sd=sd[k]; break
    sd={k:v for k,v in sd.items() if not k.endswith('attn_mask')}
    r=net.load_state_dict(sd,strict=False); print(f,'missing',[k for k in r.missing_keys if not k.endswith('attn_mask')][:3],'unexp',r.unexpected_keys[:3]); return net.eval()
def export(net,T,name,fold=False):
    x=torch.rand(1,3,T,T); path=OUT+name
    torch.onnx.export(net,x,path,opset_version=17,input_names=['input'],output_names=['output'],dynamo=False)
    if fold:
        so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath=path+'.f'; ort.InferenceSession(path,so,providers=['CPUExecutionProvider']); os.replace(path+'.f',path)
    s=ort.InferenceSession(path,providers=['CPUExecutionProvider']); o=s.run(None,{'input':x.numpy()})[0]
    with torch.no_grad(): r=net(x).numpy()
    print(name,o.shape,'MB',round(os.path.getsize(path)/1e6,1),'maxdiff',float(np.abs(o-r).max()),flush=True)
which=sys.argv[1:]
if 'naf' in which:
    from naf_arch import NAFNet
    for w,f in ((32,'NAFNet-GoPro-width32.pth'),(64,'NAFNet-GoPro-width64.pth')):
        net=NAFNet(img_channel=3,width=w,middle_blk_num=1,enc_blk_nums=[1,1,1,28],dec_blk_nums=[1,1,1,1]); export(load(net,f),512,f'nafnet_gopro_w{w}_t512.onnx')
if 'esr' in which:
    from srvgg_arch import SRVGGNetCompact
    from rrdb_arch import RRDBNet
    export(load(SRVGGNetCompact(num_conv=32,upscale=4,act_type='prelu'),'realesr-general-x4v3.pth'),256,'realesr_general_x4v3_t256.onnx')
    export(load(RRDBNet(),'RealESRGAN_x4plus.pth'),256,'realesrgan_x4plus_t256.onnx')
if 'swin' in which:
    from network_swinir import SwinIR
    for q in (10,20,30,40):
        net=SwinIR(upscale=1,in_chans=3,img_size=126,window_size=7,img_range=255.,depths=[6]*6,embed_dim=180,num_heads=[6]*6,mlp_ratio=2,upsampler='',resi_connection='1conv')
        export(load(net,f'006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg{q}.pth'),126,f"swinir_jpeg{q}_t126.onnx",fold=True)
