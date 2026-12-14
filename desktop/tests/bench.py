import sys, time, numpy as np
sys.path.insert(0,'.')
from PIL import Image
from engine import deblur as d
d.set_models_dir('models')
g=d.device_options(); print(g)
dev=g['default']
R='C:/Users/jpm_7/Desktop/CLAUDE/'
orig=np.asarray(Image.open(R+'NAFDeblur/orig_test.png').convert('RGB'))
def psnr(a,b):
    m=((a.astype(float)-b.astype(float))**2).mean(); return 10*np.log10(255**2/m)
cases={'deblur_fast':R+'NAFDeblur/blur_test.png','deblur_hq':R+'NAFDeblur/blur_test.png',
       'jpeg10':R+'NAFDeblur/swinir_prueba/ejemplo_jpeg_q10.jpg','jpeg20':R+'NAFDeblur/swinir_prueba/ejemplo_jpeg_q10.jpg'}
for k,p in cases.items():
    a=np.asarray(Image.open(p).convert('RGB'))
    t=time.time(); out,lab=d.process_array(a,k,dev); dt=time.time()-t
    t=time.time(); out,lab=d.process_array(a,k,dev); dt2=time.time()-t
    print(k,lab,'first',round(dt,1),'s second',round(dt2,2),'s psnr in',round(psnr(orig,a),2),'out',round(psnr(orig,out),2),flush=True)
lo=np.asarray(Image.open(R+'repos/GhostDeblur/examples/ejemplo_pixelado_150x100.png').convert('RGB'))
for k in ('sr_fast','sr_photo'):
    t=time.time(); out,lab=d.process_array(lo,k,dev); dt=time.time()-t
    t=time.time(); out,lab=d.process_array(lo,k,dev); dt2=time.time()-t
    print(k,lab,out.shape,'first',round(dt,1),'second',round(dt2,2),'psnr',round(psnr(orig,out),2),flush=True)
