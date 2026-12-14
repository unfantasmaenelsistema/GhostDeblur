import sys, os, time, glob
sys.path.insert(0,'.')
import ghostdeblur as g
a=g.Api(); info=a.info(); print('gpus',info['gpus'],'default',info['default'],'models ok',sum(m['available'] for m in info['models']),'/',len(info['models']))
for key,files,scale in (('deblur_hq',['tests/work/borrosa.png'],None),('sr_photo',['tests/work/pixelada.png'],4),('jpeg20',['tests/work/comprimida.jpg'],None)):
    r=a.set_files([os.path.abspath(f) for f in files]); assert r['ok']
    assert a.start(key,info['default'],scale)['ok']
    while a.status()['stage']=='running': time.sleep(0.2)
    s=a.status(); print(key,s['stage'],[(i['name'],i['status'],i['error'],i['info']) for i in s['items']])
print(sorted(glob.glob('tests/work/*')))
