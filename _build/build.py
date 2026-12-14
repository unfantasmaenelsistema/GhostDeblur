import base64,pathlib
r=pathlib.Path(__file__).resolve().parent.parent
logo=base64.b64encode((r.parent.parent/'icono.png').read_bytes()).decode()
t=(r/'_build/index.template.html').read_text(encoding='utf8')
(r/'index.html').write_text(t.replace('__LOGO__',logo),encoding='utf8')
print('ok')
