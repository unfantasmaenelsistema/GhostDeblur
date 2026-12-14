"""Servidor de pruebas: la API real de GhostDeblur por HTTP para probar la UI en un navegador normal."""
import sys, os, json, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ghostdeblur as g
from http.server import ThreadingHTTPServer
WORK = os.path.abspath(os.path.join(os.path.dirname(__file__), 'work'))
api = g.Api(); g._api_ref = api
SHIM = b"""<script>
const rpc=(m,...a)=>fetch('/rpc',{method:'POST',body:JSON.stringify({m,a})}).then(r=>r.json());
window.__NATIVE_APP__=true;
window.pywebview={api:new Proxy({},{get:(_,m)=>(...a)=>rpc(m,...a)})};
</script></head>"""
class H(g.Handler):
    def _serve_index(self):
        html=open(os.path.join(g.WEB_DIR,'index.html'),'rb').read().replace(b'</head>',SHIM,1)
        self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(html))); self.end_headers(); self.wfile.write(html)
    def do_POST(self):
        d=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        m,a=d['m'],d['a']
        if m in ('choose_files','choose_folder'):
            r=api.set_files([os.path.join(WORK,f) for f in ('borrosa.png','pixelada.png','comprimida.jpg')])
        else:
            r=getattr(api,m)(*a)
        b=json.dumps(r).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
ThreadingHTTPServer(('127.0.0.1',8940),H).serve_forever()
