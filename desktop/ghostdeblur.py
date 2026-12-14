"""
GhostDeblur Desktop — quita desenfoque, pixelado y bloques JPEG de tus fotos.
App autocontenida de la familia GhoStore: servidor HTTP local + ventana nativa
WebView2 (pywebview). Los modelos (NAFNet, Real-ESRGAN, SwinIR) se ejecutan con
ONNX Runtime + DirectML en la GPU del equipo (NVIDIA, AMD o Intel) sin CUDA.
Motor en engine/deblur.py.
"""
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

from engine import deblur

IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def resource_dir():
    if getattr(sys, "frozen", False):
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def app_dir():
    """Carpeta junto al .exe (o al script): ahí viven los modelos."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


WEB_DIR = os.path.join(resource_dir(), "web")
deblur.set_models_dir(os.path.join(app_dir(), "models"))
NATIVE_FLAG = b"<script>window.__NATIVE_APP__=true;</script></head>"
_api_ref = None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=WEB_DIR, **k)

    def log_message(self, *a):
        pass

    def _serve_index(self):
        with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
            html = f.read().replace(b"</head>", NATIVE_FLAG, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html)

    def _serve_disk_file(self, path):
        if not path or not os.path.isfile(path):
            self.send_error(404, "No disponible")
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self._serve_index()
        if u.path in ("/preview/input", "/preview/output") and _api_ref:
            try:
                i = int(q.get("i", ["0"])[0])
                item = _api_ref.items[i]
            except (ValueError, IndexError):
                return self.send_error(404)
            return self._serve_disk_file(item["src"] if u.path.endswith("input") else item.get("dst"))
        super().do_GET()


def _unique(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{base}_{n}{ext}"):
        n += 1
    return f"{base}_{n}{ext}"


class Api:
    def __init__(self):
        self.items = []          # {src, dst, status, info, error}
        self._cancel = False
        self._state = {"stage": "idle", "file": 0, "nfiles": 0, "done": 0, "total": 0, "error": None}
        self._dev = None

    def info(self):
        if self._dev is None:
            self._dev = deblur.device_options()
        return {"ok": True, **self._dev,
                "models": [{"key": k, "label": v["label"], "group": v["group"], "scale": v["scale"],
                            "available": deblur.is_available(k)} for k, v in deblur.MODELS.items()],
                "models_dir": deblur.models_dir()}

    def choose_files(self):
        import webview
        res = webview.windows[0].create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=True,
            file_types=("Imágenes (*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff)", "Todos los archivos (*.*)"))
        if not res:
            return {"ok": False, "cancelled": True}
        return self.set_files(list(res))

    def choose_folder(self):
        import webview
        res = webview.windows[0].create_file_dialog(webview.FOLDER_DIALOG)
        if not res:
            return {"ok": False, "cancelled": True}
        folder = res if isinstance(res, str) else res[0]
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))
        return self.set_files(files)

    def set_files(self, paths):
        paths = [p for p in paths if p.lower().endswith(IMG_EXTS) and os.path.isfile(p)]
        if not paths:
            return {"ok": False, "error": "No hay imágenes válidas."}
        self.items = [{"src": p, "dst": None, "status": "pending", "info": None, "error": None} for p in paths]
        from PIL import Image
        for it in self.items:
            try:
                with Image.open(it["src"]) as im:
                    it["size"] = list(im.size)
            except Exception:
                it["size"] = None
        self._state = {"stage": "idle", "file": 0, "nfiles": len(paths), "done": 0, "total": 0, "error": None}
        return {"ok": True, "items": self._items_view()}

    def _items_view(self):
        return [{"name": os.path.basename(i["src"]), "status": i["status"], "size": i.get("size"),
                 "info": i["info"], "error": i["error"], "dst": i["dst"]} for i in self.items]

    def start(self, model_key, device_id, scale):
        if self._state["stage"] == "running":
            return {"ok": False, "error": "Ya hay un proceso en curso."}
        if not self.items:
            return {"ok": False, "error": "Elige primero una imagen."}
        if model_key not in deblur.MODELS or not deblur.is_available(model_key):
            return {"ok": False, "error": "Falta el modelo en la carpeta models/."}
        self._cancel = False
        m = deblur.MODELS[model_key]
        suffix = {"deblur": "_nitida", "sr": "_x%d" % (scale or m["scale"]), "jpeg": "_limpia"}[m["group"]]
        for it in self.items:
            it.update(status="pending", info=None, error=None, dst=None)
        self._state = {"stage": "running", "file": 0, "nfiles": len(self.items), "done": 0, "total": 0, "error": None}

        def work():
            for idx, it in enumerate(self.items):
                if self._cancel:
                    break
                self._state.update(file=idx, done=0, total=0)
                it["status"] = "running"
                base, ext = os.path.splitext(it["src"])
                dst_ext = ext if ext.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
                dst = _unique(base + suffix + dst_ext)

                def prog(n, t):
                    self._state.update(done=n, total=t)
                try:
                    r = deblur.process_file(it["src"], dst, model_key,
                                            None if device_id is None or int(device_id) < 0 else int(device_id),
                                            progress=prog, cancel=lambda: self._cancel,
                                            scale_out=int(scale) if m["group"] == "sr" else None)
                    it.update(status="done", dst=dst, info=r)
                except InterruptedError:
                    it["status"] = "cancelled"
                    break
                except Exception as e:  # noqa: BLE001
                    it.update(status="error", error=str(e)[:300])
            self._state["stage"] = "cancelled" if self._cancel else "done"

        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    def cancel(self):
        self._cancel = True
        return {"ok": True}

    def status(self):
        return {"ok": True, **self._state, "items": self._items_view()}

    def reveal(self, i):
        try:
            p = self.items[int(i)]["dst"] or self.items[int(i)]["src"]
            subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
        except Exception:
            pass
        return {"ok": True}

    def open_models(self):
        try:
            os.startfile(deblur.models_dir())  # type: ignore[attr-defined]
        except Exception:
            pass
        return {"ok": True}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def selftest():
    """GhostDeblur.exe --selftest: comprueba el motor empaquetado y escribe selftest.txt junto al .exe."""
    import numpy as np
    lines = []
    try:
        opts = deblur.device_options()
        lines.append(f"gpus={opts}")
        arr = (np.random.rand(300, 300, 3) * 255).astype("uint8")
        for key in ("deblur_fast", "sr_fast"):
            if deblur.is_available(key):
                out, label = deblur.process_array(arr, key, opts["default"])
                lines.append(f"{key}: OK {out.shape} en {label}")
    except Exception as e:  # noqa: BLE001
        lines.append("ERROR " + repr(e))
    with open(os.path.join(app_dir(), "selftest.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines))


def main():
    global _api_ref
    if "--selftest" in sys.argv:
        return selftest()
    import webview
    api = Api()
    _api_ref = api
    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    webview.create_window("GhostDeblur", url=f"http://127.0.0.1:{port}/", js_api=api,
                          width=1180, height=860, min_size=(900, 640))
    webview.start()


if __name__ == "__main__":
    main()
