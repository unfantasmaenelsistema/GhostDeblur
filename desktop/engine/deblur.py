"""Motor de GhostDeblur Desktop: ONNX Runtime + DirectML (cualquier GPU de Windows).

Todos los modelos se exportaron con tamaño de tesela fijo; la imagen se trocea con
solape y se recompone con una ventana lineal. No necesita CUDA ni PyTorch.
"""
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

# key -> datos del modelo. tile = lado de entrada fijo, over = solape de entrada
MODELS = {
    "deblur_hq": {"label": "Desenfoque de movimiento · máxima calidad (NAFNet w64)",
                  "file": "nafnet_gopro_w64_t512.onnx", "tile": 512, "over": 48, "scale": 1, "group": "deblur"},
    "deblur_fast": {"label": "Desenfoque de movimiento · rápido (NAFNet w32)",
                    "file": "nafnet_gopro_w32_t512.onnx", "tile": 512, "over": 48, "scale": 1, "group": "deblur"},
    "sr_photo": {"label": "Pixelado / baja resolución · fotos (Real-ESRGAN x4plus)",
                 "file": "realesrgan_x4plus_t256.onnx", "tile": 256, "over": 24, "scale": 4, "group": "sr"},
    "sr_fast": {"label": "Pixelado / baja resolución · rápido (Real-ESRGAN general v3)",
                "file": "realesr_general_x4v3_t256.onnx", "tile": 256, "over": 24, "scale": 4, "group": "sr"},
    "jpeg10": {"label": "Bloques JPEG · compresión fuerte (calidad ~10)",
               "file": "swinir_jpeg10_t126.onnx", "tile": 126, "over": 14, "scale": 1, "group": "jpeg"},
    "jpeg20": {"label": "Bloques JPEG · compresión alta (calidad ~20)",
               "file": "swinir_jpeg20_t126.onnx", "tile": 126, "over": 14, "scale": 1, "group": "jpeg"},
    "jpeg30": {"label": "Bloques JPEG · compresión media (calidad ~30)",
               "file": "swinir_jpeg30_t126.onnx", "tile": 126, "over": 14, "scale": 1, "group": "jpeg"},
    "jpeg40": {"label": "Bloques JPEG · compresión suave (calidad ~40)",
               "file": "swinir_jpeg40_t126.onnx", "tile": 126, "over": 14, "scale": 1, "group": "jpeg"},
}

_models_dir = None


def set_models_dir(path):
    global _models_dir
    _models_dir = path


def models_dir():
    return _models_dir


def model_path(key):
    return os.path.join(_models_dir, MODELS[key]["file"])


def is_available(key):
    return os.path.isfile(model_path(key))


# ── GPU ─────────────────────────────────────────────────────────────
def list_gpus():
    """Adaptadores de vídeo en el orden de DXGI (= device_id de DirectML)."""
    names = []
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"],
            capture_output=True, text=True, timeout=15, creationflags=flags).stdout
        names = [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        pass
    return names


def pick_default_gpu(names):
    """Prefiere NVIDIA, luego una AMD/Intel dedicada; nunca el adaptador básico."""
    ranked = []
    for i, n in enumerate(names):
        u = n.upper()
        if "BASIC" in u or "REMOTE" in u or "VIRTUAL" in u:
            continue
        score = 3 if "NVIDIA" in u else 2 if ("RADEON RX" in u or "ARC" in u) else 1
        ranked.append((score, i))
    return max(ranked)[1] if ranked else 0


def device_options():
    names = list_gpus()
    return {"gpus": [{"id": i, "name": n} for i, n in enumerate(names)],
            "default": pick_default_gpu(names)}


# ── Sesiones ─────────────────────────────────────────────────────────
_sessions = {}


def get_session(key, device_id):
    import onnxruntime as ort
    k = (key, device_id)
    if k in _sessions:
        return _sessions[k]
    path = model_path(key)
    if device_id is None or device_id < 0:
        providers = ["CPUExecutionProvider"]
        label = "CPU"
    else:
        providers = [("DmlExecutionProvider", {"device_id": int(device_id)}), "CPUExecutionProvider"]
        label = f"GPU {device_id}"
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if device_id is not None and device_id >= 0:
        so.enable_mem_pattern = False  # requisito de DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(path, so, providers=providers)
    _sessions[k] = (sess, label)
    return _sessions[k]


# ── Teselado ─────────────────────────────────────────────────────────
def _mirror_idx(start, n, size):
    idx = np.arange(start, start + n)
    if size == 1:
        return np.zeros(n, dtype=int)
    p = 2 * size - 2
    idx = np.mod(idx, p)
    return np.where(idx < size, idx, p - idx)


def _win(n, over):
    d = np.minimum(np.arange(n), n - 1 - np.arange(n))
    return np.minimum(1.0, (d + 1) / float(over)).astype(np.float32)


def process_array(arr, key, device_id, progress=None, cancel=None, scale_out=None):
    """arr: uint8 HxWx3. Devuelve uint8 (H*s)x(W*s)x3."""
    m = MODELS[key]
    T, over, S = m["tile"], m["over"], m["scale"]
    sess, label = get_session(key, device_id)
    in_name = sess.get_inputs()[0].name
    H, W = arr.shape[:2]
    src = arr.astype(np.float32) / 255.0
    stride = T - over
    xs, ys = [], []
    x = 0
    while True:
        xs.append(x)
        if x + T >= W:
            break
        x += stride
    y = 0
    while True:
        ys.append(y)
        if y + T >= H:
            break
        y += stride
    OH, OW, TO = H * S, W * S, T * S
    acc = np.zeros((OH, OW, 3), np.float32)
    wsum = np.zeros((OH, OW), np.float32)
    w1 = _win(TO, over * S)
    w2 = np.outer(w1, w1)
    total = len(xs) * len(ys)
    n = 0
    for y0 in ys:
        iy = _mirror_idx(y0, T, H)
        for x0 in xs:
            if cancel and cancel():
                raise InterruptedError("cancelado")
            ix = _mirror_idx(x0, T, W)
            tile = src[iy][:, ix]                                   # T,T,3
            inp = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])
            out = sess.run(None, {in_name: inp})[0][0].transpose(1, 2, 0)  # TO,TO,3
            Y0, X0 = y0 * S, x0 * S
            h = min(TO, OH - Y0)
            w = min(TO, OW - X0)
            ww = w2[:h, :w]
            acc[Y0:Y0 + h, X0:X0 + w] += out[:h, :w] * ww[..., None]
            wsum[Y0:Y0 + h, X0:X0 + w] += ww
            n += 1
            if progress:
                progress(n, total)
    res = acc / wsum[..., None]
    res = (np.clip(res, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if scale_out and S == 4 and scale_out != 4:
        im = Image.fromarray(res).resize((W * scale_out, H * scale_out), Image.LANCZOS)
        res = np.asarray(im)
    return res, label


def process_file(src_path, dst_path, key, device_id, progress=None, cancel=None, scale_out=None, max_side=None):
    im = Image.open(src_path)
    fmt = (im.format or "PNG").upper()
    exif = im.info.get("exif")
    icc = im.info.get("icc_profile")
    im = im.convert("RGB")
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    t0 = time.time()
    out, label = process_array(np.asarray(im), key, device_id, progress, cancel, scale_out)
    img = Image.fromarray(out)
    ext = os.path.splitext(dst_path)[1].lower()
    kw = {}
    if ext in (".jpg", ".jpeg"):
        kw = {"quality": 95, "subsampling": 0, "optimize": True}
        if exif:
            kw["exif"] = exif
    elif ext == ".webp":
        kw = {"quality": 95}
    if icc and ext in (".jpg", ".jpeg", ".png"):
        kw["icc_profile"] = icc
    img.save(dst_path, **kw)
    return {"seconds": time.time() - t0, "device": label, "size": img.size, "src_format": fmt}
