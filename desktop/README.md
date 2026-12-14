# GhostDeblur Desktop

Versión de escritorio (Windows) de GhostDeblur: más calidad y mucha más velocidad que la web.

**Descarga:** pestaña *Releases* del repositorio (`GhostDeblur-Desktop-win64.zip`, ~620 MB con los modelos). Descomprime y ejecuta `GhostDeblur.exe`.

- ONNX Runtime + **DirectML**: funciona con GPU NVIDIA, AMD o Intel sin instalar CUDA; también CPU (lento). Elige por defecto la NVIDIA si existe.
- 8 modelos: NAFNet w32/w64 (desenfoque de movimiento), Real-ESRGAN x4plus y general v3 (pixelado, ×2/×4), SwinIR JPEG calidades 10/20/30/40 (bloques JPEG).
- Lotes por carpeta; el resultado se guarda junto al original (`_nitida`, `_x4`/`_x2`, `_limpia`).
- Un mosaico de censura no se puede recuperar.

## Medidas (RTX 5070 Laptop)
NAFNet w64: 34,5 dB frente a 32,9 dB del w32 en la imagen de prueba. Foto de 12 MP: desenfoque 10 s, pixelado 1000×750→4000×3000 5,6 s, JPEG 111 s.

## Reconstruir
1. Descarga los pesos oficiales (NAFNet-GoPro width32/64, realesr-general-x4v3, RealESRGAN_x4plus, SwinIR colorCAR jpeg10-40) y ajusta la ruta `W` en `_build/export_all.py`.
2. `python _build/export_all.py naf esr swin` genera los `.onnx` en `models/`.
3. `py -3.12 -m venv .venv` + `pip install onnxruntime-directml numpy pillow pywebview pythonnet pyinstaller`.
4. `pyinstaller GhostDeblur.spec --noconfirm` y copia `models/` junto a `GhostDeblur.exe`.
`tests/devserver.py` expone la API real por HTTP para probar la interfaz en un navegador.

Licencias de los modelos: NAFNet MIT, Real-ESRGAN BSD-3, SwinIR Apache-2.0.
