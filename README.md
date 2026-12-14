# GhostDeblur

Quita el desenfoque de movimiento de tus fotos **en el navegador**, sin subir nada a ningún servidor. / Remove motion blur from your photos **in your browser**; nothing is uploaded.

**En vivo / Live:** https://unfantasmaenelsistema.github.io/GhostDeblur/

## Versión de escritorio (Windows)
Más calidad y velocidad con GPU (DirectML): NAFNet w64, Real-ESRGAN x4plus, SwinIR para bloques JPEG y proceso por carpetas. Descarga en [Releases](https://github.com/unfantasmaenelsistema/GhostDeblur/releases/latest); código y detalles en [`desktop/`](desktop/README.md).

## Cómo funciona
- Modelo **NAFNet-GoPro-width32** (Chen et al., *Simple Baselines for Image Restoration*, ECCV 2022, licencia MIT), exportado a ONNX (`_build/export.py`, diferencia máxima con PyTorch ≈ 4·10⁻⁴).
- Se ejecuta con **onnxruntime-web**: WebGPU si el navegador lo tiene, WASM si no.
- La foto se trocea en teselas de 256×256 con solape de 32 px y se recompone con mezcla lineal. Lado largo máximo: 4096 px.
- Prueba interna: una imagen sintética con desenfoque horizontal sube de 26,1 dB a 32,7 dB de PSNR.

## Modo pixelado / baja resolución
Segundo modelo: **Real-ESRGAN realesr-general-x4v3** (SRVGGNetCompact, BSD-3, ~5 MB), exportado con `_build/export_esrgan.py`. Amplía ×4 (o ×2 reduciendo el resultado) y se aplica por teselas de 128×128 (entrada máx. 1024 px de lado largo). El modelo se descarga solo si se elige este modo. Está entrenado con criterio perceptual: la imagen se ve más limpia, pero su PSNR frente al original puede ser inferior al de una ampliación bilineal.

## Límites
Un mosaico de censura (cara o matrícula pixelada a propósito) **no se puede recuperar**: la información se destruyó y cualquier modelo solo inventaría detalle.

Entrenado para desenfoque de movimiento (GoPro). No arregla fotos desenfocadas por mal enfoque ni inventa detalle.

## Reconstruir
```
python _build/build.py          # genera index.html (inserta el logo)
```
Para regenerar el modelo hay que descargar `NAFNet-GoPro-width32.pth` del repositorio oficial de NAFNet y ejecutar `python _build/export.py`.

## Licencias
Código: MIT. Modelo y arquitectura: MIT © megvii-model (`LICENSE-NAFNet`). Real-ESRGAN: BSD-3 © xinntao (`LICENSE-RealESRGAN`). onnxruntime-web: MIT © Microsoft.
