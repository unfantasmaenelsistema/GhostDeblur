# GhostDeblur

Quita el desenfoque de movimiento de tus fotos **en el navegador**, sin subir nada a ningún servidor. / Remove motion blur from your photos **in your browser**; nothing is uploaded.

**En vivo / Live:** https://unfantasmaenelsistema.github.io/GhostDeblur/

## Cómo funciona
- Modelo **NAFNet-GoPro-width32** (Chen et al., *Simple Baselines for Image Restoration*, ECCV 2022, licencia MIT), exportado a ONNX (`_build/export.py`, diferencia máxima con PyTorch ≈ 4·10⁻⁴).
- Se ejecuta con **onnxruntime-web**: WebGPU si el navegador lo tiene, WASM si no.
- La foto se trocea en teselas de 256×256 con solape de 32 px y se recompone con mezcla lineal. Lado largo máximo: 4096 px.
- Prueba interna: una imagen sintética con desenfoque horizontal sube de 26,1 dB a 32,7 dB de PSNR.

## Límites
Entrenado para desenfoque de movimiento (GoPro). No arregla fotos desenfocadas por mal enfoque ni inventa detalle.

## Reconstruir
```
python _build/build.py          # genera index.html (inserta el logo)
```
Para regenerar el modelo hay que descargar `NAFNet-GoPro-width32.pth` del repositorio oficial de NAFNet y ejecutar `python _build/export.py`.

## Licencias
Código: MIT. Modelo y arquitectura: MIT © megvii-model (`LICENSE-NAFNet`). onnxruntime-web: MIT © Microsoft.
