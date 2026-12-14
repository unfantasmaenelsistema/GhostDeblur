# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all
datas, binaries, hiddenimports = [("web", "web")], [], []
for pkg in ("webview", "pythonnet", "clr_loader", "onnxruntime"):
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hiddenimports += h
a = Analysis(["ghostdeblur.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["torch", "tensorflow", "matplotlib", "scipy", "pandas", "tkinter"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="GhostDeblur", console=False,
          icon="assets/ghostdeblur.ico", upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="GhostDeblur", upx=False)
