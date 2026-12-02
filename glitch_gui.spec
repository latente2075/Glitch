# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['glitch_gui.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    excludes=[
        'IPython',
        'jupyter',
        'notebook',
        'pytest',
        'sphinx',
        'numpy.tests',
        'PIL.tests',
    ],
    noarchive=False,
    optimize=2,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='glitch_gui',
    debug=False,
    strip=True,
    upx=True,
    console=False,
)
