# -*- mode: python ; coding: utf-8 -*-
# doc2Video の PyInstaller spec（onedir・ウィンドウなし）。packaging\build.ps1 から実行する。
# 入口は packaging\launcher.py（doc2video.desktop.main を呼ぶだけ）。
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 - PyInstaller が定義する
# build.ps1 がアプリの版を入れたバージョン情報を build\ に作って渡す（無ければ付けない）
VERSION_FILE = os.environ.get("D2V_VERSION_FILE") or None

datas = [
    (str(ROOT / "doc2video" / "static"), "doc2video/static"),
    (str(ROOT / "assets" / "doc2video.png"), "assets"),
    (str(ROOT / "assets" / "doc2video.ico"), "assets"),
    (str(ROOT / "assets" / "fukuei-logo-128.png"), "assets"),
    (str(ROOT / "assets" / "bgm" / "Fukuei_BGM01.mp3"), "assets/bgm"),  # 標準の BGM（CC0）
]
# Splash の Tcl/Tk は PyInstaller が別に入れるので、tkinter（モジュール）は下の excludes のまま外しておく
binaries = []
hiddenimports = collect_submodules("doc2video") + collect_submodules("pystray") + [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

# 専用ウィンドウ（pywebview の WebView2）: webview/lib の DLL、pythonnet の Python.Runtime.dll、clr_loader の ClrLoader.dll を
# データとして入れる。使わない描画方式（Qt・GTK・Cocoa・CEF・Android）は入れない
_WEBVIEW_SKIP = ("webview.platforms.qt", "webview.platforms.gtk", "webview.platforms.cocoa",
                 "webview.platforms.cef", "webview.platforms.android", "webview.platforms.mshtml")
for package in ("webview", "pythonnet", "clr_loader"):
    d, b, h = collect_all(package, filter_submodules=lambda name: not name.startswith(_WEBVIEW_SKIP))
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += ["clr", "proxy_tools", "bottle"]

# llama-cpp-python は共有ライブラリ（llama.dll・ggml*.dll）を同梱する必要がある。
# 使わない OpenAI 互換サーバー（llama_cpp.server）は入れない（同梱物を減らし、誤検出されにくくする）
for package in ("llama_cpp",):
    d, b, h = collect_all(package, filter_submodules=lambda name: not name.startswith("llama_cpp.server"))
    datas += d
    binaries += b
    hiddenimports += h

# importlib.metadata で自分の版を調べるパッケージ（doc2video の /api/health の version など）
for dist in ("doc2video", "pywebview", "pythonnet", "clr_loader", "google-genai", "google-auth", "fastapi", "uvicorn", "pydantic", "pymupdf"):
    try:
        datas += copy_metadata(dist)
    except Exception:  # noqa: BLE001 - 入っていないものは飛ばす
        pass

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    # ビルド環境に入っていても同梱しない（本体を軽く保つ）
    excludes=["tkinter", "pytest", "ruff", "matplotlib", "pandas", "IPython", "PyQt5", "PyQt6", "PySide6",
              "torch", "scipy", "cv2",
              # ビルドの道具（実行時には使わない）
              "setuptools", "pkg_resources", "distutils", "pip", "wheel", "llama_cpp.server",
              # cffi（clr_loader の依存）の C 拡張を作る側の部品。distutils / setuptools を読み込むため入れない
              "cffi.setuptools_ext", "cffi.recompiler", "cffi.ffiplatform", "cffi.verifier", "cffi.vengine_cpy",
              "cffi.vengine_gen", "cffi._shimmed_dist_utils", "cffi.pkgconfig"],
    noarchive=False,
)
# 実行時に使わないものを外す: PyMuPDF の C 言語の開発用ヘッダー（mupdf-devel）と、
# collect_all がデータとして入れる llama_cpp.server のソース
_UNUSED = ("pymupdf/mupdf-devel/", "llama_cpp/server/")
a.datas = [entry for entry in a.datas if not any(u in entry[0].replace("\\", "/") for u in _UNUSED)]
pyz = PYZ(a.pure)  # noqa: F821

# スプラッシュ画面: exe を起動した直後に「doc2Video を起動中…」を出し、ウィンドウの画面が読み込まれた時点で閉じる
# （doc2video.desktop.splash_update / splash_close）。段階の文言は画像の下の方に重ねて出す
splash = Splash(  # noqa: F821
    str(ROOT / "assets" / "splash.png"),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(40, 262),
    text_size=10,
    text_color="#cbd5e1",
    text_default="準備しています…",
    minify_script=True,
    always_on_top=True,
)

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    splash,
    [],
    exclude_binaries=True,
    name="doc2Video",
    console=False,
    icon=str(ROOT / "assets" / "doc2video.ico"),
    version=VERSION_FILE,
)

coll = COLLECT(  # noqa: F821
    exe,
    splash.binaries,
    a.binaries,
    a.datas,
    name="doc2Video",
)
