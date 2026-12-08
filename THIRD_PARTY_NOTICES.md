# Third-Party Notices

doc2Video's own code is licensed under the [MIT License](LICENSE) (the Fukuei Lab logo and name are excluded; see LICENSE).
This file lists the third-party software that the Windows installer bundles or that the app uses.
The full license texts of the bundled software are installed with the app as `THIRD_PARTY_LICENSES.txt`, and a
machine-readable list (CycloneDX SBOM, `doc2Video-sbom.cdx.json`) is attached to each release.

## Bundled default BGM (CC0 1.0)

`assets/bgm/Fukuei_BGM01.mp3` is a track made by Fukuei Lab and released under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). It is not third-party software; it is listed here so
the rights of every bundled file are in one place.

## Important: PyMuPDF (AGPL-3.0)

doc2Video reads PDF files with **PyMuPDF**, which is dual-licensed under the **GNU AGPL-3.0** and a commercial license from
Artifex. The installer bundles PyMuPDF. Distributing the installer therefore means distributing a program that includes
AGPL-3.0 software: the corresponding source code of doc2Video is available in this repository, and you may modify and
redistribute it under the terms of the AGPL-3.0 for the combined work. If you need to distribute a combined work without the
AGPL-3.0 obligations, obtain a commercial license from Artifex (https://pymupdf.readthedocs.io/) or replace the PDF reader.

## Other notes

- pystray (LGPL-3.0) is used unmodified as a separate Python package; you can replace it with another version.
- certifi (MPL-2.0) is used unmodified.
- llama-cpp-python bundles llama.cpp / ggml (MIT) and is built from the PyPI source in `packaging/build.ps1`.
- Python (PSF License) and the PyInstaller bootloader (GPL-2.0 with the PyInstaller bootloader exception) are included in the build.

## Not bundled (the user installs or downloads them)

| Software | License | Note |
| --- | --- | --- |
| FFmpeg | Depends on the build (LGPL-2.1+ or GPL); see the build you install | Installed by the user (for example `winget install Gyan.FFmpeg`); called as a separate program |
| VOICEVOX Nemo Engine | See the project (engine license); voices are free to use but the credit notation of VOICEVOX is required when you publish videos ([terms](https://voicevox.hiroshiba.jp/term/)) | Downloaded by the user; run as a separate program |
| Gemma 4 GGUF models (for example `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`) | See the model card on Hugging Face | Downloaded from Hugging Face when the user asks; not redistributed here |
| Microsoft Edge WebView2 Runtime | Microsoft license terms | Present on Windows 11; the app falls back to your default browser if it is missing |

## Bundled in the Windows installer (from the SBOM of the build)

| Component | Version | License |
| --- | --- | --- |
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| bottle | 0.13.5 | MIT |
| certifi | 2026.10.23 | MPL-2.0 |
| cffi | 2.1.1 | MIT-0 |
| charset-normalizer | 3.5.2 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| clr_loader | 0.3.1 | see license text |
| CPython | 3.12.10 | see license text |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| diskcache | 5.6.3 | Apache 2.0 |
| distro | 1.9.0 | Apache License, Version 2.0 |
| fastapi | 0.165.0 | MIT |
| flatbuffers | 25.12.19 | Apache 2.0 |
| fonttools | 4.68.0 | MIT |
| google-auth | 2.62.2 | Apache 2.0 |
| google-genai | 3.6.1 | Apache-2.0 |
| h11 | 0.16.0 | MIT |
| httpcore2 | 2.16.2 | BSD-3-Clause |
| httpx2 | 2.16.2 | BSD-3-Clause |
| idna | 3.20 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| llama.cpp / ggml | 0.3.36 | MIT |
| llama_cpp_python | 0.3.36 | MIT |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| networkx | 3.7 | BSD-3-Clause |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| onnxruntime | 1.32.0 | MIT License |
| opentelemetry-api | 1.45.2 | Apache-2.0 |
| pillow | 13.0.0 | MIT-CMU |
| protobuf | 7.36.2 | 3-Clause BSD License |
| proxy_tools | 0.1.0 | MIT |
| psutil | 7.2.2 | BSD-3-Clause |
| pyasn1 | 0.6.5 | BSD-2-Clause |
| pyasn1_modules | 0.4.2 | BSD |
| pycparser | 3.12 | BSD-3-Clause |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| PyInstaller bootloader | 6.22.3 | see license text |
| pymupdf | 2.1 | Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License |
| pymupdf4llm | 2.1 | see license text |
| pymupdf_layout | 2.1 | see license text |
| pystray | 0.19.5 | LGPLv3 |
| python-multipart | 0.0.34 | Apache-2.0 |
| pythonnet | 3.2.1 | MIT |
| pywebview | 6.2.1 | BSD 3-Clause License |
| PyYAML | 6.0.3 | MIT |
| requests | 2.34.2 | Apache-2.0 |
| six | 1.17.0 | MIT |
| sniffio | 1.3.1 | MIT OR Apache-2.0 |
| starlette | 1.10.0 | BSD-3-Clause |
| tabulate | 0.10.0 | MIT |
| tenacity | 9.1.4 | Apache 2.0 |
| truststore | 0.10.5 | MIT |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| urllib3 | 2.8.0 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| websockets | 17.4 | BSD-3-Clause |
