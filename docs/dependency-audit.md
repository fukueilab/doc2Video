# 依存ライブラリの脆弱性の確認

インストーラーに入る依存（`packaging/requirements-build.txt` でハッシュ固定）を、定期的に `pip-audit` で検査し、
結果をここに記録する。

## 確かめ方
```powershell
powershell -ExecutionPolicy Bypass -File packaging\audit_deps.ps1
```
- 事前に `.venv/Scripts/python -m pip install -e .[dev]`（`pip-audit` が入る）。
- パッケージ名と版だけを PyPI の脆弱性 API に問い合わせる（ファイルや個人の情報は送らない）。
- 終了コードが 1 なら、新しく見つかった。下の表に追記し、次のどちらかにする。
  - 修正版がある → `pyproject.toml` / `packaging/requirements-build.in` の版を上げ、`packaging\update_lock.ps1` で固定し直す。
  - 修正版がない → doc2Video で実際に使っているかを確かめて表に記録し、使っていなければ `audit_deps.ps1` の
    `$Accepted` に ID を加える。使っていれば、回避の方法を決めてから配布する。
- 確かめる時期: インストーラーを配る前と、依存を更新したとき。

## 記録
| 確認日 | パッケージ | ID | 修正版 | 使っているか | 対応 |
|---|---|---|---|---|---|
| 2026-11-28 | diskcache 5.6.3（llama-cpp-python 0.3.36 が依存） | PYSEC-2026-2447 / CVE-2025-69872 / GHSA-w8v5-vhqr-4h9v | なし | 使っていない。llama-cpp-python は `llama_cache.py` で読み込むが、ディスクのキャッシュ（`LlamaDiskCache`）を使うのは `Llama.set_cache()` を呼んだときだけで、doc2Video は呼んでいない（`doc2video/ai/local_llm.py`）。脆弱性はキャッシュのフォルダに書き込める人が pickle 経由でコードを実行するもの | 除外リストに追加。修正版が出たら更新する |

2026-12-05 の検査対象は 77 パッケージ（pywebview 6.2.1・pythonnet 3.2.1・clr-loader・bottle・proxy-tools を追加）。上の 1 件のほかに既知の脆弱性はなし（pip-audit）。
