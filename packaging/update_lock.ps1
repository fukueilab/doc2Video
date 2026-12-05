# インストーラーのビルドに使うパッケージを、バージョンとハッシュ付きで固定し直す（packaging\requirements-build.txt）。
# 依存を変えたとき（pyproject.toml・requirements-build.in）に実行し、差分を確かめてからコミットする。
# 使い方: powershell -ExecutionPolicy Bypass -File packaging\update_lock.ps1
#   必要なもの: uv（https://docs.astral.sh/uv/）。ビルド（build.ps1）は uv を使わず pip の --require-hashes で入れる。
# PowerShell 5.1 では外部コマンド（uv）が stderr に書くだけで "Stop" だと例外になるため Continue にし、終了コードで確かめる
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv が見つかりません。https://docs.astral.sh/uv/ からインストールしてください" }
uv pip compile pyproject.toml packaging\requirements-build.in --extra local --extra desktop `
    --generate-hashes --python-version 3.12 --python-platform x86_64-pc-windows-msvc `
    --no-header --annotation-style line -o packaging\requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "固定に失敗しました" }
Write-Host "packaging\requirements-build.txt を作り直しました。git diff で差分を確かめてからコミットしてください"
