# 依存ライブラリの既知の脆弱性を確かめる。
# インストーラーに入る依存（packaging\requirements-build.txt でハッシュ固定）を pip-audit で検査する。
# 検査ではパッケージ名と版だけを PyPI の脆弱性 API（OSV 由来）に問い合わせる。ファイルや個人の情報は送らない。
#
# 使い方: powershell -ExecutionPolicy Bypass -File packaging\audit_deps.ps1
#   事前に開発用の仮想環境に pip-audit を入れておく（.venv/Scripts/python -m pip install -e .[dev]）。
#   見つかったら docs\dependency-audit.md に、使っているかどうかと対応を記録する。
#   終了コード: 0 = 見つからない / 1 = 見つかった（または検査に失敗した）
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Lock = Join-Path $Root "packaging\requirements-build.txt"

if (-not (Test-Path $Python)) {
    Write-Error "開発用の仮想環境（.venv）が見つかりません。README の「セットアップと起動」を先に行ってください。"
}

# 調べて「使っていない」と記録したもの（docs\dependency-audit.md）。修正版が出たら依存を更新し、ここから外す
$Accepted = @(
    "PYSEC-2026-2447"  # diskcache 5.6.3（CVE-2025-69872）: llama-cpp-python の LlamaDiskCache を使っていない
)

Write-Host "依存の脆弱性を確かめます: $Lock"
Write-Host ("記録済みで除外するもの: " + ($Accepted -join ", "))
$ignore = $Accepted | ForEach-Object { "--ignore-vuln"; $_ }
& $Python -m pip_audit -r $Lock --require-hashes --disable-pip --progress-spinner off --desc on @ignore
$code = $LASTEXITCODE
if ($code -eq 0) {
    Write-Host "既知の脆弱性は見つかりませんでした。"
} else {
    Write-Host "脆弱性が見つかったか、検査に失敗しました。docs\dependency-audit.md に結果と対応を記録してください。"
}
exit $code
