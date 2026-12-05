# デスクトップに doc2Video の起動ショートカットを作る。
# 使い方: powershell -ExecutionPolicy Bypass -File scripts\install_shortcut.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Icon = Join-Path $Root "assets\doc2video.ico"
$Launcher = Join-Path $Root "scripts\launch.ps1"

if (-not (Test-Path $Icon)) {
    & (Join-Path $Root ".venv\Scripts\python.exe") (Join-Path $Root "scripts\make_icon.py")
}

$Desktop = [Environment]::GetFolderPath("Desktop")
$LinkPath = Join-Path $Desktop "doc2Video.lnk"

$Shell = New-Object -ComObject WScript.Shell
$Link = $Shell.CreateShortcut($LinkPath)
$Link.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$Link.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Launcher`""
$Link.WorkingDirectory = $Root
$Link.IconLocation = "$Icon,0"
$Link.Description = "doc2Video — 資料から解説動画を作る"
$Link.WindowStyle = 7  # 最小化（PowerShell の窓を目立たせない）
$Link.Save()

Write-Output "ショートカットを作成しました: $LinkPath"
