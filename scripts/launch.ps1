# doc2Video を起動してブラウザで開く（デスクトップのショートカットから呼ばれる）。
# サーバーがすでに動いていればブラウザを開くだけ。動いていなければ最小化したウィンドウでサーバーを起動する。
# 動いているサーバーが古いコードのまま（起動後にプログラムが更新された）なら、生成中でない限り起動し直す。
# サーバーを止めるときは、タスクバーの「doc2Video サーバー」ウィンドウを閉じる。

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Port = 8000
# localhost は IPv6（::1）が先に試されて待たされることがあるため、127.0.0.1 を使う
$Url = "http://127.0.0.1:$Port"
$Python = Join-Path $Root ".venv\Scripts\python.exe"

Add-Type -AssemblyName System.Windows.Forms

function Show-Error([string]$Message) {
    [System.Windows.Forms.MessageBox]::Show($Message, "doc2Video", "OK", "Error") | Out-Null
}

function Get-Health {
    try {
        return Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
    } catch {
        return $null
    }
}

function Test-Server { return $null -ne (Get-Health) }

# プログラム（doc2video 以下と pyproject.toml）の最終更新時刻（UNIX 時刻）
function Get-CodeTime {
    $files = @(Get-ChildItem -Path (Join-Path $Root "doc2video") -Recurse -File -Include *.py, *.html, *.js, *.css)
    $files += Get-Item (Join-Path $Root "pyproject.toml")
    $newest = ($files | Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum
    return ([DateTimeOffset]$newest).ToUnixTimeSeconds()
}

# ポートで待ち受けている doc2Video のサーバーを止める（別のアプリは止めない）
function Stop-OldServer {
    $pids = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($procId in $pids) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$procId"
        if ($proc -and $proc.CommandLine -like "*doc2video.app:app*") {
            Stop-Process -Id $procId -Force
        } else {
            return $false
        }
    }
    $deadline = (Get-Date).AddSeconds(15)
    while (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        if ((Get-Date) -gt $deadline) { return $false }
        Start-Sleep -Milliseconds 300
    }
    return $true
}

$health = Get-Health
if ($health) {
    # started_at がない（このしくみより前の版）か、起動後にプログラムが更新されていれば古いサーバー
    $stale = (-not $health.started_at) -or ((Get-CodeTime) -gt [double]$health.started_at)
    if ($stale) {
        if ($health.busy) {
            [System.Windows.Forms.MessageBox]::Show("doc2Video のプログラムが更新されていますが、動画の生成中のため今のサーバーのまま開きます。生成が終わってから、もう一度アイコンから起動すると新しい版になります。", "doc2Video", "OK", "Information") | Out-Null
        } elseif (Stop-OldServer) {
            $health = $null
        } else {
            Show-Error "古い doc2Video のサーバーを止められませんでした。タスクバーの「doc2Video サーバー」ウィンドウを閉じてから、もう一度起動してください。"
            exit 1
        }
    }
}

if (-not $health) {
    if (-not (Test-Path $Python)) {
        Show-Error "Python の仮想環境が見つかりません。`n$Root で次を実行してください:`n`npy -3.12 -m venv .venv`n.venv\Scripts\python -m pip install -e .[dev]"
        exit 1
    }
    $listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($listening) {
        Show-Error "ポート $Port は別のアプリが使っています。そのアプリを終了してから、もう一度起動してください。"
        exit 1
    }
    $cmd = "title doc2Video サーバー（このウィンドウを閉じると停止します） && `"$Python`" -m uvicorn doc2video.app:app --host 127.0.0.1 --port $Port"
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $cmd -WorkingDirectory $Root -WindowStyle Minimized

    $deadline = (Get-Date).AddSeconds(40)
    while (-not (Test-Server)) {
        if ((Get-Date) -gt $deadline) {
            Show-Error "サーバーが起動しませんでした。タスクバーの「doc2Video サーバー」ウィンドウでエラー内容を確認してください。"
            exit 1
        }
        Start-Sleep -Milliseconds 500
    }
}

# 以前の画面がブラウザのキャッシュに残っていても使われないよう、開くたびに違う URL にする
Start-Process "$Url/?v=$([DateTimeOffset]::Now.ToUnixTimeSeconds())"
