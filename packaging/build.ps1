# doc2Video の Windows インストーラーを作る（PyInstaller → Inno Setup 6）
# 使い方: powershell -ExecutionPolicy Bypass -File packaging\build.ps1 [-SkipInstaller]
#   必要なもの: Python 3.12（py ランチャーか PATH の python）、Inno Setup 6（https://jrsoftware.org/isinfo.php）
#   ビルド専用の仮想環境（build\venv。毎回作り直す）に、packaging\requirements-build.txt でバージョンとハッシュを固定した
#   パッケージだけを入れる（固定し直すときは packaging\update_lock.ps1）。
#   llama-cpp-python（CPU 版）と PyInstaller のブートローダーはソースからビルドする（Visual Studio Build Tools の C++ が必要。
#   llama-cpp-python は初回のみ 10〜20 分。build\wheels に置いてハッシュを照合して使い回す）。
#   できるもの: dist\doc2Video\（PyInstaller の onedir）、dist\installer\doc2Video-Setup-<版>.exe と
#   SHA256SUMS.txt・doc2Video-sbom.cdx.json・build-info.json
#   -FreshLlama: build\wheels のビルド済み llama-cpp-python を使わず、ハッシュで照合したソースから作り直す（配布用のビルドで使う）
param([switch]$SkipInstaller, [switch]$FreshLlama)

# PowerShell 5.1 では、外部コマンド（pip・PyInstaller）が stderr に書くだけで "Stop" だと例外になるため Continue にし、
# 各手順の成否は $LASTEXITCODE で確かめる
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
# 配布用のビルドは、コミットした状態から作る（build-info.json にコミットを記録するため）
$dirty = git status --porcelain --untracked-files=normal 2>$null
if ($dirty) { Write-Warning "コミットしていない変更があります。この状態のインストーラーは配布に使わないでください（build-info.json の git_dirty が true になります）" }
$Build = Join-Path $Root "build"
New-Item -ItemType Directory -Force $Build | Out-Null
$Utf8Bom = New-Object System.Text.UTF8Encoding($true)
# 英語版 Windows のコンソール（cp1252）でも Python の日本語出力で落ちないよう UTF-8 にする
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# 1. ビルド用の仮想環境（毎回作り直し、固定したもの以外が混ざらないようにする）
$Venv = Join-Path $Build "venv"
$Py = Join-Path $Venv "Scripts\python.exe"
if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
$created = $false
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -m venv $Venv 2>$null
    $created = ($LASTEXITCODE -eq 0) -and (Test-Path $Py)
}
if (-not $created) { python -m venv $Venv }
if (-not (Test-Path $Py)) { throw "ビルド用の仮想環境を作れませんでした" }
# 依存の固定（requirements-build.txt）は Python 3.12 向けなので、ほかの版の venv では止める
$pyVer = (& $Py -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
if ($pyVer -ne "3.12") { throw "ビルド用の仮想環境が Python $pyVer です。Python 3.12 を入れて py -3.12 で使えるようにしてください" }

# 2. 依存を入れる。すべて packaging\requirements-build.txt でバージョンとハッシュを固定し（--require-hashes）、
#    依存の自動解決はしない（--no-deps）。ソースからビルドするもの（llama-cpp-python・pyinstaller）は、
#    ビルドに使う道具も固定したものを使う（--no-build-isolation。分離した環境ではハッシュの照合ができないため）。
$Lock = Join-Path $Root "packaging\requirements-build.txt"
$Req = Join-Path $Build "req"
& $Py packaging\lock_tools.py split $Lock $Req
if ($LASTEXITCODE -ne 0) { throw "packaging\requirements-build.txt を読めませんでした" }
& $Py -m pip install --require-hashes --no-deps --no-cache-dir --quiet -r (Join-Path $Req "req-base.txt")
if ($LASTEXITCODE -ne 0) { throw "依存パッケージをインストールできませんでした（ハッシュが合わないものがある可能性があります）" }

# llama-cpp-python（CPU 版）。Gemma 4 には 0.3.25 以降が必要だが、ビルド済み wheel の配布（whl/cpu）は
# Windows・Python 3.12 向けが 0.3.19 までしかないため、PyPI のソース（ハッシュで照合）からビルドする
# （Visual Studio Build Tools の C++ が必要）。GGML_NATIVE=OFF: ビルドした PC の CPU 専用の命令（AVX-512 など）を使わず、
# AVX2 世代以降の PC で動くようにする。ビルドした wheel は build\wheels に置いて使い回し、そのときの設定とハッシュを
# llama-build.json に記録して、次回は照合してから使う（一致しなければビルドし直す）。
$Wheels = Join-Path $Build "wheels"
New-Item -ItemType Directory -Force $Wheels | Out-Null
$CmakeArgs = "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF"
$LlamaReq = (Get-Content (Join-Path $Req "req-llama.txt") -Raw).Trim()
$Stamp = Join-Path $Wheels "llama-build.json"
$LlamaWheel = $null
if ($FreshLlama) { Write-Host "-FreshLlama: llama-cpp-python をソースから作り直します" }
elseif (Test-Path $Stamp) {
    $s = Get-Content $Stamp -Raw -Encoding UTF8 | ConvertFrom-Json
    $w = Join-Path $Wheels $s.wheel
    if (($s.requirement -eq $LlamaReq) -and ($s.cmake_args -eq $CmakeArgs) -and (Test-Path $w) -and `
        ((Get-FileHash $w -Algorithm SHA256).Hash.ToLower() -eq $s.sha256)) {
        $LlamaWheel = $w
        Write-Host "ビルド済みの llama-cpp-python を使います（ハッシュ一致）: $($s.wheel)"
    } else {
        Write-Host "ビルド済みの llama-cpp-python が記録と一致しないため、ビルドし直します"
    }
}
if (-not $LlamaWheel) {
    Get-ChildItem $Wheels -Filter "llama_cpp_python-*.whl" -ErrorAction SilentlyContinue | Remove-Item -Force
    Write-Host "llama-cpp-python をソースからビルドします（10〜20 分かかります）"
    $env:CMAKE_ARGS = $CmakeArgs
    & $Py -m pip wheel --require-hashes --no-deps --no-build-isolation --no-cache-dir -w $Wheels -r (Join-Path $Req "req-llama.txt")
    $code = $LASTEXITCODE
    Remove-Item Env:CMAKE_ARGS
    if ($code -ne 0) { throw "llama-cpp-python をビルドできませんでした（Visual Studio Build Tools の C++ が必要です）" }
    $LlamaWheel = (Get-ChildItem $Wheels -Filter "llama_cpp_python-*.whl" | Select-Object -First 1).FullName
    $stampData = [ordered]@{
        requirement = $LlamaReq
        cmake_args = $CmakeArgs
        wheel = (Split-Path $LlamaWheel -Leaf)
        sha256 = (Get-FileHash $LlamaWheel -Algorithm SHA256).Hash.ToLower()
    }
    [IO.File]::WriteAllText($Stamp, ($stampData | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
}
& $Py -m pip install --no-deps --no-cache-dir --quiet $LlamaWheel
if ($LASTEXITCODE -ne 0) { throw "llama-cpp-python をインストールできませんでした" }

# PyInstaller はソースから入れ、ブートローダー（doc2Video.exe の起動部分）もここでビルドする。
# 配布されているビルド済みのブートローダーはマルウェアにも使われるため、ウイルス対策に誤検出されやすい。
$env:PYINSTALLER_COMPILE_BOOTLOADER = "1"
& $Py -m pip install --require-hashes --no-deps --no-build-isolation --no-cache-dir --no-binary pyinstaller `
    -r (Join-Path $Req "req-pyinstaller.txt")
$code = $LASTEXITCODE
Remove-Item Env:PYINSTALLER_COMPILE_BOOTLOADER
if ($code -ne 0) { throw "PyInstaller（ブートローダー）をビルドできませんでした（Visual Studio Build Tools の C++ が必要です）" }

# setuptools は wheel を作るときに build\lib を使い回すため、消したモジュールが残らないよう先に消す
foreach ($stale in @("lib", "bdist.win-amd64")) {
    $p = Join-Path $Build $stale
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}
# doc2video は（編集可能ではなく）通常のインストールにして、版の情報（dist-info）を同梱できるようにする
& $Py -m pip install --no-deps --no-build-isolation --no-cache-dir --quiet .
if ($LASTEXITCODE -ne 0) { throw "doc2video をインストールできませんでした" }
& $Py -m pip check
if ($LASTEXITCODE -ne 0) { throw "依存関係がそろっていません（packaging\update_lock.ps1 で固定し直してください）" }

# 2. 版（pyproject.toml の PEP 440 表記 → SemVer と数字だけの版）
$parts = (& $Py -m doc2video.version).Trim().Split(" ")
if ($LASTEXITCODE -ne 0 -or $parts.Count -ne 2) { throw "pyproject.toml の版を読めませんでした" }
$Version = $parts[0]
$NumVersion = $parts[1]
Write-Host "doc2Video $Version（$NumVersion）をビルドします"

# exe のプロパティに出すバージョン情報（数値欄はプレリリース表記を含められないので数字だけの版）
$nums = (($NumVersion.Split(".") + @("0", "0", "0", "0"))[0..3]) -join ", "
$versionInfo = @"
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($nums), prodvers=($nums), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('041104B0', [
      StringStruct('CompanyName', '福栄ラボ(Fukuei Lab)'),
      StringStruct('FileDescription', 'doc2Video'),
      StringStruct('FileVersion', '$Version'),
      StringStruct('InternalName', 'doc2Video'),
      StringStruct('OriginalFilename', 'doc2Video.exe'),
      StringStruct('ProductName', 'doc2Video'),
      StringStruct('ProductVersion', '$Version')])]),
    VarFileInfo([VarStruct('Translation', [1041, 1200])])
  ]
)
"@
$VersionFile = Join-Path $Build "version_info.txt"
[IO.File]::WriteAllText($VersionFile, $versionInfo, (New-Object System.Text.UTF8Encoding($false)))
$env:D2V_VERSION_FILE = $VersionFile

# 3. アイコン（無ければ作る）
if (-not (Test-Path "assets\doc2video.ico")) { & $Py scripts\make_icon.py }
# スプラッシュ画面の画像（無ければ作る）
if (-not (Test-Path "assets\splash.png")) { & $Py scripts\make_splash.py }

# 4. 同梱する OSS のライセンス全文
& $Py packaging\collect_licenses.py (Join-Path $Build "THIRD_PARTY_LICENSES.txt")
if ($LASTEXITCODE -ne 0) { throw "ライセンス一覧の作成に失敗しました" }

# 5. Inno Setup 用に、日本語の .txt を BOM 付き UTF-8 で build\ に写す（文字化けを防ぐ）
$text = Get-Content "packaging\after_install.txt" -Raw -Encoding UTF8
[IO.File]::WriteAllText((Join-Path $Build "after_install.txt"), $text, $Utf8Bom)
$text = Get-Content (Join-Path $Build "THIRD_PARTY_LICENSES.txt") -Raw -Encoding UTF8
[IO.File]::WriteAllText((Join-Path $Build "THIRD_PARTY_LICENSES.txt"), $text, $Utf8Bom)

# 6. PyInstaller（onedir・ウィンドウなし）
& $Py -m PyInstaller packaging\doc2video.spec --noconfirm --clean --distpath dist --workpath (Join-Path $Build "pyinstaller")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller に失敗しました" }

if ($SkipInstaller) { Write-Host "dist\doc2Video を作りました（インストーラーは省略）"; exit 0 }

# 7. Inno Setup
$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { $iscc = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source }
if (-not $iscc) { throw "Inno Setup 6（ISCC.exe）が見つかりません。https://jrsoftware.org/isinfo.php からインストールしてください" }
$isccOut = & $iscc "/DAppVersion=$Version" "/DAppNumVersion=$NumVersion" packaging\installer.iss 2>&1
$code = $LASTEXITCODE
$isccOut | ForEach-Object { "$_" } | Out-File -Encoding utf8 (Join-Path $Build "iscc.log")
if ($code -ne 0) { throw "Inno Setup に失敗しました（build\iscc.log を確認してください）" }
$innoVersion = ([regex]::Match(($isccOut -join "`n"), "Compiler engine version: Inno Setup ([0-9.]+)")).Groups[1].Value
$Installer = Join-Path $Root "dist\installer\doc2Video-Setup-$Version.exe"
Write-Host "$Installer を作りました（Inno Setup $innoVersion）"

# 8. 配布物の記録（SHA256SUMS.txt・SBOM・build-info.json）。受け取る側が Get-FileHash で照合できるようにする
& $Py packaging\make_release_info.py --installer $Installer --out (Join-Path $Root "dist\installer") `
    --version $Version --inno-version $innoVersion --lock $Lock --llama-wheel $LlamaWheel
if ($LASTEXITCODE -ne 0) { throw "配布物の記録を作れませんでした" }
Write-Host "配る前に: 複数のウイルス対策で検査し、結果を記録してください（README の「配布の手順」）"
