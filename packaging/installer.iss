; doc2Video のインストーラー（Inno Setup 6）。
; packaging\build.ps1 から /DAppVersion=x.y.z[-alpha.N] /DAppNumVersion=x.y.z を付けて実行する。
; ユーザー単位でインストールする（管理者権限は不要）。データ（%LOCALAPPDATA%\doc2Video）はアンインストールしても残す。

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
; ファイルのプロパティの数値欄はプレリリース表記を含められないため、数字だけの版を別に受け取る
#ifndef AppNumVersion
  #define AppNumVersion "0.0.0"
#endif
#define AppName "doc2Video"
#define AppExe "doc2Video.exe"
#define Root ".."

[Setup]
AppId={{3E7B2C91-5D4A-4F8E-A1C6-9B0D2E7F4A15}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
VersionInfoVersion={#AppNumVersion}
VersionInfoTextVersion={#AppVersion}
VersionInfoProductTextVersion={#AppVersion}
AppPublisher=福栄ラボ(Fukuei Lab)
AppPublisherURL=https://www.8asue.com/fukuei/
AppSupportURL=https://www.8asue.com/fukuei/
AppCopyright=Copyright (c) 2026 福栄ラボ(Fukuei Lab)
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; 日本語を含む .txt は BOM 付き UTF-8 でないと文字化けするため、build.ps1 が BOM 付きの写しを build\ に作る
InfoAfterFile={#Root}\build\after_install.txt
OutputDir={#Root}\dist\installer
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
SetupIconFile={#Root}\assets\doc2video.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; ウィザードの画像（BMP。倍率違いを併記して、高 DPI でもぼけないようにする）。ロゴは scripts\make_logo_assets.py で作る
WizardImageFile={#Root}\assets\installer-wizard-164x314.bmp,{#Root}\assets\installer-wizard-328x628.bmp
WizardSmallImageFile={#Root}\assets\installer-small-55.bmp,{#Root}\assets\installer-small-110.bmp
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; 起動中の doc2Video があれば、更新・アンインストールの前に閉じるよう案内する
CloseApplications=yes
ShowLanguageDialog=no

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Root}\dist\doc2Video\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Root}\build\THIRD_PARTY_LICENSES.txt"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; 更新時に、前の版の古いライブラリが残らないようにする（データフォルダーは別の場所なので消えない）
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; インストール先に残ったキャッシュだけを消す。データ（%LOCALAPPDATA%\doc2Video）には触れない
Type: filesandordirs; Name: "{app}\_internal"
