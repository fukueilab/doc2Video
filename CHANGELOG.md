# Changelog

All notable changes to doc2Video are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning 2.0.0](https://semver.org/) with pre-release tags (`-beta.N` / `-rc.N`).
（主な変更点を記録します。版は Semantic Versioning 2.0.0（`-beta.N` / `-rc.N` などのプレリリース表記を含む）に従います。）

## [Unreleased]

## [1.0.0-beta.3] - 2026-12-08

### Added
- A default BGM (`Fukuei_BGM01`, CC0 1.0) is bundled with the app and the installer. "Add BGM" now works without registering a file;
  the order is: this video's own BGM → the BGM registered in Settings → the default BGM. The switch still defaults to off.
  標準の BGM（福栄ラボ `Fukuei_BGM01`・CC0）をアプリとインストーラーに同梱した。BGM を登録しなくても「BGM を入れる」が使える
  （この動画だけの BGM → 設定に登録した BGM → 標準の BGM の順。スイッチの初期値はオフのまま）。

## [1.0.0-beta.2] - 2026-12-07

### Changed
- README: noted that the VOICEVOX Nemo Engine reads Japanese only, and that the app is tested only on Japanese Windows; added direct download links for the installer and `SHA256SUMS.txt`.
  README に、VOICEVOX Nemo Engine は日本語専用であること、日本語の Windows でのみ動作確認していることを追記し、インストーラーと `SHA256SUMS.txt` の直リンクを載せた。
- README: added links to the intro videos on YouTube (Japanese and English).
  README に、YouTube の紹介ビデオ（日本語版・英語版）へのリンクを追加した。
- Tests check that the README download links match the app version.
  README のダウンロードリンクの版がアプリの版と一致するかを検査するテストを追加した。

### Fixed
- Cancelling a job now also stops the FFmpeg child process when FFmpeg was started through a launcher (for example a Chocolatey shim).
  中止したとき、Chocolatey の shim など別のプログラム経由で起動した ffmpeg の本体も止めるようにした。

## [1.0.0-beta.1] - 2026-12-05

First public release. 初めての公開版です。

### Features / 機能
- Turn text, a script, or a PDF (also TXT / Markdown files) into a narrated, subtitled explainer video (MP4, 1920×1080, 30 fps).
  文章・台本・PDF（TXT / MD ファイルも可）から、ナレーションと字幕付きの解説動画（MP4）を作ります。
- Three reading modes: the AI writes the explanation, the script is read as is, or the AI rewrites the script. A review screen
  lets you edit each scene (narration, subtitles, slide card, pause lengths), insert images and videos, duplicate / reorder /
  delete scenes, search and replace, and choose BGM before the video is made.
  AI が解説を書く／台本をそのまま読む／台本を AI が書き直す、の 3 つの読み方。原稿の確認画面で、シーンごとの原稿・字幕・カード・間の長さの修正、
  画像・動画の挿入、複製・並べ替え・削除、検索と置換、BGM の選択ができます。
- Subtitle-first editing: the announcement text can follow the subtitle text. Audio is regenerated only for sentences whose
  announcement text, voice, speed or model changed.
  字幕表示用原稿を先に編集でき、アナウンス原稿を字幕に連動させられます。音声は、変わった文だけ作り直します。
- Cover (with your own illustration), table of contents, ending, BGM with fade-out, per-scene silence.
  表紙（自分のイラスト付き）・目次・エンディング・BGM（フェードアウト）・シーンごとの無音。
- AI connections chosen separately for script writing and speech synthesis: Google Cloud (Vertex AI), Google AI Studio, or on
  your PC (GGUF model such as Gemma 4 via llama-cpp-python; VOICEVOX Nemo Engine). Model download with SHA-256 check.
  AI の接続先を台本作成と音声合成で別々に選べます（Vertex AI / AI Studio / この PC の中：GGUF モデル・VOICEVOX Nemo Engine）。
  モデルは SHA-256 を確かめてダウンロードできます。
- Windows desktop app (own window with WebView2, tray icon, setup wizard, dark mode), per-user installer, settings backup
  and restore, history with search, cancel for running jobs.
  Windows のデスクトップアプリ（WebView2 の専用ウィンドウ・トレイ・セットアップウィザード・ダークモード）、ユーザー単位のインストーラー、
  設定のバックアップと復元、これまでの動画の一覧、実行中の処理の中止。

### Notes / 注意
- The installer is not code-signed yet; Windows SmartScreen or antivirus software may warn about it. See the README.
  インストーラーはまだコード署名がなく、SmartScreen やウイルス対策ソフトが警告することがあります。README を参照してください。
- The installer bundles PyMuPDF (AGPL-3.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
