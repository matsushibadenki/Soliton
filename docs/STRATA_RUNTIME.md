# Side-by-side Strata runtimes on Apple Silicon

Use the `strata-runtime` command in the Soliton desktop executable to install a split-layout Strata archive in its own directory. The archive and expected SHA-256 come from the same trusted Soliton build. The distribution preflight records the checksum under `archives.strata.sha256` in the DMG's runtime JSON. Use the archive at `Soliton.app/Contents/Resources/strata.tar.gz` from that build.

Prepare or select a standard Gemma 3 1B GGUF model using the existing Soliton workflow. Each installed runtime gets its own copy of the engine and its source files. A bound configuration points to the existing GGUF.

```sh
soliton="/Applications/Soliton.app/Contents/MacOS/soliton"
store="$HOME/Library/Application Support/dev.soliton.desktop/strata-runtimes"
archive="/absolute/path/to/strata.tar.gz"
report="/absolute/path/to/Soliton_0.1.15_aarch64.dmg.runtime.json"
prepared="/absolute/path/to/strata-gemma3-1b.json"
bound="/absolute/path/to/strata-gemma3-new-runtime.json"

checksum=$(plutil -extract archives.strata.sha256 raw -o - "$report") &&
  installed=$("$soliton" strata-runtime install "$store" "$archive" "$checksum") &&
  slot=$(printf '%s\n' "$installed" | plutil -extract installationId raw -o - -) &&
  "$soliton" strata-runtime bind-gemma "$store" "$slot" "$prepared" "$bound"
```

Stop the engine. In **Preferences → Engine**, select **Strata** and set its directory and configuration to the `strataRoot` and `config` paths printed by `bind-gemma`. Keep using the installed Python environment. Start the engine. To roll back, stop the engine and reselect the previous directory and configuration. Use `strata-runtime status "$store"` to list the installations.

Installation verifies the archive before extraction and publishes the directory only after checking the split runtime and both bundled executables. Binding checks the installed tree against its receipt and writes a new configuration file. This workflow covers explicit selection for the standard Gemma 3 1B profile. Automatic migration of the Q2_0 configuration and independent installation of Python are separate milestones.

## 日本語

信頼できる同じDMGビルドの `strata.tar.gz` とランタイム検証JSONを指定し、上の手順で版ごとに導入します。標準のGemma 3 1B構成は、準備済みのGGUFを参照したまま新しい設定を作成できます。エンジンを停止し、環境設定で `strataRoot` と `config` を指定してから起動してください。復旧するときは、停止後に以前のディレクトリと設定を選び直します。

## 简体中文

使用同一可信 DMG 构建中的 `strata.tar.gz` 和运行时校验 JSON，按上方命令将不同版本分别安装。标准 Gemma 3 1B 配置可继续引用现有 GGUF。停止引擎后，在偏好设置中选择输出的 `strataRoot` 和 `config`，然后启动。回滚时停止引擎并重新选择之前的目录和配置。
