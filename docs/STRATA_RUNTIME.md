# Side-by-side Strata runtimes on Apple Silicon

On first launch, the DMG build installs bundled Python and publishes the bundled Strata runtime under `strata-runtimes/<revision>-<id>` in Soliton's application data directory. Subsequent launches reuse an installation whose archive digest and original files match. Prepared model data is shared across versions in `Strata-data`.

Soliton migrates a selected, supported Metal Q2_0 text profile from the former managed `Strata-metal-v1` or `Strata-metal-v2` layout. It saves the replacement under `strata-profiles` and keeps the prepared pack, shards, tokenizer and working directory. If those assets are unavailable, the app keeps the saved selection. You can find the selected configuration in **Preferences → Engine**.

## Install another release

Use the `strata-runtime` command with a split-layout archive from a trusted Soliton build. Use the archive at `Soliton.app/Contents/Resources/strata.tar.gz` and its SHA-256 under `archives.strata.sha256` in the same DMG's distribution preflight JSON.

```sh
soliton="/Applications/Soliton.app/Contents/MacOS/soliton"
store="$HOME/Library/Application Support/dev.soliton.desktop/strata-runtimes"
archive="/absolute/path/to/strata.tar.gz"
report="/absolute/path/to/Soliton_0.1.15_aarch64.dmg.runtime.json"
checksum=$(plutil -extract archives.strata.sha256 raw -o - "$report") &&
  installed=$("$soliton" strata-runtime install "$store" "$archive" "$checksum") &&
  slot=$(printf '%s\n' "$installed" | plutil -extract installationId raw -o - -)
```

## Switch or roll back

Stop the engine. Bind the current prepared Q2_0 configuration to the installed version and write it to a new path.

```sh
prepared="/absolute/path/to/current-strata-q2_0.json"
bound="/absolute/path/to/strata-q2_0-rollback.json"
"$soliton" strata-runtime bind-q2 "$store" "$slot" "$prepared" "$bound"
```

For the standard Gemma 3 1B profile, use `bind-gemma` with its prepared configuration and a new destination. Binding validates the archived runtime files and reuses the existing model.

In **Preferences → Engine**, select **Strata** and enter the `strataRoot` and `config` paths printed by the bind command. Keep your installed Python environment, then start the engine. The app saves the selected version across restarts. Switch back by restoring the previous paths while the engine is stopped. Use `strata-runtime status "$store"` to list installed versions.

## 日本語

DMGの初回起動で、同梱Strataが版別ディレクトリに展開されます。従来の管理下にある標準Q2_0テキスト設定を選択している場合は、準備済みモデルをそのまま参照する新しい設定へ移行します。旧版に戻すには、信頼できる旧DMGのアーカイブを追加し、エンジンを停止して、現在のQ2_0設定を `bind-q2` で旧版に紐づけます。環境設定で出力された `strataRoot` と `config` を選び、起動してください。標準Gemma 3 1Bの場合は `bind-gemma` を使います。

## 简体中文

首次启动 DMG 版时，内置 Strata 会安装到对应版本的目录。若当前选用旧版管理的标准 Q2_0 文本配置，应用会生成新配置并复用已有模型。回滚时，安装来自可信旧 DMG 的归档，停止引擎，用 `bind-q2` 为现有配置绑定旧版本，再在偏好设置中选用命令输出的 `strataRoot` 和 `config`。标准 Gemma 3 1B 配置使用 `bind-gemma`。
