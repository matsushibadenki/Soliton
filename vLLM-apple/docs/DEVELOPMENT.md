# Development and CI

## Numeric format reference conversion

`numeric_formats.py`はNVFP4の連続packed payload・16要素block・low-nibble-first・非負E4M3FN scaleを
参照実装する。最大65,536要素で、全modelの展開やnative kernel実行には使用しない。
INT8 payloadはE2M1値の2倍を格納し、target descriptorに0.5倍率を記録して元scaleを保持する。
負のzeroは整数zeroへ統一される。未対応layout、scale異常、payload不足、非zero paddingは拒否する。
plan IDは変換条件のidentityでありtensor内容のdigestではない。別途source/target digestでplan、
payload、block scale、global scaleを結合する。出力構築時にtarget digestを検証し、`verify_source()`は
元入力から参照変換を再計算して取り違えを検出する。署名や信頼できる出自の証明ではない。
負のzeroを含む元payloadはsource digestで区別する。高速consumerは後続実装。

`ConversionRegistry`は最大256件のimmutableなplanning adapterを明示登録する。
`ConversionAdapter`のsource/target templateはelements=1とし、計画時に要素数を引き継ぐ。
要素数以外のdescriptorは完全一致が必要で、未対応routeや曖昧な候補は拒否する。
複数候補は`target`または`adapter_id`で選択する。`register()`は新しいregistryを返し、
既存registryは変更しない。既定registryにはNVFP4→scaled INT8のCPU参照routeのみを登録する。
adapter登録は実行許可や性能認定ではなく、動的plugin importや暗黙fallbackも行わない。

`TensorGeometry`はC-orderの論理shape（1〜8次元、最大65,536要素）と非負のscale軸、
block sizeを明示する。scale shapeは指定軸をceil(axis length / block size)へ置換した
C-order配置で、blockは各軸境界で再開始する。`scale_index()`でflat要素位置から参照scaleを得る。
`plan_tensor()`は要素数・block sizeを照合し、shapeと軸を含む別の`TensorConversionPlan` IDを作る。
既存の1D format plan IDと呼び出し方は変更しない。`decode_nvfp4()`と`convert_nvfp4_to_int8()`に
`geometry=`を明示すると、単一軸block scaleを使う多次元CPU参照変換を実行する。
payloadはC-orderの全要素を連続してnibble packingし、行ごとのpaddingは持たない。
戻り値の`reference_values()`はC-orderのflat tupleで、shapeは`geometry`に保持する。
source/target digestはgeometry-bound plan IDを含み、`verify_source()`にも同じgeometry指定が必要。
計画の登録だけでは実行を許可せず、組み込みNVFP4 routeを照合する。
`Qwen4MLXCorrectnessConverter.convert_scaled_int8()`はtarget digestを再検証し、CPUでF32へ
復元して既存MLX correctness converterへ渡す。shapeを保持し、F32範囲外は拒否する。
予約検査は明示的numeric bufferの分で、Python objectやRSSのhard ceiling保証ではない。
F32化には丸めがあり、INT8 native演算を有効化するものではない。
strides、swizzle、2軸block scale、tile streamingは未実装。

実機テストは通常CIではskipし、MLX/NumPy入りの既存環境で明示実行する。

```bash
VLLM_APPLE_TEST_MLX_NUMERIC=1 .venv-mlx-gen/bin/python -m unittest tests.test_numeric_mlx_device -q
```

2026-09-12にMLX 0.31.2で762ケース（2軸配置×127 scale設定×3出力dtype）の
独立scalar期待値とのdigest一致を確認した。34要素・global scale=1のexactな値を使うため、
一般の丸め誤差や性能の認定ではない。encoded zeroの符号消失と、負の非zero値にzero scaleを
掛けて生じる負のzeroを区別する。追加packageやmodelのdownloadは不要。

同環境でF32 bridgeを経たF16/BF16/F32の選定境界13ケース（正負）、
ties-to-even、F16最小subnormal・zeroへのunderflow・最大有限値を確認した。
correctness converterは非有限sourceを拒否し、出力bitの指数部検査でNaN/Infを拒否する。
F16/BF16へのoverflowとF32 bridge範囲外も失敗にする。一方、有限値への丸めと
underflowは現在許可しており、一般の誤差上限保証・全backendでの同一挙動は未認定。

`convert_scaled_int8(..., precision_policy=NumericPrecisionPolicy(...))`で明示的な精度判定を
有効化する。policy省略時の従来動作は維持する。policyの既定は誤差ゼロ・zero underflow拒否。
判定式は`abs(output - source) <= max(absolute_tolerance, relative_tolerance * abs(source))`。
sourceはCPUでscaleを適用したPython浮動小数値であり、数学的な任意精度値ではない。
F32中間丸めを含めて比較する。非zeroからzeroへのunderflowは明示許可と誤差条件の両方が必要。
実行前にscalar参照結果を判定し、実行後にMLX出力digestの一致を要求する。
policyはcorrectness API、private numeric artifact、runtime `load_numeric`で同じ契約として照合する。
`NumericPrecisionPolicy.to_dict()/from_dict()`はversion=1のstrictな保存契約で、未知fieldやversionを拒否する。
`policy_id`は整数/浮動小数の同値とzeroの符号を正規化する。
`PrecisionExecutionContract`は変換済みtensorのtarget digest、出力dtype、policy、F32経由RNE方式を
結合し、`contract_id`を生成する。署名や実行許可ではない。
`convert_scaled_int8(..., execution_contract=contract)`はtensor/dtypeを照合し契約のpolicyを適用する。
policyも同時指定する場合は一致が必要。private numeric artifactは契約を自動保存するが、一般の永続evidenceや
診断API公開は未実装。

精度検証に成功した`ConvertedTensorEvidence`は`precision_checked=true`、contract ID、policy IDを
保持する。`precision_diagnostics()`はversion付き固定fieldでこれらのみを返し、tensor名・値・
元のtensor digest・policy閾値は含めず、`stores_tensor_values=false`を明示する。
policy IDなしのchecked状態、未検証のcontract ID、不正なdigestは構築時に拒否する。
このevidenceはcorrectness converterの戻り値までの接続で、resident runtime statusには未公開。

`Qwen4ResidentStore.load_scaled_int8()`は検証済み`ScaledInt8Tensor`、target dtype、
`PrecisionExecutionContract`を受けるin-process境界である。tensor target digestとdtypeを照合し、
source payload/scale、1要素4 byteのF32 bridge scratch、destination、追加scratchをatomicに予約する。
backendは`load_scaled_int8()`でprecision checked、contract ID、policy IDを含むallocation evidenceを返す。
shape・byte数・digest・precision evidenceが一致した場合だけdestination予約を常駐化する。
失敗時はresourceを解放し、解放にも失敗した場合は既存quarantineへ移す。
通常tensorのbackend evidenceにprecision metadataが混入した場合も拒否する。
store snapshotはtensor名・digest・契約IDを公開せず、component別件数とmemoryのみを維持する。
このin-process入口は後述のprivate numeric artifactと`load_numeric` commandから利用する。

`Qwen4MLXNumericResidentBackend`はscale付きINT8専用のconcrete backendで、通常tensor loadは拒否する。
入力をF32へ逐次復元し、precision policyのtarget bit列を同時生成する。MLXでF16/BF16/F32へ変換後、
非有限bitを拒否し、shape・byte数と参照digestの一致を確認してから`MLXResidentTensorResource`を返す。
メモリadmissionはsource、F32 source、destination、digest用target-bit copyを含む。
resourceの`release()`はMLX arrayへの所有参照を切り、二重解放と異種resourceを拒否する。
2026-09-12に2×3 NVFP4 fixtureで3 dtypeのstore load→値確認→destinationのみ常駐→unloadを
MLX 0.31.2実機で確認した。厳密policy違反時に予約が残らないことも確認した。
native scaled-INT8演算は未実装。

### Private numeric artifact transport

`write_nvfp4_numeric_artifact()`は元のpacked NVFP4、block scale、descriptor、geometry、
global scale、source/target digest、precision execution contractを1つのJSONへ保存する。
変換済みpayloadだけを信頼境界の外から渡さず、runtime側でNVFP4→scale付きINT8を再実行する。
artifactはtensor値を含むため`stores_tensor_values=true`を明示する。

保存先は現在user所有の0700 directory直下、ASCII安全名かつ`.json`、新規fileだけを許可する。
0600のtemporary fileへ書いてfsync後にhard linkで排他的に公開し、上限は128 KiB。
CLIが読むpacked/scale sourceもcurrent-user所有の通常file、no-follow、各64 KiB以下に制限する。
`NumericArtifactReader`は設定済みroot直下の名前だけを受け、`O_NOFOLLOW`、owner/mode、通常file、
size上限、read前後のinode/size、requestのSHA-256を検証する。strict JSONは重複・未知・欠落fieldを拒否し、
元入力からsource/target digestとprecision contractを再構築する。digestは署名や出自の証明ではない。

`claim()`は検証したartifactをbackend呼び出し前にinboxからprivate `quarantine/`へhard-link + unlinkで移す。
digest不一致と内容不正もquarantineし、通常の再送候補には残さない。backend常駐が成功すると`consume()`が同じ
device/inode/sizeを確認して削除する。backendまたはconsume失敗時はquarantineに残し、成功responseは
`artifact_state=consumed|quarantined`を返す。同一sequence/requestの再送は既存cacheから返し、二重loadしない。

### Numeric tile streaming

`NumericStreamingPlan`はsource digest/size、最大8 MiBのtile、1〜2個のbuffer、alignmentを固定する。
`NumericDoubleBufferStream.acquire_next()`はgeneration付きleaseを返し、全slotが使用中なら先へ進まず失敗する。
consumerはlease期間中だけ`view()`を使用し、完了時に`release()`する。release、cancel、closeはbufferを64 KiB以下の
固定zero blockで上書きし、古いleaseを無効化する。snapshotはplan ID、tile件数、in-flight件数だけを返し値を保存しない。

`Qwen4MemoryAdmission.reserve_numeric_stream()`は有効buffer分、metadata、scratch、destinationをatomicに予約する。
`Qwen4ResidentStore.load_scaled_int8_streaming()`はcaller所有の全payload/scaleも現在のownership項として計上し、
MLX backendの全tile消費、全lease解放、stream plan IDとprecision evidenceの一致後だけdestination reservationを保持する。
backend error、digest不一致、cooperative cancellationではstreamをcloseして予約を返す。resource生成後のcleanup失敗は
既存resident quarantineへ移す。

runtime ABIの`load_numeric_streaming`とCLIの`numeric-runtime-load --tile-bytes N --buffer-count 1|2`で
この経路を選択する。`--tile-bytes`は最大値で、tensorが小さい場合は実payload長へ縮小する。artifactのone-shot
claim/consumeとrequest replay保護は通常の`load_numeric`と同じである。2026-09-12に1-byte socket tileと
2-byte in-process tileでNVFP4→MLX F16常駐、precision digest、unload、artifact consumeを実機確認した。

transportはrequestごとに`_SocketCancellationSignal`を渡し、tile取得時だけ`select`と`MSG_PEEK`でpeer切断を
確認する。監視threadを作らず、後続frameのbyteを消費せず、readableでもdataが残る接続はcancelしない。
切断またはsocket errorはcooperative cancellationとなり、stream buffer zeroizeとmemory reservation返却へ進む。
別接続からの明示cancel commandと長時間job registryは未実装である。

この段階ではartifact JSONのdecode時に全sourceをmaterializeし、MLX array生成にも全F32 sourceを使う。
したがって、buffer ownershipとadmission/cancelの実行契約は成立しているが、全modelのpeak memory削減、
非同期prefetch、native INT8 compute、file-backed incremental decodeの性能認定は未完了である。

runtime ABI v1の追加operation `load_numeric`はartifact名、artifact SHA-256、target dtype、追加scratchを
16 KiB以下のlocal socket frameで送る。絶対pathやtensor値はframeに含めない。
`Qwen4RuntimeWorker(..., numeric_artifact_root=...)`を明示した場合だけ有効で、peer UID、session、
連続sequence、request ID、再送cacheの既存保護を継承する。dtypeとartifact内contractを照合してから
resident storeへ渡す。成功responseはopaque handleだけで、通常の`unload`/`shutdown`を使用する。
2026-09-12にprivate artifact→socket→再変換→MLX F16常駐→unloadを実機確認した。
同じfixtureでinbox artifactのconsumeと空のquarantineも実機確認した。

CLIはartifact生成、private socket client、MLX resident workerを分離する。`numeric-artifact-create`の既定dtypeは
誤差ゼロでも成立するF32であり、F16/BF16は許容誤差を明示する。sequenceはsession内で1から単調増加させる。

```bash
python3 -m vllm_apple numeric-artifact-create \
  --packed /private/input/weight.nvfp4 --scales /private/input/weight.scales \
  --output /private/runtime-artifacts/weight.json --shape 4096,16 --scale-axis 1

python3 -m vllm_apple numeric-runtime-load \
  --socket /private/runtime/runtime.sock --session-file /private/runtime/session.json \
  --sequence 1 --artifact-name weight.json --artifact-digest ARTIFACT_SHA256 \
  --target-dtype F32 --tile-bytes 8388608 --buffer-count 2

python3 -m vllm_apple numeric-runtime-unload \
  --socket /private/runtime/runtime.sock --session-file /private/runtime/session.json \
  --sequence 2 --handle OPAQUE_HANDLE
```

参照上限は65,536要素のため、このCLIは小規模検証用でありmodel shard全体には使用しない。

## Reproducible setup

control planeのruntimeはdependency-freeである。build backendと開発toolを完全version固定し、既定
Pythonは`.python-version`で3.12とする。test runnerはstandard libraryの`unittest`を使用する。

```bash
make bootstrap
make check
```

`make check`は全Python test、compile、Ruff、Swift SDK test、SwiftUI Mac sample buildを順に実行する。
MLX、vLLM、vLLM-Metalを必要とする実device試験は通常unit CIへ混ぜず、version matrixとpromotion gateを
通したApple Silicon環境で実行する。
`vLLM candidate stack promotion` workflowも認定modelのstreaming SHA-256を試験前後で検証する。
署名済みmanifestを使う場合はQwen認定と同じ4つのintegrity入力をすべて指定し、CA chainとsigner identityを
含むprovenance検証を有効にする。private manifestは昇格report artifactへ含めない。
成功した実機workflowは`promotion-bundle.json`を生成する。bundleはmodel identifierをSHA-256化し、
preflight、qualification、任意artifact admissionの各raw report digestを結合する。取得後は
`vllm-apple qualification-bundle-verify --reports <directory> --bundle <bundle>`で、元reportの
差し替え、欠落、model/memory bindingの不一致をfail-closedで再検証できる。
release authorityはprivate keyをrunnerへ置かず、取得したbundleを隔離環境で
`vllm-apple qualification-bundle-sign --reports <directory>`により元証跡を再検証してからdetached
CMS署名できる。利用側はverify commandへ
`--signature`、`--trusted-ca`、`--expected-signer-sha256`をまとめて渡し、署名者と元reportを同時に検証する。
Macアプリでは`QualificationPromotionBundleStore`へ`promotion-bundle.json`のURLを渡し、同じdirectoryから
decodeした`QualificationReport`とともに`loadValidated`を呼ぶ。SDKはCryptoKitでpreflight、qualification、
任意artifact admission、model identifier、canonical bundle bodyを再hashし、Python生成時の`bundle_id`と
一致したbundleだけを返す。readerはbundleを64 KiB、各evidenceを1 MiBに制限し、symlinkを受け入れない。
`QualificationPromotionBundleImporter`はdirectory pickerで得たsecurity-scoped URLを取り込む用途に使う。
source検証後、Application Supportのcurrent-user所有directoryへ0700 stagingを作り、bundleが列挙した固定fileだけを
0600でコピーする。コピー後に全digestとbundle IDを再検証し、成功時だけbundle ID directoryへatomic moveする。
同じbundle IDの再import、unsafe source、copy中の変更は既存の認定を上書きせず拒否する。
署名をMac内でも必須化する場合は、app environmentへ`VLLM_APPLE_PROMOTION_TRUSTED_CA`と
`VLLM_APPLE_PROMOTION_SIGNER_SHA256`を対で設定し、import directoryへ`promotion-bundle.cms`を含める。
SDKはmacOS Security frameworkのCMSDecoderとSecTrustを使用し、detached content、custom CA anchor、
signer certificate SHA-256をnative検証する。片方だけのtrust設定はhash-onlyへdowngradeせずimportを拒否する。
UIはhash-only検証とtrusted signature検証を別の三言語statusとして表示する。

runtime profile loaderは1 MiB以下、current-user所有、0600のregular fileだけを受け付ける。field集合、
memory/context境界、capability数を再検証し、symlink、future version、未知fieldをfail closedする。
旧`profile_version=0`は既知の最小field集合に完全一致する場合だけv1へ移行し、暗黙のbest-effort migrationは行わない。
model profile cacheはhardware、OS、総Unified Memory、GPU core数、model IDのcanonical fingerprintを
24桁のfile名に使用し、model名をpathへ露出しない。0700 directoryと0600 profileを使い、最大128件、
最大512 entryのbounded走査で正規のcurrent-user cache fileだけを古い順に整理する。

`vllm-apple hardware`はmemory情報に加え、NSProcessInfoのthermal stateと、現在使用中のAC/Battery
power sourceに対応する`pmset -g custom`設定からpower modeを返す。値はthermalの
`nominal/fair/serious/critical/unknown`とpowerの`automatic/low_power/high_power/unknown`へ正規化する。
command失敗、oversize出力、未知値は推測せず`unknown`とする。runtime profile loaderは旧hardware field集合を
引き続き受理して両値を`unknown`へ補い、Swift SDKもoptional fieldとして旧daemonとのdecode互換性を保つ。
thermal/powerはtransient stateなのでmodel profile cache fingerprintには含めない。
`AppleExecutionPlanner.plan`へ渡した値はexecution plan IDとdecision reasonには含め、unknown/fair、
serious/critical、low-powerを段階的なprefill batch上限へ変換する。新しいplanは既存schedulerの
safe pointでのみ適用され、active requestの途中では方針を変更しない。
daemonは15秒間隔の停止可能なmonitorで両状態を更新する。同一値はcoalesceし、変化時だけ
`runtime.operating_state` eventを発行してcurrent runtime profileのhardware snapshotへ反映する。
probeまたはevent handlerの失敗はmonitor内部でbounded countとして扱い、control planeを停止させない。
probe例外・不正値では以前の正常状態を保持せず両値を`unknown`へ更新する。同一unknownは重複通知せず、
回復時は再通知する。handler失敗時は次回probeで再試行し、停止要求中に完了したprobe結果は破棄する。
監視間隔は有限の正数のみ受理する。
Pythonの`RuntimeService.preview_execution_plan(chip)`は最新hardware状態とmemory telemetryをplannerへ
渡し、dry-run planを返す。model state memory specがない場合やSoC／総memoryが一致しない場合は拒否する。
このAPIはactive/pending planを変更しない。`GET /v1/execution-plan/preview`は既存control APIと同じ認証を使い、
`available`、`reason`、`plan`を返す。対応するvLLM-Metal daemonではchip情報を起動時に保持し、診断requestで
backend probeを行わない。planのcontextは設定済み上限以内に制限する。未設定の場合もHTTP 200で
`model_spec_unavailable`／`chip_profile_unavailable`、計画拒否時は`planning_rejected`を返す。
自動再計画・適用は後続実装とする。
CLIでも`python3 -m vllm_apple execution-plan-preview --url http://127.0.0.1:8000`で取得できる。
認証時は`--session-token-file`を指定する。終了codeは0が計画あり、1が生成不可、2が取得失敗。
接続先はloopbackに限定し、proxy・redirectを使用しない。応答は1 MiB、socket timeoutは既定5秒、
最大60秒とし、CLIは取得エラーの本文やtokenを出力しない。返却planは診断専用で自動適用しない。
wire応答は`schemas/api/execution-plan-preview-v1.schema.json`で定義する。成功はreasonがnullかつ
dry-run plan必須、生成不可は定義済みreasonかつplanがnullであり、両形態の混在は拒否する。
推定peakとmemory ceilingの大小関係はJSON Schemaとは別にplannerとSwift SDKで検証する。
Swift test resourceの`Fixtures/execution-plan-preview.json`はPython planner由来の共通fixtureとし、
Python側で現planner出力との一致とSchema適合を確認し、Swift側でdecode・検証を通す。
Swiftも24文字plan ID、既知backend、空でないprecisionとdecision reasonを要求する。
Swift SDKの`executionPlanPreview()`はHTTP／Unixソケット両方で利用でき、`ExecutionPlanPreviewResult`を返す。
`available == false`の場合は`reason`を参照する。成功応答はdry-run、schema、memory上限、phase/batch、
available/reason/planの整合性を検証する。旧daemonの404は既存のserver errorとして返る。
独自の`VLLMAppleRuntimeClient`には既定実装があり、新メソッド未実装でも従来どおりコンパイルできる。
既定値は`available: false`、`reason: client_preview_unsupported`であり、daemonの未設定理由と区別する。
HTTPの認証header・routeと、Unixソケット経由の取得をテストし、protocol経由でも標準clientの実装を呼ぶことを確認する。
operating-state更新とevent発行はruntime snapshotと同じlockで直列化し、event発行成功後にprofileを
置換する。発行失敗時は旧profileを維持するため、monitorの次回試行で同一値の通知が失われない。
Swift SDKは`RuntimeEvent.operatingState`でcurrent/previous thermal・powerをtyped decodeする。旧daemonでは
event自体が存在しないため影響せず、未知のcurrent enum値を受け取った場合はtyped payloadだけを`nil`にして
raw event streamは維持する。
`RuntimeEvent`は標準の`JSONDecoder`とSDKの`convertFromSnakeCase`の両方を受理し、encode時は
`schema_version`／`event_id`のwire形式を保持する。payload内の未知fieldとnested keyも保持する。
Unixソケットの統合テストでは未知のthermal値に続く正常eventを受信し、stream継続を確認する。

scheduler queueは既定最大1,024件で、REALTIME、INTERACTIVE、NORMAL、BACKGROUNDの順にdispatchし、
同じpriorityでは到着順を保つ。queue tokenはsnapshotへ公開せず、queued、dispatching、activeの件数だけを
保持する。cancelは待機中requestを除去し、dispatchとの競合中またはadmit済みならreservation登録境界で
必ずmemory accountingをreleaseする。同じtokenの再cancelは副作用なくfalseを返す。

operator runtime fallbackはdispatcherがprobe合格として返したselected backendとfallback chainだけを、
重複なし・最大backend数まで順番に実行する。retryableな`BackendExecutionError`だけを次候補へ送り、
invalid requestなどnon-retryable error、通常のprogramming exceptionはfallbackで隠さない。attempt evidenceは
backend、成功/失敗、bounded error codeだけを保持し、例外detailや入力本文を保存しない。

global submission schedulerは1〜8本（既定1本）の専用daemon workerでbackend commandを実行し、
application threadへbounded handleを返す。commandは既存priority queueとmemory reservationを通り、成功、
backend例外、admission失敗、pending cancelの全経路でqueueから除去する。running commandのcancelはmemoryを
早期解放せず、cooperative cancellation eventをoperationへ渡し、workerの`finally`でだけreservationを解放する。

`vllm-apple inspect-model <model>`はmodelをloadせず、bounded metadata inspection、architecture mode、
state memory内訳、現在のMacに対するsafe/balanced/aggressive context、balanced tierのresident estimate、
構造認識とbackend能力宣言の一致をschema v2 JSONで返す。`--backend`、繰り返し可能な`--feature`と`--mode`で検証予定の
構成を事前確認できる。宣言一致とmemory適合は`eligible_for_validation`に示し、証跡を指定しない診断では
`backend_compatible=false`、`runnable=false`、`qualification=unverified`を維持する。正常な未認定診断も終了code 1、入力失敗は2。
`qualify-model --bind-architecture-evidence`で発行したowner-only reportを`--architecture-evidence`で検証できる。
有効な証跡とmemory条件が揃うと終了code 0。証跡失効・identity不一致は2。scopeは`text_smoke_30min`に限定する。
`serve`では明示contextと対応backendが必要で、backend生成前に検査する。証跡は署名済み認定ではなくローカル利用者を信頼する。
v1 schemaは過去report用に残す。raw config本文やweight内容はreportへ含めない。詳細は[architecture対応計画](LLM-ARCHITECTURE-SUPPORT.md)を参照。

runtime startup progressはschema version、stage、completed/total units、整数percent、128文字以下の
localization message keyだけをsnapshotと`runtime.startup_progress` SSE eventへ出す。model path、prompt、
backend logは含めない。Swift SDKがtyped decodeし、Mac sampleは英語、日本語、简体中文の文言とProgressViewで表示する。

optimizer candidate比較は最大64候補に制限し、個別quality gateを通過した候補だけを選択対象にする。
順位はtask score降順、artifact bytes昇順、throughput降順、peak RSS昇順、candidate ID昇順で固定する。
品質未達候補は指標が優れていても選ばず、理由を`quality_gate_failed`としてreportへ残す。promptや生成本文は保存しない。

model inspectionは標準MHA/GQAに加え、MLAでは各Attention層の圧縮latentとRoPE keyだけをtoken依存stateとして
計上する。state-space/MambaではSSM stateとconvolution stateを固定recurrent stateとして計上し、純粋な
recurrent modelのKV bytesは0とする。hybrid modelはboundedな`layer_types`を検証し、Attention層数とrecurrent
層数を分離する。不完全なMLA metadata、未知のlayer type、context上限のない純recurrent modelはfail closedする。

未cache modelは`vllm-apple fetch-model-metadata org/model --revision main`でweightを取得せずに確認できる。
取得先はHTTPSの`huggingface.co`に固定し、model ID、revision、redirect先、1 MiB以下の応答、config構造、
`X-Repo-Commit`を検証する。reportはconfig SHA-256とresolved commitをbindingし、`weights_downloaded=false`と
`memory_fit_evaluated=false`を明示する。artifact byteが不明なmetadataだけで実行可能性を判定してはならない。

`MLXPromptCacheStateAdapter`はMLX wrapperが生成したimmutable prompt-cache snapshotをopaque objectとして所有し、
random handleだけをsemantic cacheへ渡す。array storageは重複objectを除外するbounded traversalで数え、entry/state byte
上限を超えるsnapshotは即時解放する。restoreとreleaseは同一lockで直列化し、release callbackが失敗した場合は所有権を
adapterへ戻すため、coordinatorのbounded retry queueから安全に再試行できる。prompt、token ID、tensor本文はmetricsや
anchor metadataへ保存しない。vLLM-Metalには安定したsnapshot ABIがないため、未定義HTTP endpointは追加しない。

`samples/VLLMAppleChatXcode`はXcodeGenで再生成できるmacOS application targetである。既存Swift source、
VLLMAppleKit local package、英語、日本語、简体中文resourceを共有し、検証済み`VLLM_APPLE_DAEMON_SOURCE`を
`Contents/MacOS/vllm-appled`へ埋め込む。build phaseは相対path、symlink、非実行fileを拒否し、codesign可能な場合は
hardened runtime optionでdaemonも署名する。profile、log、socket、token、modelはapp bundle外に保持する。

実modelのSwift lifecycle E2Eは`VLLM_APPLE_E2E_MODEL`を設定して`scripts/run_swift_model_e2e.sh`を実行する。
専用Swift executableがManagedRuntimeからdaemonとMLX backendを起動し、inference readiness、bounded streaming、
正常shutdownとprocess終了を検証する。生成本文は出力・保存せず、SSE event数と`generated_text_stored=false`だけを
成功summaryへ残す。通常CIにはmodel loadを混ぜず、Apple Siliconの手動qualificationで実行する。

model配布時は`model-integrity-create`のmanifestを`model-integrity-sign`でCMS detached署名する。verify側は
`--signature`、`--trusted-ca`、`--expected-signer-sha256`を必ず組で指定し、CA chain、CMS署名、signer certificate
fingerprint、manifest内容、model treeを順に検証する。daemonにも対応する4つのintegrity引数を渡すとbackend起動や
weight走査より前に同じ検証を行う。private keyは0600のregular fileだけを許可し、daemonやapp bundleへ同梱しない。

## Continuous integration

GitHub Actionsは次をfail-fast無効・job timeout付きで実行する。

- Ubuntu 24.04：Python 3.10、3.12、3.13の全unit/integration test、compile、Ruff
- macOS 15：Swift SDK test、SwiftUI Mac sample build

Ruffは初期CIではsyntax、undefined name、基本的なimport/runtime errorに範囲を固定する。既存全fileの
style rewriteを機能変更へ混ぜず、追加ruleはcodebaseを段階的に整備してから有効化する。

workflow権限はrepository contentsのread-onlyとし、同一branchの古いrunはconcurrency groupで中止する。
Metal device、実model、30分soak、memory pressure試験はhardware qualification trackで扱う。

## Apple Silicon qualification runner

[統合前のvLLM-Appleリポジトリの認定ワークフロー](https://github.com/matsushibadenki/vLLM-apple/blob/6521d4edd16c00eb57677834ec91b7af092314f5/.github/workflows/metal-qualification.yml)
は手動実行専用で、次のlabelを持つself-hosted runnerを対象にします。

```text
self-hosted, macOS, ARM64, vllm-metal
```

runnerにはnative arm64 Python、確認対象のvLLM-MetalまたはMLX LM environment、ローカルmodelを事前配置する。
workflowは1800〜21600秒の範囲だけを許可し、Apple Silicon、GPU core取得、memory pressure、version
matrixをpreflightで確認してからsampling/streaming probeとsoakを行う。`backend-kind=vllm_metal`では実際の
Metal platform選択も必須とし、`backend-kind=mlx_lm`ではMLX LM versionと明示architecture feature集合を検査する。
qualification reportにはsoakのthroughput/RSS安定性に加え、streaming phase probeのTTFT、TPOT、tokens/sec、
peak RSSをconstant-memory集計して含める。既定は3 sample、32 output tokensで、生成本文とraw timing列は保存しない。
認定後は`VLLMAppleQualificationCheck`が同じreportをSwift SDKのbounded readerで読み戻す。
workflowでは`--require-phase-profile`と`--require-memory-fit`を常に指定する。sample数、token数、
TTFT/TPOT、tokens/sec、peak RSS、resident estimateとhard ceilingの整合性が欠けるreportは、soakの`passed`がtrueでも拒否する。
さらに英語、日本語、简体中文の固定応答課題をstreamingで実行し、生成本文を保存せず言語別一致結果だけを残す。
`--require-quality-smoke`は3言語すべての成功と`stores_generated_text=false`をSwift側でも再検証する。
現在のself-hosted Qwen認定はtext-onlyを対象とし、`--require-text-only`でreportの`requested_modes=["text"]`を必須にする。
この検証が失敗した場合、Macアプリで履歴表示できない成果物としてworkflowを失敗させる。

大容量modelをrunnerへ配置する前に、artifactのdownloadサイズ、想定resident size、配置先を指定して
pre-download admissionを実行する。

```bash
vllm-apple artifact-admission \
  --model Qwen/Qwen3.8-Flash-Next \
  --artifact-gib 105 \
  --resident-gib 105 \
  --target models
```

判定は現在availableなUnified Memoryから、総memoryの8%または1 GiBの大きい方を緊急余白として除き、
配置先diskには既定でartifact sizeの105%をstaging領域として要求する。`eligible=false`は終了code 1、
入力またはfilesystem検査の失敗は終了code 2となる。このcommandはdownloadやmodel loadを行わない。
2026-08-30時点の32 GiB開発Macでは、105 GiB resident候補はmemory gateで拒否されるため、Qwenの
実model認定は十分なUnified Memoryを持つself-hosted runnerで継続する。

手動qualification workflowでは`artifact-size-bytes`と`estimated-resident-bytes`を対で指定できる。
指定時はbackend preflightとmodel loadより前に同じadmissionを実行し、結果をprivateな
`artifact-admission.json`として保存する。片方だけの指定、非有限値、16,384 GiBを超える値、または
memory/disk不適合はfail closedとする。`artifact-target`には実際にdownloadを配置するvolume上のpathを指定する。
入力を指定したrunではSwift checkerにも`--require-artifact-admission`を渡し、64 KiB以下のregular fileを
型付きdecodeする。Swift側でも各fit flagと`eligible`をbyte値から再計算するため、単なるtrue値の改変を
認定証拠として受け入れない。symlink、oversize、schema不一致、再計算不一致はevidence missingとして拒否する。
admissionの`model`はqualification reportの`model`と完全一致しなければならず、別候補で得た容量判定の
再利用を認定証拠として受け入れない。識別子は4 KiB以下の表示可能文字列に限定する。
さらにadmissionの`artifact_bytes`と`estimated_resident_bytes`をqualification reportの
`model_memory_fit`と完全一致させる。同じmodel IDでも量子化方式やrevisionが異なるartifactの証拠は流用できない。
workflowは丸め差を避けるためexact byteを受け取る。対話的な事前確認では`--artifact-gib`と
`--resident-gib`も利用できるが、認定証拠には`--artifact-bytes`と`--resident-bytes`を使用する。

画像・動画生成候補は、weightを取得またはloadする前に共通のbounded初期profileを確認できる。

```bash
python3 -m vllm_apple generative-candidates

python3 -m vllm_apple generative-qualification-plan \
  --candidate wan2.2-ti2v-5b \
  --artifact-bytes 8589934592 \
  --resident-bytes 19327352832 \
  --quantization int4 \
  --component transformer:denoiser:6442450944:15032385536 \
  --component text-encoder:text_encoder:1073741824:2147483648 \
  --component vae:vae:1073741824:2147483648 \
  --target models
```

候補ごとに最初のwidth、height、frames、steps、batch sizeと必須memory strategyを固定する。
初期profileを超える設定、M4/32GBで量子化必須の候補に対する`quantization=none`、または既存の
disk/Unified Memory admission不合格は`eligible=false`となり、modelはloadされない。`--component`は
`name:role:artifact_bytes:resident_bytes`形式で、roleは`denoiser`、`text_encoder`、`vae`、`other`を
受け付ける。先頭3 roleは必須であり、component名は重複できない。CLIのaggregate容量値は全componentの
合計と完全一致しなければならない。現段階のresident値は安全側の同時常駐合計とし、offloadを考慮した
実測peak RSSの認定は後続段階で追加する。

生成backend adapterが実測sampleを取得した後は、`GenerativeSampleEvidence`と
`evaluate_generative_qualification`で再計算可能なreportを構築する。reportは元planのcanonical
SHA-256に結合し、sample indexの連続性、出力寸法・frame数、peak RSS hard ceiling、memory pressure、
thermal stateを検証する。`critical`または不明なmemory pressure、`serious`以上または不明なthermal
state、出力shape不一致、promptまたは生成物の保持はfail closedとなる。reportには生成内容を含めず、
出力のSHA-256だけを保存する。`save_generative_evaluation_report`はdirectoryを0700、reportを0600にし、
atomic replaceで書き込む。対応backendからのsample collectorは後続実装とする。

backend adapterは`GenerationTelemetryEvent`を`started`、`progress`、任意の`first_output`、
`completed`の順でstreamする。`collect_generative_sample`は最大4096 eventを保持せず逐次集計し、時刻の
逆行、重複start/first-output、completion後のevent、completion欠落を拒否する。出力寸法・frame数・
SHA-256はcompleted eventだけに許可し、中間eventを経由した生成内容の混入を防ぐ。collectorはstream中の
最大RSSと最悪のmemory pressure・thermal stateをsample evidenceへ変換する。実backend固有adapterは、
このevent contractへ接続する薄い境界として後続実装する。

外部workerとの共通境界には`SubprocessGenerativeTelemetryAdapter`を使う。commandはargument配列で
起動し、shell展開を行わない。stdinとstderrは閉じ、stdoutのJSONLだけを既定16 KiB/event、最大1 MiBの
設定範囲で逐次decodeする。field集合はcontractと完全一致しなければならず、未知field、invalid UTF-8、
不正JSON、oversize line、非zero exitを拒否する。timeoutは最大24時間で、timeout、decode失敗、または
collector側の早期中断時には専用process groupへTERMを送り、2秒で終了しなければKILLする。

```json
{"kind":"started","elapsed_ms":0,"process_rss_bytes":1073741824,"memory_pressure":"normal","thermal_state":"nominal","output_width":null,"output_height":null,"output_frames":null,"output_sha256":null}
{"kind":"completed","elapsed_ms":120000,"process_rss_bytes":19327352832,"memory_pressure":"warning","thermal_state":"fair","output_width":640,"output_height":360,"output_frames":33,"output_sha256":"<lowercase-sha256>"}
```

prompt、seed、生成物path、生成内容はprotocol fieldに含めない。MLX、Diffusers、ComfyUI固有workerは
このJSONL境界の背後に置き、framework importとmodel/Metal allocationをcontrol processから隔離する。

framework固有境界は`VersionedGenerativeWorkerAdapter`で統一し、MLX-Gen、MFLUX、Diffusersは固定Python module、
ComfyUIは明示指定した外部worker executableとして扱う。backend versionは呼び出し側のexact allowlistに含まれる
場合だけ実行可能とし、owned regular executable（venv Python symlinkはowned regular targetまで再検査）、workspace内の
non-symlink request、固定JSONL v1 telemetry contractをworker起動前に検証する。ComfyUIのworkflow実装差はadapterの外側へ
漏らさず、同じrequest consume／privacy／collector契約を満たすworkerだけを差し替える。

生成workerへの入力は`build_generative_worker_request`で構築する。requestはqualification plan digest、
prompt digest、candidate/model、mode、seed、shape、memory hard ceilingに結合される。model rootとoutput
rootは指定workspace内の実directoryに限定し、outputをmodel tree内へ置くことはできない。
`save_private_generative_request`は最大32 KiBのrequestを0600でatomic保存する。workerは
`consume_private_generative_request`で`O_NOFOLLOW`を使って開き、owner、regular file、permission、size、
prompt digestを再検証する。読み取りに成功した場合も検証に失敗した場合も、opened inodeとpathのinodeが
一致する場合だけrequestをunlinkする。これによりsymlink追跡、path差し替えによる別file削除、promptの
telemetry/report残留を防ぐ。実workerはconsume後にのみDiffusersまたはMLXをimportしてmodelをloadする。

Diffusers workerを配置する前に、対象virtual environmentのpipeline classを静的検査する。

```bash
python3 -m vllm_apple diffusers-generative-readiness \
  --python /path/to/diffusers-venv/bin/python
```

probe subprocessは`importlib.metadata`だけでDiffusersのversionとsource rootを返す。control processは
sourceを最大4096 file、合計32 MiB、1 file 2 MiBの範囲でAST scanし、`Flux2KleinPipeline`、`Flux2Pipeline`、
`QwenImagePipeline`、`WanPipeline`、`WanImageToVideoPipeline`、`HunyuanVideo15Pipeline`、
`HunyuanVideo15ImageToVideoPipeline`の存在を候補別に照合する。Diffusers自体をimportせず、model weight、
MPS、Metal deviceをallocateしない。T2VとI2Vの両方を候補に掲げるmodelは、片方のclassだけではreadyへ
昇格しない。全6候補が揃っていない場合の終了codeは1、probe自体の失敗は2である。

画像候補のworker execution coreは`execute_diffusers_image_request`を使う。現段階ではFLUX.2 [klein]
9B Baseの`Flux2KleinPipeline`、FLUX.2 [dev]の`Flux2Pipeline`、Qwen-Image-2512の
`QwenImagePipeline`をcandidate IDへ固定し、
text-to-imageだけを受け付ける。runtimeは各stepからprogress callbackを呼び、coreが共通telemetry eventへ
変換する。pipeline classが候補と一致しない場合はgeneration前に拒否する。

生成画像はrequestのoutput root内にあるcurrent-user regular fileだけを受け付け、最大16 GiBまでを
1 MiB chunkでSHA-256計算する。hash後はopened inodeとpath inodeが一致する場合だけ削除し、reportには
digestとshapeだけを渡す。output root外のpathやsymlinkは拒否し、workerの権限外にあるfileは削除しない。
image-edit、Wan/HunyuanVideo video生成、量子化方式固有loaderは後続段階とする。

`vllm-apple-diffusers-worker`はprivate requestをconsumeした後に限って`torch`と`diffusers`を遅延importする。
対象はFLUX.2 [klein]の`Flux2KleinPipeline`、FLUX.2 [dev]の`Flux2Pipeline`、Qwen Imageの
`QwenImagePipeline`によるtext-to-imageである。
MPS availabilityをmodel load前に確認し、pipelineはlocal model directoryから`local_files_only=True`、
BF16 computeで構築する。VAEがtilingを提供する場合は有効化し、pipelineをMPSへ移動する。seedはCPU
generatorへ固定し、Diffusersのstep-end callbackをbounded progress telemetryへ変換する。requestの
memory hard ceilingをworker RSSが超えた時点で失敗させる。終了時はpipeline参照を解放し、利用可能なら
MPS cacheをclearする。image-edit、動画pipeline、量子化方式固有loaderは後続段階とする。

```bash
vllm-apple-diffusers-worker \
  --request /private/workspace/request.json \
  --workspace-root /private/workspace
```

workerは失敗詳細やpromptをstdoutへ出さず、成功時のstdoutは共通JSONL telemetryだけに限定する。

PRやpushからは起動せず、同時に複数の実modelを走らせない。report directoryは0700、reportは必要な
場合だけ明示的な`upload-report`入力で14日間保存する。reportには生成本文を含めないが、model識別子を
含むため公開可能性を確認してからuploadする。
# Qwen3.8-Flash-Next text-only qualification

実weightを配置する前は、取得済みの`config.json`だけを使ってbackendのarchitecture featureを
fail-closedで照合できる。metadata-only判定はartifact容量とresident memoryを評価済みとは扱わない。

```bash
python3 -m vllm_apple qualification-preflight \
  --backend-executable /path/to/venv/bin/mlx_lm.server \
  --backend-kind mlx_lm \
  --model-metadata models/qwen3.8-flash-next-metadata \
  --mode text
```

`backend:missing_model_features`が残る間はweightをdownloadしない。実weight配置後の認定では従来どおり
`--model`を使用し、memory fitとartifact admissionを必須にする。`--model`と`--model-metadata`は同時に
指定できない。

更新したMLX LMにQwen4実装候補が含まれるかは、backendをimportせずMetal deviceやmodel bufferを確保しない
静的readiness監査で確認する。

```bash
python3 -m vllm_apple mlx-qwen4-readiness \
  --backend-executable /path/to/venv/bin/mlx_lm.server
```

この監査は再利用可能なGated DeltaNet、MoE、N-gram componentと、不足するQSA、Gated Residual、Qwen4 model
登録を分離して報告する。componentが見つかってもbackend capabilityを自動表明せず、`ready=true`だけでも
実weight qualificationの代用にはしない。

Gated ResidualとQSA block selectorの移植では、Transformers 5.16.1の公式Qwen4-Exp実装を参照基準とする。
`vllm_apple.qwen4_reference`は小型float64 fixtureだけを処理する依存なしCPU oracleであり、production inference
には使用しない。Gated Residualはbranch単位RMSNorm、low-rank SiLU/sigmoid mixing、2倍sigmoid injectionを、
QSAはzero-weight key RMSNorm・identity RoPE fixtureでcomplete blockのReLU head-score top-kと未完tail保持を
検証する。入力幅とtoken数を制限し、巨大model
allocationなしで後続MLX adapterとのcorrectness比較に使用する。

参照実装：
[Transformers 5.16.1 Qwen4-Exp](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)

MLX 0.31系の小型primitive fixtureは通常のmacOS terminalで実行する。workerは128 byteの入力tensorから
Gated ResidualとQSA selectorを計算し、controllerがCPU oracleとの差の最大値だけを保持する。model weight、
生成本文、tensor値はreportへ保存しない。このfixtureはallocatorのpeak memoryを測定せず、実model RSS gateの
代用にはしない。

```bash
python3 -m vllm_apple qwen4-mlx-fixture \
  --python-executable /path/to/mlx-0.31-venv/bin/python
```

Metal deviceを取得できないsandboxでは終了code 2でfail closedする。通常terminalで`passed=true`になっても、
Qwen4 model登録、weight mapping、cache、実model semantic qualificationが完了するまではbackend capabilityを
表明しない。

公式safetensors indexはweightを開かず、text、MTP、Visionのmode別mappingを検証できる。indexは4 MiB、
16,384 entries、tensor名1 KiBに制限し、shard名のpath traversalを拒否する。

```bash
python3 -m vllm_apple qwen4-weight-map-inspect \
  --model-metadata /path/to/Qwen3.8-Flash-Next \
  --index /path/to/Qwen3.8-Flash-Next/model.safetensors.index.json \
  --mode text --mode mtp --mode vision
```

公式BF16 indexでは1,658 required entries、131 shards、359,999,963,128 artifact bytesが完全一致する。
reportは不足名を最大32件に制限し、tensorをloadしない。変換済みMLX artifactは同じcommandで変換後indexを検査し、
mappingが異なる場合は専用schemaを追加してから認定する。

cache/state契約はGDN recurrent/conv、QSA KV/indexer/block tail、PLE n-gram/conv tailをconfig fingerprintへ
結び付ける。固定9-token fixtureを一括prefill、4+2+3 segmented prefill、1-token decodeで処理し、token chain、
tail、block境界が完全一致することだけを保存する。token IDとtensor値は保存しない。

```bash
python3 -m vllm_apple qwen4-cache-fixture \
  --model-metadata /path/to/Qwen3.8-Flash-Next
```

Qwen専用workflowはmodel load前にweight map、conversion plan、cache fixtureの3つを実行する。これらはconfig
fingerprintとindex digestの一致をpromotion bundleで再検証し、一部だけの証跡や改変されたcache証跡を拒否する。

変換前には同じindexからcomponent分類とstreaming scheduleを生成する。公式indexの全1,658 tensorをGDN、QSA、
Gated Residual、MoE、PLE、Vision、MTP、embedding/headへ分類し、未分類tensorが1件でもあれば停止する。

```bash
python3 -m vllm_apple qwen4-conversion-plan \
  --model-metadata /path/to/Qwen3.8-Flash-Next \
  --index /path/to/Qwen3.8-Flash-Next/model.safetensors.index.json \
  --mode text
```

planはsource/destination shardを各1つだけ開き、MoEをon-demand expert、PLEをpartitioned lookup、Vision/MTPを
mode別optional componentとして扱う。現段階ではtensor dataをload・変換せず、source tensor名を保持したMLX adapter
向けscheduleだけを生成する。plan ID、config fingerprint、index SHA-256はweight/cache証跡とともにpromotion bundleへ
bindingされる。

実weightを扱う前処理には、tensorをdecode・量子化せずsource artifactを安全な作業領域へ複製するbounded shard
stagerを利用できる。8 MiB固定bufferでsource/destination shardを各1つだけ開き、temporary fileへ書き切って
`fsync`した後にatomic置換する。出力先はprivate directoryでなければならず、sourceと親子関係にできない。

```bash
python3 -m vllm_apple qwen4-shard-stage \
  --source /path/to/Qwen3.8-Flash-Next \
  --output /path/to/private-qwen4-stage \
  --maximum-output-bytes 370000000000 \
  --mode text \
  --execute
```

中断後は同じ引数へ`--resume`を追加する。checkpointのplan ID、file size、SHA-256が一致したshardだけを再利用する。
`--execute`を省略すると何も書き込まない。このstagerはtensor名とshard内容を保持するidentity-preserving層であり、
production MLX adapterまたは量子化器はmanifest検証済みartifactを別工程で入力にする。

staging後はadapterを構築する直前に全shardを再検証する。manifestにないfile、欠落file、config/indexとplanの不一致、
shardのsizeまたはSHA-256不一致はすべて拒否される。

```bash
python3 -m vllm_apple qwen4-stage-verify \
  --stage /path/to/private-qwen4-stage \
  --maximum-artifact-bytes 370000000000 \
  --mode text

python3 -m vllm_apple qwen4-adapter-contract \
  --stage /path/to/private-qwen4-stage \
  --maximum-artifact-bytes 370000000000 \
  --mode text
```

adapter contractは検証済みplan/config/indexへbindingされ、component policyとshardごとのactive entry数だけを出力する。
text-onlyではVision/MTP entryを`skipped_optional_entries`へ分離する。tensor dataのloadやMetal allocationは行わず、
後続production adapterが処理してよいshard/component境界を固定する。

次にsafetensors headerだけを読み、indexとのtensor名完全一致、dtype、shape、data offsetを検証する。

```bash
python3 -m vllm_apple qwen4-adapter-headers \
  --stage /path/to/private-qwen4-stage \
  --maximum-artifact-bytes 370000000000 \
  --mode text
```

headerは既定64 MiB、tensor rank 16、shardあたり16,384 tensorに制限する。重複JSON key、未知dtype、shapeとbyte長の
不一致、重複range、未割当gap、shard外offsetを拒否する。各shardを1つずつ開いてheader範囲だけを読み、weight dataや
MLX/Metal allocatorには触れない。reportにはdtype/rank別件数だけを保存し、tensor名やshape一覧は出力しない。

`vllm_apple.qwen4_tensor_reader.Qwen4TensorReader`は検証済みheader offsetからtensor dataをread-onlyでstreamする
production adapter向け内部境界である。tensor読込前に、同じopen file descriptorを8 MiB chunkで再hashしてstage
manifestと照合する。tensor本体も既定最大8 MiBの`pread`に分割し、常にopen shardを1つへ制限する。読込中にsize、
mtime、inode、deviceが変化した場合は停止する。requested modeで無効なVision/MTP tensorはdata read前に拒否する。

readerはraw bytesをMLX arrayへ変換しない。dtype変換、quantization、device allocationは後続production adapterの
責務であり、その工程でもtensor単位・component単位のmemory ceilingを別途適用する。

`vllm_apple.qwen4_component_loader.Qwen4MemoryAdmission`は、変換後destination array、readerの1 chunk、変換scratchを
加算してからatomicに予約する。global capacityに加えてcomponent別上限を設定でき、並行loadによるovercommitを
data read前に拒否する。BF16、F16、F32のdestination byte数はheader shapeから再計算し、source dtypeのbyte数を
流用しない。

`Qwen4ComponentLoader.open_tensor()`のcontext内だけreservationとchunk iteratorが有効になる。正常完了、変換例外、
途中キャンセルのいずれでもiteratorをcloseして予約を返却する。raw chunkからMLX arrayを生成する後続adapterは、必ず
このlease内で変換とdevice allocationを完了し、lease外へraw iteratorを保持しない。

component policy別の常駐量はbackend allocationなしで事前計画できる。

```bash
python3 -m vllm_apple qwen4-load-plan \
  --stage /path/to/private-qwen4-stage \
  --maximum-artifact-bytes 370000000000 \
  --target-dtype BF16 \
  --scratch-bytes-per-tensor 8388608 \
  --mode text
```

resident componentは全destination bytes、packed MoE expertは`active_experts_per_token / expert_count`、PLE n-gram
tableは最大1 partitionだけをworking setへ計上する。Vision/MTPはrequested modeの場合だけ含める。reportは全storage、
resident working set、最大単一tensor reservationを分離し、modelやMetalをallocateしない。packed MoEの比率計上には
axis-0 slice readerが必要なため、`requires_expert_axis0_slicing`で後続adapterの必須条件を明示する。

packed MoE tensorはshapeの先頭dimensionがconfigの`num_experts`と完全一致する場合だけ受理する。
`Qwen4TensorReader.iter_tensor_axis0_slice()`はexpert行の連続範囲だけをbounded `pread`し、component loaderは
`open_tensor_axis0_slice()`でslice shapeからdestination/source reservationを再計算する。通常のresident tensorを
誤って部分loadしないよう、このcomponent APIはpacked `mixture_of_experts` tensorだけに制限する。load planのpeak
reservationも全packed tensorではなくactive expert slice量を使用する。

MLX変換processとの境界は`vllm_apple.qwen4_conversion_protocol`のABI v1で固定する。requestはstage path、tensor
selector、contract/load plan ID、target dtype、artifact/memory/scratch ceiling、任意のaxis-0 sliceだけを含み、raw
tensor bytesをstdinへ複製しない。responseはshape、output bytes、digest、peak reservationだけを返し、tensor値を
保存しない。

controllerはhelperを別processで実行し、stdoutをmemory captureせずtemporary fileへ受ける。responseは最大16 KiB、
timeoutは既定120秒で、ABI fieldの完全一致、shape×dtype byte数、reservation上限、contract/load plan IDのrequest
bindingを再検証する。helperはcurrent-user所有のregular executableに限定し、symlinkとgroup/world writable fileを
拒否する。現段階ではprotocolとfake helper回帰までを実装済みであり、実MLX workerはこのABIを変更せず後続実装する。

`vllm_apple.qwen4_conversion_worker.execute_qwen4_conversion_request()`はworker側のbackend非依存実行核である。
requestのcontract/load plan IDを信用せず、stageからrequested mode込みで両方を再構築する。一致後にだけmemory
admissionとtensor／expert-slice leaseを開き、converter protocolへbounded chunk iteratorを渡す。converterが全source
bytesを消費しない場合、shapeを変更した場合、output byte数やdigest responseが不正な場合は失敗し、leaseを解放する。

テスト用identity converterでworker lifecycleを固定しているが、これはproduction変換結果として昇格しない。実MLX
converterは同じprotocolへ実装し、leaseの`reserved_bytes`以内でdtype変換と`mx.eval`を完了する必要がある。

`vllm-apple-qwen4-convert-worker`はABI v1を実行するone-shot MLX correctness helperである。BF16はuint16からFP32へ
明示decodeし、F16/F32とともにMLX arrayへ変換して`mx.eval`する。出力は最大16 MiBに制限し、raw input、FP32
decode buffer、target array、digest readbackを保守的に同時memoryへ計上する。必要なscratchをrequestが予約して
いなければMLX import前に拒否する。

helperは変換後arrayを保持せず、binary representationのSHA-256、shape、bytesだけを返すcorrectness用途である。
したがってproduction inference backendではなく、worker/MLX versionごとの昇格証跡に使用する。model residencyを
保持するproduction MLX runtimeは、同じstage/contract/load-plan gateを使う長寿命process protocolとして別途実装する。

`vllm_apple.qwen4_resident_store.Qwen4ResidentStore`は長寿命worker向けのbackend非依存residency lifecycleを提供する。
変換中はsource chunk、scratch、destinationの全予約を保持し、backend evidence合格後に同じreservation IDのまま
destination bytesだけへatomicに縮小する。予約を一度解放して取り直す隙間がないため、並行loadにcapacityを奪われない。

resident resourceはrandom handleで管理し、snapshotへtensor名を保存しない。明示unloadでbackend resourceの解放が
成功した後だけreservationとhandleを削除する。変換失敗後のcleanupも失敗した場合はresourceと全reservationを内部
quarantineへ残し、`retry_quarantined_releases()`が成功するまでmemoryを使用中として計上する。

長寿命worker commandは`vllm_apple.qwen4_runtime_protocol`のABI v1を使用する。load、unload、status、
retry-quarantine、shutdownをoperation別の完全一致schemaで検証し、session ID、request ID、1から連続するsequenceを
必須とする。同じsequenceはcanonical requestが完全一致する場合だけ最大256件のbounded cacheから再送し、内容差替えと
sequence gapを拒否する。

operation errorもsequenceを消費し、本文や例外detailを返さず固定error codeだけを返す。statusはresident/quarantine
件数、component別件数、memory snapshotだけを含み、tensor名を保存しない。shutdown成功後は同一requestの再送だけを
許可し、新規commandを拒否する。command serviceとUnix socket transportは分離し、framing異常でservice stateを変更しない。

`vllm_apple.qwen4_runtime_transport.Qwen4RuntimeUnixServer`はABI v1を4-byte network-order length prefix付きJSON frameで
公開する。request/responseは各16 KiB、1 connectionは最大1,024 commands、idle readは既定30秒に制限する。
socket directoryはcurrent-user所有かつ`0700`相当、socketは`0600`に固定し、macOS `LOCAL_PEERCRED`またはLinux
`SO_PEERCRED`でcurrent-user clientだけを許可する。

既存pathやsymlinkは削除して再利用しない。serverがbindしたsocketのdevice/inodeを記録し、close時に同一identityの
current-user socketだけをunlinkする。不正length、重複JSON key、途中EOF、command上限超過ではsequenceを進めず接続を
閉じる。隔離環境ではfilesystem上のAF_UNIX bindがEPERMになるため、socketpairによるframing/peer試験とmock bindによる
permission契約をCIで実行し、実bind smokeは通常macOS terminalで行う。

`vllm_apple.qwen4_runtime_worker.Qwen4RuntimeWorker`は、検証済みreader、memory admission、resident store、command
service、Unix transportを一つのlifecycleへ構成する。backendはprotocolで注入するため、fake backendによる実機不要の
composition試験とproduction MLX backendを同じ制御経路で利用できる。

random session IDはstdoutやreportへ出さず、current-user private directoryのcredential fileへ`0600`で保存する。
temporary fileの`fsync`後、hard-linkでatomic no-clobber publishするため、同名fileが競合した場合は上書きせず起動を
失敗させる。終了時は作成時のdevice/inodeと一致するcurrent-user regular fileだけを削除し、差替え済みcredentialを
誤削除しない。server起動失敗時もcredentialを同じ規則で回収する。

大容量Apple Silicon runnerには`self-hosted`、`macOS`、`ARM64`、`vllm-metal`に加えて
`large-memory` labelを設定する。GitHub Actionsの
`Qwen Flash Next text-only qualification`を手動実行し、runner上のlocal model path、backend
executable、artifactの正確なbyte数、load前resident推定値を指定する。

workflowはmodel loadより先にUnified Memoryとdisk stagingを判定し、text-only capability、
三言語quality smoke、TTFT、TPOT、tokens/sec、peak RSS、30分memory stabilityを検証する。
reportにはmodel identifierが含まれるため、artifact uploadは既定で無効である。
model treeはload前に8 MiB chunkのstreaming SHA-256 manifestをprivate directoryへ生成し、
qualification終了後に再検証する。試験中に同じpathのweightやconfigが差し替わった場合は認定を失敗させる。
manifestは相対file名を含むため、GitHub Actions artifactにはuploadしない。
配布元の署名済みmanifestがある場合は、`integrity-manifest`、`integrity-signature`、
`integrity-trusted-ca`、`integrity-signer-sha256`をすべて指定する。このmodeでは一時manifestを
信頼の根拠にせず、load前とqualification後の両方でCA chain、signer certificate identity、署名、
model treeを再検証する。4入力の一部だけを指定したrunはmodelをloadする前に拒否する。
### Generative model artifact inspection

Inspect downloaded image/video model structure and exact component sizes without importing the
backend, loading weights, or allocating Metal memory:

```bash
python3 -m vllm_apple inspect-generative-artifact models/Z-Image-Turbo-MLX-4bit
python3 -m vllm_apple inspect-generative-artifact models/Qwen-Image-2512-4bit
```

The report distinguishes Diffusers, MLX Diffusers conversions, and MFLUX layouts. Its
`memory_fit_evaluated` field remains `false`: artifact bytes are not a substitute for measured
peak Unified Memory, so run the corresponding backend readiness and qualification stages before
generation.

MFLUX support can be inspected without importing MLX or allocating Metal:

```bash
python3 -m vllm_apple mflux-generative-readiness \
  --python /path/to/mflux-venv/bin/python3 \
  --model models/Qwen-Image-2512-4bit
```

Only a report with a compatible `mflux` artifact layout may reach the one-shot
`vllm-apple-mflux-worker`. An MLX-tagged checkpoint is not assumed to be MFLUX-compatible.

MLX-Gen 0.33.1 exposes the Z-Image Turbo route, but the downloaded
`mlx-community/Z-Image-Turbo-MLX-4bit` Diffusers conversion is not an MLX-Gen runtime package.
It reaches the text encoder with missing quantized-layer metadata and fails with incompatible
matrix shapes. The readiness command therefore rejects `mlx-diffusers-conversion` before model
load even when the backend supports Z-Image:

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-generative-readiness \
  --python .venv-mlx-gen/bin/python \
  --model models/Z-Image-Turbo-MLX-4bit
```

Keep that artifact unchanged. Create a separate MLX-Gen package from the upstream model; this
command may download source weights and must be run only after disk and Unified Memory admission:

```bash
.venv-mlx-gen/bin/mlxgen prepare \
  --model Tongyi-MAI/Z-Image-Turbo \
  --path models/z-image-turbo-mlx-gen-4bit \
  --quantize 4
```

Re-run readiness against the new directory. A qualifying package must identify the Z-Image Turbo
base model, contain 4-bit metadata, use the native `mlx-gen` saved-weight layout, and run on a
backend exposing both `mlxgen` and `mflux-generate-z-image-turbo`. The isolated worker pins
`--base-model Tongyi-MAI/Z-Image-Turbo`; without this binding the generic router selects the
non-Turbo path. Z-Image also rejects fewer than two inference steps before weight loading.

After readiness passes, run the M4/32GB minimum profile with two isolated workers. The prompt and
generated images are not retained:

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/z-image-turbo-mlx-gen-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 8 \
  --width 512 --height 512 --steps 9 --samples 2 \
  --private-root qualification-private/z-image-turbo \
  --report qualification-results/z-image-turbo-mlx-gen-4bit-512.json
```

The Apple M4/32 GiB qualification completed with MLX-Gen 0.33.1 and a locally prepared
5,902,985,857-byte int4 artifact. Both independent 512x512, 9-step samples reported normal memory
pressure and fair thermal state. Maximum effective resident memory was 5,627,119,126 bytes; median
wall time was 104,226 ms. The report is stored at
`qualification-results/z-image-turbo-mlx-gen-4bit-512.json`; prompts and generated images were not
retained. A 9 GiB estimate is rejected before model load by this machine's current admission ceiling,
so the measured baseline uses an 8 GiB estimate.

The M4/32GB FLUX.2 Klein Base 9B 4-bit baseline uses MLX-Gen 0.33.1, `--low-ram`,
512×512, batch one, and 20 steps. Two independent workers completed with normal memory
pressure and a maximum effective resident value of 7,761,057,912 bytes. Effective resident
is the larger of process peak RSS and the MLX allocator peak. The private report is written to
`qualification-results/flux2-klein-base-9b-4bit-512.json`; prompts and generated images are not
retained.

Run the complete repeated qualification through the supported CLI (the prompt is internal and is
never accepted on argv or retained):

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 \
  --samples 2
```

The report binds the measurement to the SoC, GPU core count, total Unified Memory, backend
version, artifact format and byte count, quantization, license, and base-model identity.

Verify a saved report against the current Mac, backend environment, and exact local artifact:

```bash
.venv-mlx-gen/bin/python -m vllm_apple generative-report-verify \
  qualification-results/flux2-klein-base-9b-4bit-512.json \
  --model models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python
```

After the 512 baseline passes, resolution may be promoted one axis at a time by binding the
new plan to that baseline report. On the M4/32GB host, the 768×768, batch-one, 20-step profile
completed in two independent workers with normal memory pressure. Its maximum effective
resident value was 10,886,404,598 bytes; median wall time was 586,425.63 ms. Both samples ran
under fair thermal state. The verified private report is
`qualification-results/flux2-klein-base-9b-4bit-768.json`, and no prompt or generated image is
retained.

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 \
  --width 768 --height 768 --steps 20 --samples 2 \
  --baseline-report qualification-results/flux2-klein-base-9b-4bit-512.json \
  --report qualification-results/flux2-klein-base-9b-4bit-768.json
```

Longer stability qualification keeps the 768 workload unchanged and promotes only the isolated
sample count from two to four. The CLI requires both the passed 768 report and its 512 parent,
validates the promotion chain, and records `sample_count_4` in the hashed plan. A partial run
cannot pass this plan.

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 \
  --width 768 --height 768 --steps 20 --samples 4 \
  --baseline-report qualification-results/flux2-klein-base-9b-4bit-768.json \
  --promotion-parent-report qualification-results/flux2-klein-base-9b-4bit-512.json \
  --report qualification-results/flux2-klein-base-9b-4bit-768-stability-4.json
```

On the M4/32GB host all four workers completed. Maximum effective resident was
10,886,420,556 bytes and median wall time was 738,238.36 ms. Peak residency varied by less
than 0.001%, all thermal samples were `fair`, and no private content was retained. The fourth
sample reached memory pressure `warning` and took 1,050,063.47 ms. The profile therefore
qualifies repeated 768 execution, but it is not evidence for immediate resolution promotion;
the next gate must wait for pressure recovery and require an all-`normal` baseline.

The runner now probes host memory pressure between every isolated sample and requires two
consecutive `normal` observations before starting the next worker. Polling is bounded by
`--recovery-timeout` (300 seconds by default) and fails closed instead of waiting forever;
`--recovery-poll` defaults to five seconds. Resolution and four-sample promotions reject a
baseline containing `warning`, `critical`, or `unknown`, even when that baseline otherwise
passed. Consequently, the four-sample report above documents stable 768 operation but cannot
authorize a 1024 run because its final sample recorded `warning`.

The recovery-gated repeat started with 15,011,823,616 available bytes and completed all four
768×768 workers with `normal` memory pressure and `fair` thermal state. Maximum effective
resident was 10,886,404,598 bytes, median wall time was 634,075.89 ms, and the peak spread
remained below the 25% stability ceiling. The strict-verified report is
`qualification-results/flux2-klein-base-9b-4bit-768-stability-4-recovery.json`. It retains no
prompt or image and is suitable as the all-normal baseline for planning—not yet executing—the
next resolution tier.

The 1024 tier binds both required stages before loading the model: the all-normal four-sample
768 report and the original 512 root. Their report plan hashes are combined into a deterministic
chain digest stored in the 1024 plan. Only resolution changes; steps, frames, batch size, artifact
identity, backend, and hardware provenance remain fixed.

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 \
  --width 1024 --height 1024 --steps 20 --samples 2 \
  --baseline-report qualification-results/flux2-klein-base-9b-4bit-768-stability-4-recovery.json \
  --promotion-parent-report qualification-results/flux2-klein-base-9b-4bit-512.json \
  --report qualification-results/flux2-klein-base-9b-4bit-1024.json
```

On 2026-09-08 both parent reports passed strict verification, but the first 1024 execution attempt
was rejected before model load: the 10 GiB estimate was 10,737,418,240 bytes while the dynamic hard
ceiling was 10,501,027,267 bytes. Do not lower the estimate to bypass admission: the verified 768
baseline already reached 10,886,404,598 bytes. Retry the same command only after host available
memory has recovered enough to preserve the emergency margin. The rejected attempt loaded no model
and produced no image or qualification report.

After memory recovered, the same promotion chain passed admission with a 13,707,998,659-byte hard
ceiling. The first isolated worker then ran for approximately 18 minutes and exited with status 1;
the runner did not start sample two or retain an image/report. At that point the generic subprocess
adapter discarded worker stderr, so the exit could not be classified further. The adapter now drains
stderr concurrently into a 4 KiB tail and accepts only an exact bounded structured error code from
the MLX-Gen worker. Arbitrary backend stderr is never copied into the qualification error.

A diagnostic-enabled retry started with a 13,661,173,187-byte hard ceiling and again stopped during
sample one, this time reporting `memory_error`. MLX-Gen contains no explicit Python `MemoryError`
raise on this route; the project worker's runtime ceiling check is the only such raise site. The M4/
32 GiB qualification therefore records 1024 as unsupported by the current profile and retains 768
as the verified maximum. A future low-cache retry must add the cache limit to the hashed profile and
establish a new 512 root before promotion; changing it only at 1024 would invalidate the one-axis
comparison.

The first bounded optimization profile fixes `--mlx-cache-limit-gb 0.25` into the distinct
`flux2-klein-9b-base-low-cache` candidate identity. This prevents ordinary FLUX.2 reports from
authorizing low-cache promotions even though the artifact and backend provenance are identical:

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 --mlx-cache-limit-gb 0.25 \
  --width 512 --height 512 --steps 20 --samples 2 \
  --private-root qualification-private/flux2-klein-low-cache-512 \
  --report qualification-results/flux2-klein-base-9b-4bit-low-cache-512.json
```

Both samples passed with normal memory pressure and fair thermal state. Maximum effective resident
was 7,760,992,758 bytes, only 65,154 bytes (0.00084%) below the ordinary 512 baseline. The cache cap
therefore does not materially reduce this workload's peak and is not promoted to 768/1024. A future
optimization must target active transformer attention/MLP or block residency and start a new hashed
512 root rather than reusing either existing chain.

The next profile targets MLX lazy-graph lifetime without modifying the installed MLX-Gen package.
`flux2-klein-9b-base-blockwise` temporarily disables the outer compiled predict and wraps the FLUX.2
double-stream and single-stream block calls inside the isolated worker, materializes every block
output with `mx.eval`, and clears reusable allocator cache after the boundary. MLX forbids `mx.eval`
inside `mx.compile`, so both changes are required for the profile to be valid. The original predict
and block methods are restored even when generation fails. This changes neither model weights nor
transformer math, but it is still a distinct execution strategy and therefore has its own candidate
ID and plan hash. It cannot be combined with the low-cache profile in the same qualification axis.

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 --blockwise-residency \
  --width 512 --height 512 --steps 20 --samples 2 \
  --private-root qualification-private/flux2-klein-blockwise-512 \
  --report qualification-results/flux2-klein-base-9b-4bit-blockwise-512.json
```

Promotion remains closed until this new 512 root passes strict verification with normal memory
pressure. Attention-query or MLP sequence chunking is a later fallback only if the block boundary
does not materially lower effective resident memory.

The first 2026-09-10 launch was rejected before model load because concurrent host use reduced the
dynamic hard ceiling to 3,748,804,035 bytes, below the unchanged 10 GiB resident estimate. It wrote
no qualification report. Do not reduce the estimate to force admission; repeat the command only
after available unified memory recovers.

After memory recovered, an initial implementation failed safely because MLX rejects `mx.eval` from
inside a function transformation. The corrected profile disables only FLUX.2's outer compiled
predict while installed, then completed both formal samples. The strictly verified report is
`qualification-results/flux2-klein-base-9b-4bit-blockwise-512.json`: maximum effective resident was
7,761,057,836 bytes, just 76 bytes below the ordinary profile and 65,078 bytes above low-cache.
Median wall time was 247,814.64 ms; both samples had normal pressure and fair thermal state, and no
private output remained. This profile is not promoted. The next independent root targeted fused-SDPA
query chunking; deeper MLP sequence chunking was deferred because FLUX.2 combines QKV and MLP
projection inside each single-stream block.

The second profile fixes a 512-token query chunk into the distinct
`flux2-klein-9b-base-attention-chunked` identity. It keeps the full key/value sequence for exact
attention semantics, slices a query-dependent mask when present, and materializes each fused-SDPA
chunk. It is exclusive with low-cache and blockwise CLI options:

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 --attention-query-chunk-size 512 \
  --width 512 --height 512 --steps 20 --samples 2 \
  --private-root qualification-private/flux2-klein-attention-chunk-512 \
  --report qualification-results/flux2-klein-base-9b-4bit-attention-chunk-512.json
```

The report passed strict verification with maximum effective resident 7,761,057,836 bytes, median
wall time 261,593.39 ms, normal pressure, fair thermal state, and no retained private output. Peak
memory exactly matched blockwise and was only 76 bytes below ordinary FLUX.2, so it is not promoted.
Because chunk materialization also requires disabling the outer compile, its output hashes match the
blockwise profile but differ from the compiled ordinary/low-cache pair. Treat this as a separate
numeric execution profile rather than bitwise-equivalent evidence. A useful next optimization must
retain the outer compile while reducing the combined QKV/MLP activation or staging transformer
weights at a finer residency boundary.

The compiled MLP experiment registers only the expansion `nn.Linear` instances created by FLUX.2:
the double-stream feed-forward `linear_in` and single-stream combined `to_qkv_mlp_proj`. Their
Python object IDs are held only for the worker lifetime, so module nesting, quantized weight keys,
and all unrelated linear layers remain unchanged. Inputs longer than 512 tokens are split on the
sequence axis and concatenated inside the normal outer compiled graph:

```bash
.venv-mlx-gen/bin/python -m vllm_apple mlx-gen-image-qualification \
  models/flux.2-klein-base-9b-4bit \
  --python .venv-mlx-gen/bin/python \
  --resident-gib 10 --mlp-sequence-chunk-size 512 \
  --width 512 --height 512 --steps 20 --samples 2 \
  --private-root qualification-private/flux2-klein-mlp-chunk-512 \
  --report qualification-results/flux2-klein-base-9b-4bit-mlp-chunk-512.json
```

The strictly verified report passed with maximum effective resident 7,761,057,912 bytes and median
wall time 248,483.98 ms. Both samples had normal pressure, fair thermal state, and no retained private
output. Peak and per-seed output hashes exactly match the ordinary compiled profile; therefore this
isolated projection chunking is bitwise-compatible but does not reduce the 512 peak and is not
promoted. Cache, block, fused-SDPA, and expansion-workspace experiments have now excluded the main
transient candidates at this resolution. The next feasibility work must target weight residency or
streaming load without changing installed MLX-Gen weight keys; it must not unload a block while a
compiled graph may still reference its arrays.

The current MLX-Gen loader cannot safely implement block residency as an application-side patch.
Prepared shards are merged through `mx.load`, the complete component tree is assigned by
`model.update`, and `CompiledPredictCache` documents that compiled functions close over weight
arrays as constants. Releasing or replacing a block before dropping and rebuilding that graph can
retain stale arrays or execute against invalid state.

Readiness therefore exposes a non-loading `weight_block_residency` feasibility result. Eligibility
requires all four contracts: incremental block loading, a safe release barrier, compiled-graph
rebind, and stable weight keys. The current integration reports the first three as exact blockers
and remains ineligible while preserving the existing stable keys. A future MLX-Gen streaming ABI
must satisfy this gate before a new candidate or 512 qualification root is added; the application
must not infer support from version number alone.

## Homebrew backend identity and candidate qualification

Homebrew's local `Library/Homebrew/cleaner.rb::clean_python_metadata` intentionally
removes Python `RECORD` files and sets `INSTALLER` to `brew`. Missing RECORD alone
is therefore not evidence of a damaged environment. Do not regenerate fabricated
package ownership records or run pip over the managed Cellar to satisfy the probe.

The fingerprint worker accepts this case only for brew-managed distributions in
an isolated virtual environment (`include-system-site-packages = false`). It
inventories the entire environment, including unlisted files, configuration,
launchers and distribution metadata, excluding bytecode caches. It rejects
external file symlinks except the interpreter, directory symlinks, external `.pth`
search paths, nonregular files, more than 100,000 entries or 32 GiB of file data.
The existing 120-second worker timeout applies; inventory changes during scanning
are rejected. This is a local identity check, not package provenance or signing.

[The real inventory probe](evaluation/homebrew-backend-fingerprint-2026-09-26.json)
found 161 distributions, 156 without file inventories, and produced equal digests
on two independent runs. The installed Homebrew environment was not modified.

`qualify-model --backend-kind mlx_lm --candidate-mlx-lm-version 0.32.0` permits
qualification of that exact installed version outside the verified version matrix.
It does not suppress other compatibility failures, change the normal `serve`
version gate, or certify every model supported by that MLX-LM release.

日本語：HomebrewによるRECORD削除は正常な管理処理です。環境を変更せず、brew管理の分離venv全体を走査してidentityを検証します。候補版の指定は認定試験だけに適用し、通常起動の対応版を自動で広げません。

简体中文：Homebrew删除RECORD属于正常管理行为。无需修改环境，可扫描由brew管理的隔离venv来验证身份。候选版本选项仅用于验证测试，不会自动扩大常规启动的支持版本范围。

Reproduce the Homebrew candidate run (requires the local model and Metal access):

```bash
.venv/bin/python -m vllm_apple qualify-model models/gemma-2-2b-it-4bit \
  --backend-kind mlx_lm \
  --backend-executable /opt/homebrew/opt/vllm-metal/libexec/bin/mlx_lm.server \
  --candidate-mlx-lm-version 0.32.0 \
  --max-model-len 1024 --concurrency 1 --duration 1800 --phase-samples 3 \
  --startup-timeout 90 --request-timeout 30 --backend-port 18137 \
  --bind-architecture-evidence --output /private/tmp/gemma2-bound-evidence.json
```

The [bound Gemma 2 report](evaluation/architecture-gemma2-homebrew-bound-2026-09-26.json)
passed 1,800.005 seconds, 6,491/6,491 requests, all three language checks and clean
shutdown. Peak RSS increased 16,629,760 bytes (15.9 MiB), within the fixed 256 MiB
limit. Context 1,024 and concurrency 1 are configuration bounds; the probes use
short text and do not measure long-context KV capacity (`status=unavailable`).
This candidate result does not automatically promote MLX-LM 0.32.0 into the
normal startup version matrix.

A separate `inspect-model --architecture-evidence` invocation accepted the saved
report and returned `runnable=true`, `qualification=text_smoke_30min`; both reports
passed their JSON schemas. See the [inspection result](evaluation/architecture-gemma2-homebrew-inspection-2026-09-26.json).
This is architecture evidence acceptance; normal `serve` version checks still apply.

## Evidence-gated MLX candidate startup

`serve --architecture-evidence <report>` now permits an MLX-LM installation outside
the verified release matrix only after its local text evidence passes all identity,
age and workload-bound checks. The sole allowed compatibility issue is
`mlx_lm_version_outside_verified_matrix`; additional issues, missing capabilities
and memory admission failures still prevent backend construction. vLLM-Metal does
not receive this exception. No `--skip-backend-check` flag is needed for this path.

Any runtime source change invalidates the older report. The historical report and
inspection remain evidence for their original source identity, not the modified
daemon. Never rewrite a historical identity to make it pass; run qualification again.

日本語：有効な証跡が一致するMLX構成だけを通常起動で許可します。旧証跡はコード変更後に失効し、再認定が必要です。

简体中文：常规启动仅允许与有效证据一致的MLX配置。代码变更会使旧证据失效，必须重新验证。

The bounded real HTTP check is reproducible with:

```bash
.venv/bin/python scripts/probe_evidence_managed_serve.py \
  --model models/gemma-2-2b-it-4bit \
  --backend-executable /opt/homebrew/opt/vllm-metal/libexec/bin/mlx_lm.server \
  --evidence /private/tmp/gemma2-bound-evidence.json \
  --output /private/tmp/gemma2-managed-serve.json
```

It uses unprivileged loopback ports, leaves backend compatibility checks enabled,
checks readiness, repeated greedy generation, stream equality and English/Japanese/
Simplified Chinese quality, and terminates the process group on timeout. The report
contains digests and booleans, not generated text.

### Managed startup result (2026-09-26)

After the daemon change, the historical evidence was rejected with
`architecture evidence identity mismatch` (CLI exit 2). A
[fresh bound qualification](evaluation/architecture-gemma2-homebrew-serving-bound-2026-09-26.json)
then passed 1,800.22 seconds and all 5,995 requests, with RSS peak growth of
18,841,600 bytes (17.97 MiB) and unchanged identities.

The [managed HTTP probe](evaluation/architecture-gemma2-homebrew-managed-serve-2026-09-26.json)
used that evidence with backend checks enabled. Readiness, greedy repeat/stream
equality, all three language checks and clean process-group shutdown passed.
This is a short frontend HTTP check following a direct-backend 30-minute soak; it
is not a 30-minute managed frontend soak, long-context test or general version promotion.
The applicable limits remain context configuration 1,024 and concurrency 1.

日本語：新しい30分証跡と通常serveのHTTP検証が合格しました。互換性チェックのスキップは不要で、対象は一致するモデル・backend・runtime・hardwareと設定範囲に限定されます。

简体中文：新的30分钟证据与常规serve的HTTP验证均已通过，无需跳过兼容性检查。适用范围仅限匹配的模型、后端、运行时、硬件及配置限制。
