# vLLM-Apple Runtime Roadmap

品質と持続的な安定性を守りながら、Apple Siliconで実行経路を最適化する。

**整理日：2026-10-17** · [状況一覧](#overview) · [直近の更新](#updates) · [段階別計画](#plans) · [環境待ち](#environment) · [検証履歴](#history)

> 実装の完了と、実モデル・性能・長時間安定性の認定は別に管理します。

🟢 [Done] Strata要求負荷の原因集計とCPU帰属診断を追加（閾値維持）。 / Added request-load diagnosis and CPU attribution without changing thresholds. / 新增请求负载原因分析与CPU归属诊断，保持阈值。 [記録 / Evidence / 记录](STRATA-INTEGRATION.md)

🟠 [Next] 両campaignの全方式で低負荷・変動5%以下を再検証。 / Revalidate quiet-host conditions and ≤5% spread across both campaigns. / 重新验证两个campaign全部方式的低负载与≤5%波动。

<a id="overview"></a>

## 状況一覧 / Overview / 状态概览

| 状態 | トラック | 次の到達点 |
|---|---|---|
| 🟢 [Done] | P0 · 比較基盤 | 限定条件の基準・経路監査を維持 |
| 🟠 [Next] | P1 · 標準text・安定性 | 長時間SLO、メモリ、障害回復の認定 |
| 🟠 [Next] | P2 · Batching・KV | 数値一致、tail latency、goodputの検証 |
| 🟠 [Next] | P3 · 実測最適化 | 広い品質scopeとE2E改善を確認して採用 |
| 🟠 [Next] | P4 · 機種別選択・配布 | 前提gate、24時間認定、復旧と配布 |
| 🟢 [Done] | Strata · opt-in実装 | 共有予算・4方式・server接続、CPU／Metal cache検証済み |
| 🟠 [Next] | Strata · 性能認定 | startupと要求を分け、全方式の低負荷比較を継続 |
| 🟠 [Next] | R0 / L0 · RAG・固定LoRA | 実モデル品質・context予算・adapter互換性 |
| 🔴 [Later] | R1 / L1 / RL2 | 取り込み、検索、学習、複数adapter、統合認定 |
| ⭕️ [Pending] | 追加実機・artifact・署名環境 | 必要な環境が整った条件から再開 |

<details>
<summary>進捗記号 / Status legend / 状态说明</summary>

| 記号 | 日本語 | English | 简体中文 |
|---|---|---|---|
| 🟢 [Done] | 現在のコードに実装済み | Implemented in the current codebase | 已在当前代码实现 |
| 🟠 [Next] | 優先度の高い未完了作業 | High-priority unfinished work | 高优先级未完成工作 |
| 🔴 [Later] | 前提作業の後に進める計画 | Planned after nearer steps | 前置工作完成后推进 |
| ⭕️ [Pending] | 開発環境では検証できず保留 | Awaiting a test environment | 等待可验证的环境 |

検証条件と完了基準は[ステータスと完了条件](#ステータスと完了条件)を参照してください。

</details>

<a id="updates"></a>

## 直近の更新 / Recent updates / 最近更新

### P1／P2 · ページングとSLOを実モデル負荷で同時観測 · 2026-12-01

- 🟢 [Done] 実HTTP比較に `--observe-paging` を追加。長文＋短文の各ペア前後でOSのpageout／swap-in／swap-outを観測。SLOは既存P1基準（長文TTFT10秒・完了20秒、短文TTFT5秒・完了10秒）で要求ごとに記録する。品質／再利用の合格とSLO合格を別項目として出力。
- 🟢 [Done] Gemma 2の3言語・長短混在負荷を独立workerで3campaign比較（2回目は方式順を反転）。144要求が算術品質・SLOに合格し、72窓すべてのページング観測が取得できた。関連21 tests合格。[集計・制約](evaluation/p2-paging-slo-summary-2026-12-01.json)。
- 🟢 [Done] 10窓でいずれかのページング増加を観測。Pageoutsは6窓・計775ページ、Swapinsは5窓・56ページ、Swapoutsは1窓・16ページ。増加あり10窓と増加なし62窓の双方でSLO超過0。超過との関係は結果に変動がないため推定保留。観測はOS全体・長短ペア単位で、個別要求への原因帰属は未検証。
- 🟢 [Done] 各方式の負荷全体の総時間中央値はLRU33.27秒／RuntimeService36.07秒、process J/tokenは0.01516／0.01472。要求群終了後RSSはLRU0.79〜1.29 GB／RuntimeService0.39〜2.02 GBと実行回でも大きく変動。観測費用を含み、model loadとwarmupは窓外。RSSから方式固有の省メモリ効果を認定する追加測定が必要。
- 🟠 [Next] 通常LRUを優先し、低変動のホスト条件と広い品質sliceで比較を継続。受付制御の閾値は、SLO超過と回復を含む追加観測に基づいて判断する。
- ⭕️ [Pending] 大量swap下のSLO関係、device全体のJ/token、長期安定性の認定。

English · Live mixed-language HTTP trials now record OS paging deltas per long/short pair and request-level SLO outcomes. All 144 requests pass quality and SLO across three campaigns. Paging increased in 10 of 72 windows, with no SLO violations in either group. Association with violations remains unidentifiable in this sample. Normal LRU stays preferred pending broader and lower-variance evaluation.

简体中文 · 实际多语言HTTP负载现按长短请求对记录OS分页差值，并逐请求记录SLO。三个campaign的144项请求均通过质量与SLO检查。72个窗口中10个出现分页增长，两组均无SLO超限，因此暂不能估计与超限的关系。普通LRU继续优先，后续扩展质量及低波动验证。

### P1 · swap／pageoutの増加率診断 · 2026-12-01

- 🟢 [Done] `vllm-apple memory-activity --interval 1` を追加。共通のvm_stat取得からPageouts／Swapins／Swapoutsの差分とbytes/secondを返す。観測間隔は0.1〜5秒。取得時間の中点をmonotonic clockで推定する。
- 🟢 [Done] 有効な増加0、取得不能、カウンタ巻き戻り、ページサイズ変更を区別。取得不能時のCLI終了codeは1、無効な間隔は2。利用可能メモリ取得も同じparserを再利用する。
- 🟢 [Done] 実機の約1.075秒観測は全3指標で増加0。関連15 tests合格、全Python回帰1,649件成功（46 skip、OpenSSL 3明示）。[計測・検証記録](evaluation/os-paging-rates-2026-12-01.json)
- 🟠 [Next] このOS全体の診断を負荷比較と合わせて集め、swap増加とSLO超過の関係を確認する。受付制御への接続時は観測失敗・回復条件・誤拒否も検証する。
- ⭕️ [Pending] 実OS圧力下の故障注入、GPU性能・エネルギー効果、長時間SLO認定。

English · A bounded memory-activity CLI reports pageout and swap deltas and byte rates. Missing observations and resets stay explicit; valid zero rates remain available. Live sampling and all 1,649 Python tests pass with 46 skips. Admission-policy integration awaits workload evidence.

简体中文 · 新增有界memory-activity命令，报告pageout和swap差值及字节速率。明确区分缺失观测、计数器重置与有效零值。实机采样及1,649项Python测试通过，46项skip；受付策略接入等待负载证据。

### P1 · 利用可能メモリ0の誤判定を修正 · 2026-12-01

- 🟢 [Done] vm_statの正常な0ページ観測を取得失敗から区別。利用可能量0を保持し、MemoryInfoがcriticalを返す。従来は0がNoneへ変わり、物理メモリの50%という代替推定に置き換わっていた。
- 🟢 [Done] ページサイズ0・主要カウンタ欠落を検出し、PermissionErrorなどのOS取得例外も既存の取得不能経路へ渡す。正常な0と不完全な出力をCPU回帰で区別した。
- 🟢 [Done] 関連11 tests合格、通常状態の実vm_stat読み取り成功。全回帰再実行1,645件成功（46 skip、OpenSSL 3明示）。初回のdaemon起動待ち1失敗・process group終了権限1エラーは個別2試験と全回帰再実行で再現せず、初回の失敗情報も[保存](evaluation/memory-zero-availability-2026-12-01.json)。
- 🟠 [Next] swap／pageoutの時間差分計測と、メモリ圧力・受付判定との接続を検討する。累積値からの差分、再起動／巻き戻り、観測失敗、回復条件を先に検証する。
- ⭕️ [Pending] 実OSのメモリ逼迫下でのSLO・GPU性能・エネルギー認定。今回の0ページ観測は模擬入力による回帰検証。

English · A valid zero-available-page observation now remains zero and produces critical pressure. Invalid page size and incomplete counters remain unavailable observations, and OS read errors use the fallback path.

简体中文 · 有效的可用页数0现在保持为0，并返回critical压力。无效页面大小与缺失计数器视为观测不可用，OS读取错误进入既有回退路径。

### P1 · 圧力フィードバックの失敗回復 · 2026-12-01

- 🟢 [Done] 提案の動的メモリ圧力対応を既存のdispatch通知・RuntimeService・scheduler経路と照合。通知の適用に失敗した時は未適用として保持し、同じ圧力の次の通知を再び処理する。適用成功後にlast_pressureとnotificationsを更新する。
- 🟢 [Done] callbackの適用を直列化し、適用中もsnapshotの読み取りを維持。失敗後の同一通知再処理、成功後の重複抑制、warning→criticalの適用順をCPU回帰で確認。既存のdispatch通知経路で適用成功を追跡する。
- 🟢 [Done] 全Python回帰1,643件成功（46 skip、OpenSSL 3明示）。[検証記録](evaluation/pressure-notification-recovery-2026-12-01.json)。
- 🟠 [Next] swap／pageoutの時間差分を既存のメモリ受付判定へ接続できるか調査する。累積カウンタの増加率と回復条件を測定してから受付制御を検討する。熱・電力モード制御、Core ML／ANE、階層cache、モデル整合性の既存実装も継続評価する。
- 🔴 [Later] kernel融合・tile調整・ANE/GPU間の分担は実モデルの品質、転送・同期費用、総時間とエネルギーを測る候補として扱う。
- ⭕️ [Pending] 今回の障害注入はCPU模擬source。OSの実圧力下での故障回復、長時間SLO、GPU性能とエネルギーの認定は追加検証が必要。

English · Pressure notifications are acknowledged after successful runtime application. Failed transitions can be retried by later identical notifications, and concurrent applications are serialized. CPU regressions cover failure recovery and ordering. Real-pressure and energy qualification remain open.

简体中文 · 内存压力通知在运行时成功应用后才确认。失败后，相同压力的后续通知可再次处理，并串行应用并发通知。CPU回归验证故障恢复与顺序，真实压力和能耗认证仍待验证。

### P2 · snapshotと実行中KVの予算・所有権を修正 · 2026-11-28

- 🟢 [Done] RuntimeServiceの復元APIにconsumeオプションを追加。復元先が独立した作業状態を所有できるP2では保存handleを解放して実行中KVへ所有権を移す。既存呼び出しの既定値はconsume=false。保存前の余分なsnapshotコピーを削減した。
- 🟢 [Done] 一時的なtrimは現在の保存状態を縮小し、将来の保存上限は256 MiBで管理。新prefixの受付前に旧状態を回収して空きを確保する。snapshot側の256 MiB制限も維持。handle照合付きの条件付きdiscardで、同じキーに置き換えられた別の状態の回収を防ぐ。
- 🟢 [Done] 言語切替で保存できなかった[初期失敗](evaluation/p2-budget-reuse-admission-failure-2026-11-28.json)を修正後、独立workerの3campaignを完了。多言語の長文編集＋異なる短文の144要求が品質合格。RuntimeService側は全言語・全反復で初回後の3要求すべてが1,024 token再利用。[集計と制約](evaluation/p2-budget-reuse-summary-2026-11-28.json)
- 🟢 [Done] 負荷全体の総時間中央値は通常LRU17.44秒／修正後RuntimeService16.51秒。process J/tokenは0.02760／0.03117、RSS中央値は約2.016／2.022 GB。RuntimeServiceの保存KVは約252〜253 MB、LRUは約266〜267 MB。KV論理計上とRSSは別系列で扱う。
- 🟢 [Done] 全Python回帰1,641件成功（46 skip、OpenSSL 3明示）。独立作業コピー、復元後handle解放、短文混在、予算縮小、言語切替の保存受付、置換handleの保護を回帰で確認。
- 🟠 [Next] 通常LRUを優先し、RuntimeService方式はopt-inで低変動条件の再測定と実用途品質を進める。今回の時間差は中央値約5.3%だが試行間変動が大きく、J/tokenはLRUが良好。device全体のエネルギーと長期安定性は追加検証が必要。

English · P2 can consume a saved snapshot after restoring an independent working state. Temporary trim no longer reduces future admission capacity, and old snapshots are reclaimed before admitting a new prefix. All 144 mixed-language requests pass across three campaigns with consistent 1,024-token reuse after the first request. Full Python regression passes 1,641 tests with 46 skips. Normal LRU remains preferred pending lower-variance and broader qualification.

简体中文 · P2在恢复独立工作状态后可释放保存的snapshot。临时trim仅整理现有状态，保存上限保持256 MiB，并在接收新前缀前回收旧状态。三个campaign的144项混合语言请求全部通过，首次请求后均复用1,024个token。完整Python回归1,641项通过，46项skip。普通LRU继续优先，后续验证低波动性能、广泛质量及长期稳定性。

### P2 · 通常LRUとRuntimeServiceの直接比較 · 2026-11-28

- 🟢 [Done] 実HTTP比較に `--compare-reuse`、`--reverse`、`--diverse-shorts` を追加。3言語の長文編集と各言語の異なる短文を交互に処理し、方式順を入れ替えた3campaign・144要求が算術品質合格。各workerのmodel／template／dtype namespace一致と両方式の実再利用を確認。[全体集計](evaluation/p2-direct-reuse-summary-2026-11-28.json)
- 🟢 [Done] 各言語8要求の総時間中央値（LRU／RuntimeService）は英語7.82／7.22秒、日本語5.16／7.82秒、简体中文5.81／8.67秒。負荷全体は19.10／23.71秒でLRUが19.5%短い。初回保存を含み、model loadとwarmupは窓外。
- 🟢 [Done] 全体process J/token中央値はLRU0.03541／RuntimeService0.03813。英語単独ではRuntimeServiceが良好であり、LRUが全条件で勝つ結果ではない。RSS中央値はLRU約2.019 GB／RuntimeService約2.017 GB。通常LRUは多くの後続要求で1,158 token、RuntimeServiceは1,024 tokenを再利用したが共有予算調整によるmissも生じた。
- 🟠 [Next] この混在負荷の優先経路は通常P2 LRUとする。RuntimeService方式はopt-inで検証を継続し、重複するsnapshot・KV予算の扱いと境界設定を見直す。英語の実行時間範囲は重なり、J/tokenも変動があるため、用途別の切替は追加実測後に判断する。
- ⭕️ [Pending] 広い回答品質、低変動条件での性能認定、device全体のエネルギーと長期安定性。

English · Direct HTTP comparison of normal LRU and RuntimeService snapshots passes 144 mixed multilingual requests over three campaigns. Normal LRU has lower aggregate median time (19.10 vs 23.71 s) and process J/token (0.03541 vs 0.03813), so it remains the preferred path for this mix. English favors snapshots by median; broader qualification remains open.

简体中文 · 普通LRU与RuntimeService状态快照直接比较，三个campaign共144项多语言长短混合请求通过。LRU的总时间中位数为19.10秒，对照为23.71秒；进程J/token为0.03541，对照为0.03813，因此此负载优先普通LRU。英语单独的中位数更有利于快照，仍需扩展验证。

### P2 · RuntimeServiceと要求処理の状態復元を接続 · 2026-11-28

- 🟢 [Done] opt-inの `--semantic-prefix-cache` を追加。モデル所有threadのKV挿入をRuntimeService.capture_semantic_stateへ、次要求の照合をrestore_semantic_state_from_tokensへ接続。256 token境界で保存し、512 token以上を優先する。
- 🟢 [Done] メタデータ4件・256 MiB、backend snapshot5件・256 MiBに制限。要求前の容量調整を指定予算までの縮小へ修正。短文では保存をskipし、縮小後の予算を超える状態も見送る。model／template／dtype namespaceを維持。
- 🟢 [Done] 独立workerの2campaignで3言語の長文編集と短文を交互に計96要求。全算術品質合格、RuntimeService経由のhitと再利用tokenを確認。総時間中央値は英語13.41→7.90秒、日本語13.56→8.75秒、简体中文13.72→8.69秒。各値は4長文＋4短文で初回保存を含む。
- 🟢 [Done] process J/token中央値は英語0.04537→0.03454、日本語0.04621→0.03189、简体中文0.05058→0.03578。RSSは両方式約2.02 GB。[集計と制約](evaluation/runtime-semantic-summary-2026-11-28.json)／[r2](evaluation/runtime-semantic-r2-2026-11-28.json)／[r3](evaluation/runtime-semantic-r3-2026-11-28.json)。容量調整で全消去していた初期試験も診断用に保存。
- 🟠 [Next] 通常P2 LRUとの直接比較、cache境界と共有予算の調整、実用途品質、長期保持を検証。今回の比較は保存無効baseline、固定順序、算術課題、OS process energy、model load窓外の限定条件。

English · The opt-in P2 owner-thread bridge captures and restores through RuntimeService. Two fresh-worker campaigns pass all 96 mixed long/short arithmetic requests. Median total time improves 35–41%, with lower process J/token and similar RSS. Direct comparison with ordinary P2 LRU reuse and broader qualification remain next.

简体中文 · P2可选路径已通过RuntimeService保存与恢复状态。两个独立worker campaign中的96项长短混合算术请求全部通过。总时间中位数缩短35–41%，进程J/token下降，RSS接近。下一步直接比较普通P2 LRU复用并扩展质量与长期验证。

### 状態再利用 · Gemma 2実モデル比較 · 2026-11-28

- 🟢 [Done] Gemma 2 2B 4bitの実KV状態で最長handleを意図的に失効させ、524 tokenの短い一致状態へ復元。先頭からの計算と交互に3組比較し、全6件の算術回答と各組の生成token列一致が合格。関連CPU回帰17件も合格。[実測](evaluation/semantic-restore-real-2026-11-28.json)
- 🟢 [Done] prefill中央値は先頭2,227.43 ms／復元1,196.34 ms（46.3%短縮）。復元側はsnapshot copy時間を含む。保存状態の作成時間は比較窓外。
- 🟢 [Done] RSS中央値は先頭2,160,410,624 bytes／復元2,160,377,856 bytes。allocator activeは約1.830／1.693 GB、cacheは約2.967／3.103 GB。共有worker・保存状態・allocator cacheを含む観測であり、独立workerのpeak比較は次に行う。
- 🟢 [Done] OSのprocess energy中央値は先頭0.18189 J／復元0.07341 J。prefill＋decodeの生成token当たりは0.04547／0.01835 J（特殊tokenを含む4 token）。device全体の電力範囲は未検証。
- 🟠 [Next] 保存費用を含む複数要求の損益、多言語・編集位置・長さ、独立workerのpeakと長期保持を検証する。初回試験の特殊tokenを含めた品質判定失敗も[保存](evaluation/semantic-restore-real-2026-11-28-initial.json)し、特殊token除外後に再実行した。

English · Real Gemma 2 fallback restores reuse 524 prefix tokens. All six arithmetic outputs and three paired token comparisons pass. Median prefill improves 46.3%. Energy values use OS process accounting; snapshot creation and broad quality qualification remain future work.

简体中文 · Gemma 2真实KV恢复复用524个前缀token。6项算术回答与3组输出token比较通过，prefill中位数缩短46.3%。能耗采用OS进程计量；下一步评估状态保存成本及更广泛的质量与长期内存。

### 状態再利用 · 復元失敗時に短い一致状態へ回復 · 2026-11-28

- 🟢 [Done] 最長一致状態の復元失敗時に無効な状態を回収し、次に長い完全一致境界から復元を試みる。復元失敗ごとに境界を短くし、全候補が失敗した要求だけをmissとして数える。
- 🟢 [Done] 回収の一時失敗は既存の再試行キューへ保持し、短い状態への復元を継続する。CPU回帰で最長状態の失効、短い状態の再利用、解放再試行、全候補失敗を確認した。
- 🟠 [Next] 実モデルで短い状態からの再計算量、応答品質、prefill時間、保持メモリとJ/tokenを比較する。

English · Failed deepest restores now fall back to shorter exact prefixes. Deferred state release preserves retry ownership. Real-model performance and energy evaluation remain next.

简体中文 · 最深状态恢复失败后，尝试较短的精确匹配前缀。释放失败的状态保留在重试队列中。下一步评估真实模型的性能与能耗。

### 状態再利用 · 境界の計算を共有 · 2026-11-12

- 🟢 [Done] 複数の完全一致prefixの照合キーをSHA-256の途中状態から一度の走査で生成する。既存のキー形式を維持し、編集より前の境界だけ一致することを確認した。
- 🟠 [Next] backendの状態復元に接続し、同一入力で品質、prefill時間、保持メモリとJ/tokenを比較する。
- 🔴 [Later] 意味の変化による層の省略、推論と文章化のモデル分離、部分学習は個別に研究する。

English · Exact prefix lookup keys now share one hash pass. Backend integration and inference measurements remain next.

简体中文 · 多个精确前缀的查找键共享一次哈希扫描。下一步接入后端并测量推理。

### 状態再利用 · トークン列からの復元 · 2026-11-12

- 🟢 [Done] RuntimeServiceにトークン列から状態を復元する入口を追加。複数の境界を一度の走査で計算し、同一セッション内で編集前の最深一致状態を選ぶ。
- 🟠 [Next] 実モデルでprefill時間・応答品質・保持メモリ・J/tokenを比較する。モデル振り分けと投機生成は候補ごとの品質と費用を測って判断する。

English · RuntimeService accepts token sequences for exact prefix state restoration. Real-model inference benchmarks remain next.

简体中文 · RuntimeService 可从 token 序列恢复精确匹配的前缀状态。下一步进行真实模型推理评估。

### P1 · 同一生成要求の正常終了とtimeout対照 · 2026-11-06

- 🟢 [Done] 同じworker・プロンプト・seed=11・上限512 tokenで正常終了／100 ms timeoutを交互に各6回比較。各試行前の長文入力算術品質12/12、全ストリーム終端と正常shutdownが合格。20 ms間隔RSS観測と終端後1秒観測を追加。[全記録](evaluation/p1-completion-control-2026-11-06.json)。再現はpost-long probeの `--compare-completion`。
- 🟢 [Done] 応答終端までのRSS増加中央値は正常960 KiB／timeout352 KiB、終端後1秒の追加差分中央値は正常0 KiB／timeout8 KiB。timeoutの追加差分最大112 KiB。最初の正常生成は6,992 KiB増加し、後続正常生成は832〜992 KiB。増加の大部分は応答終端までに観測した。最初の大きな増加は初回生成準備の影響と整合するが、原因の確定には追加対照が必要。
- 🟠 [Next] 正常出力512 tokenに対しtimeoutは中央値1 token。停止方式ごとのRSS増加を生成量で補正し、同じ停止地点の明示cancelを対照に加える。現在の短期結果から一律のcache flushや強制GCを採用する根拠は得られていない。
- ⭕️ [Pending] workerの途中区間でmacOSのエネルギー計上約30.05 Jを取得。長文品質チェックを含み、開始時点も試験途中のため方式別J/tokenは未認定。長時間収束も引き続き検証待ち。

English · Identical generation parameters were tested with normal completion and a 100 ms timeout, six times each. Most RSS growth occurred before stream completion. Median additional growth after one second was 0 KiB and 8 KiB respectively. Arithmetic checks passed 12/12. Output lengths differ, so per-token energy and a causal attribution to stopping remain open.

简体中文 · 同一生成参数下正常结束与100 ms超时各比较6次。RSS主要在流结束前增长，结束后1秒的额外变化中位数分别为0 KiB和8 KiB。算术检查12/12通过。两种方式输出长度不同，每token能耗与停止处理的因果归属仍待验证。

### P1 · 長文直後の区間別RSS観測 · 2026-11-06

- 🟢 [Done] 同一Gemma 2 workerで長文要求後にcancel／timeout／資源API 10回を各6回計測。通常要求の算術品質18/18、cancel／timeout終端、正常shutdownが合格。[記録](evaluation/p1-post-long-2026-11-06.json)。再現入口は `scripts/probe_p1_post_long.py`。
- 🟠 [Next] 各区間のRSS差分は記録のsummaryを参照。cancel／timeout区間には追加の文章生成が含まれるため、次に同じ生成要求の正常終了を対照として停止処理への帰属を調べる。今回の18件は長い入力に対する短い算術回答。
- ⭕️ [Pending] 今回は電気エネルギー取得を接続できておらずJ/tokenは欠測。エネルギー効率の認定と長期資源収束は保留。

English · Eighteen long-input arithmetic checks passed. Six observations per post-request operation isolate resource polling from cancellation and timeout workloads. Normal completion controls and inference energy measurement remain open.

简体中文 · 18项长输入算术检查通过。取消、超时和资源API各测量6次。下一步加入相同生成请求的正常结束对照；推理能耗与长期收敛尚待验证。

### P1 · 応答キューの待機とメモリ安定性の判定 · 2026-11-06

- 🟢 [Done] Gemma 2の応答キューが満杯のとき、読み出しまたはキャンセルの通知で生成側を再開する。キャンセル済みの要求が実行開始と重なった場合も、終端通知が空き枠を待って他の要求を止める問題を修正した。
- 🟢 [Done] 1,024件で満杯のキューを815 ms維持したCPU試験（各方式6回、中央値）で、割り込み起床は16回→1回、読み出しから生成側終了までは45.22 ms→0.13 ms。待機中にOSがこのプロセスに計上したエネルギーは220 µJ→11 µJ。[比較条件と全観測値](evaluation/p1-queue-wakeup-comparison-2026-11-06.json)
- 🟢 [Done] M4・Gemma 2 2B 4bitで算術品質と応答時間は45/45件合格。active cancel後1.085 msでストリーム終端を受信し、queued cancel・timeout・切断後の回復も確認。Metalのバッチattentionは8条件で個別実行と一致（絶対・相対許容差ともに1e-5）。旧Python 3.12.15の実行ファイルが失われていたため、既存MLXパッケージをPython 3.12.16の一時環境から使用した。[実HTTP記録](evaluation/p1-queue-wakeup-http-2026-11-06.json)
- 🟢 [Done] P1の短時間継続試験と30分試験でも、全worker区間の資源判定を総合結果に反映。11月4日の保存記録を再評価し、品質204/204でもRSS未収束なら不合格となることを確認した。
- 🟠 [Next] 11月4日の同じworkerでは、長文4サイクルすべてで通常要求中にRSSが減少した一方、障害試験を含むサイクル全体では増加した（中央値 −664 KiB／+584 KiB）。次は長文直後のcancel・timeout・資源観測を個別に計測する。推論全体のJ/tokenと30分・8時間の安定性は未認定。

English · A full response queue now resumes on drain or cancellation. The isolated stall test reduced median interrupt wakeups from 16 to 1. All 45 Gemma 2 arithmetic and latency checks passed. P1 timed runs now require resource convergence across all worker epochs. Inference energy per token and long-run stability remain open.

简体中文 · 响应队列已满时，读取或取消会唤醒生成线程。独立等待测试中，中断唤醒次数中位数从16次降至1次。Gemma 2的45项算术与延迟检查全部通过。P1定时测试现在要求每个worker运行阶段的资源均收敛。下一步排查RSS增长，并验证整次推理的每token能耗及长期稳定性。

### P1 · 実backendの継続cancel負荷と長時間試験の入口 · 2026-11-04

🟢 [Done] [低負荷時の短時間再試験r2](evaluation/p1-real-cancel-audit-2026-11-04-r2.json)を監査。継続91.884秒、品質・SLO204/204、active／queued cancel・timeout・slow consumer各20/20、最大cancel完了1.497 ms。初期warmup3/3・長文12/12・短文30/30、固定identity・awake・正常shutdownは合格し、runner／worker終了を確認。

🟠 [Next] reportの総合passed=trueでも、必須のall_epoch_resources_passed=falseのためcampaignは不合格。単一workerのRSS後半傾斜29,914,340 bytes/hour、plateau=false。allocator／thread／FD trendは合格、最終registry active=queued=0。90秒の観測から長期漏れの有無は断定しない。30分／8時間は未開始、追加再試行なし。一時heartbeatを終了し、r1の失敗証拠も保持。次は資源収束の原因調査。worker crash／sleep-wakeは今回未検証。

English: The short retry passes 204/204 quality/SLO and 20/20 of each cancellation/timeout/slow-consumer fault, with clean shutdown and unchanged identity. The required all-epoch resource gate fails (RSS slope 29.9 MB/hour; no plateau), despite report passed=true. No long stage or replay; temporary monitoring ends. Investigate resource convergence; this short observation cannot establish a long-term leak.

简体中文：短期重试质量/SLO 204/204，取消、超时及慢consumer各20/20，identity不变并正常停止。但必需的全部epoch资源gate未通过（RSS斜率29.9 MB/小时，未收敛），即使report passed=true也不启动长期阶段或再次重试。结束临时监控，保留r1证据；下一步调查资源收敛，短期观察不能判定长期泄漏。

- 🟢 [Done] 固定Gemma 2の実backendで90秒要求窓（実測123.868秒）を実行。品質51/51、cancel／queued cancel／timeout／slow consumerは各5/5、短期資源・awake・identity・shutdown合格。[解析とraw report](evaluation/p1-real-cancel-analysis-2026-11-04-r1.json)。
- 🟠 [Next] 長文1件TTFT13.681秒で継続SLO50/51、初期warmup2/3のため総合不合格。10 CPUに対しhost load78〜113と同時観測したが根因未確定。30分／8時間は未開始。
- 🟠 [Next] 今回に限り09:00制約解除を受領。15分ごとの一時継続確認を設定し、低負荷2観測後の短時間再試験1回が合格した時だけ単発30分→全gate合格時8時間へ進む。[継続plan](evaluation/p1-real-cancel-continuation-2026-11-04.json)／[現在の試験状態](P1-STABILITY.md#current-status-2026-11-04)。identity不一致・再試験失敗・開始前24時間超過時は停止。

English: Real-backend repeated cancellation/resource recovery passes; one long-request SLO miss prevents long-stage launch. A temporary continuation will retry once under quiet conditions and start the authorized one-off long campaign only after a full short pass. No long-run certification yet.

简体中文：真实backend的重复取消与资源恢复通过；1个长请求SLO超限，因此未启动长期阶段。一时后续任务将在低负载时仅重试1次，短期全部通过后才启动已授权的单次长期试验；尚无长期认证。

### P1 · 子プロセスの完了確認まで資源予約を保持 · 2026-11-04

- 🟢 [Done] process-owned推論でもtimeout／切断後の受付枠・scheduler／入力byte予約をchildの終端応答または実際のprocess終了まで保持。cancel送信・stdout EOFだけでは解放せず、完了callbackはlock外で一度だけ実行する。
- 🟢 [Done] 遅延diagnosticsも受付上限を維持し、送信前サイズ拒否の回復と所有pipeのcloseを追加。CPU子プロセス・HTTPで遅い停止、異常終了、408／切断、予約保持と後続回復を検証。[契約・再現](P1-CANCEL-QUEUE.md#process-completion-and-resource-reservations-2026-11-04)／[検証記録](evaluation/p1-process-completion-2026-11-04.json)。
- 🟢 [Done] 関連32 tests成功。全回帰1,621 tests成功（46 skip、OpenSSL 3明示）。初回のLibreSSL非対応による署名試験1失敗も保存。利用可能なRuff 0.16.5・構文・diff検査成功（指定0.17.3はcache未配置）。
- 🟢 [Done] 追補：childの未実行キューから推論cancelを原子的に取り除き、active処理を待たず終端確認・受付枠回復。キュー待ち時間をdeadlineへ算入し、期限切れdelegateを呼ばない。
- 🟢 [Done] 不正終端・未知error・stdout EOFは完了扱いせず、所有childの実終了後に予約を回収。完了callbackからのcloseでreaderを自己joinしない。HTTP 408後の不正応答注入も含む最終全回帰1,626 tests成功（46 skip、OpenSSL 3明示）、指定Ruff 0.17.3・compileall・diff成功。[追補証拠](evaluation/p1-process-ack-followup-2026-11-04.json)。初期証拠は保持。
- 🟠 [Next] 固定identityで実backendの継続cancel負荷・SLO原因切り分け・30分→8時間認定。今回のCPU試験はGPUメモリ・性能・長時間認定に転用しない。

English: Process-owned requests retain reservations until a valid child terminal response or confirmed exit. Queued inference cancellation acknowledges before active work finishes; queue time consumes the deadline. Invalid replies and EOF require confirmed owned-child exit. Full regression: 1,626 tests, 46 skips; Ruff 0.17.3 passes. Real-backend sustained cancellation and long-run SLO qualification remain next.

简体中文：process所有的请求保留预算，直到合法child终态响应或确认退出。等待推理的取消可在active结束前确认，队列等待消耗deadline。不合法响应及EOF必须先确认所属child退出。完整回归1,626项（46 skip）、Ruff 0.17.3通过；下一步为真实backend持续取消及长期SLO认证。

### P1 · native実処理終了まで資源予約を保持 · 2026-11-02

- 🟢 [Done] native model-ownerのactive要求がtimeout／切断しても、実処理が戻るまでスケジューラ予約と入力byte予算を保持。HTTP handlerの終了だけでは空きへ戻さず、owner完了callbackで一度だけ解放する。
- 🟢 [Done] 待機キャンセルの即時回収を維持し、完了通知はqueue／state lockの外で実行。実HTTPのCPU模擬試験で408／切断→予約維持→owner終了後の解放→後続正常応答を検証。[契約と範囲](P1-CANCEL-QUEUE.md#native-completion-and-resource-reservations-2026-11-02)。
- 🟢 [Done] 全回帰1,617件成功（46 skip）、Ruff 0.17.2／compileall／diff check成功。GPUの実メモリ量・長時間安定性の認定は含まない。
- 🟢 [Done] process-owned engineのcancel acknowledgmentと予約回収は2026-11-04の後続工程で検証。🟠 [Next] 実backendの持続負荷・長時間認定。

English: Thread-owned native requests retain scheduler and input-byte reservations after HTTP timeout/disconnect until the delegate finishes. CPU HTTP tests verify deferred release and recovery; process-owned cancellation and long-run qualification remain next.

简体中文：thread所有的native请求在HTTP timeout／断开后，保留scheduler及输入byte预算直到delegate结束。CPU HTTP测试验证延迟释放及恢复；下一步检查process所有的取消及长期认证。

### P1／P3 · A/B比較全体の排他とtimeout回収 · 2026-11-02

- 🟢 [Done] prefill／cache entries／efficiencyの3比較campaignを全反復にわたって排他。子qualificationへ実fdを継承し、試行間にも他の協調runnerを入れない。実行順とlock identityを`campaign.json`へ記録する。
- 🟢 [Done] `run_trial`へfd継承を追加。efficiency比較も所有process groupのtimeout回収へ統一し、timeout時は失敗receiptを残して後続を止める。資源観測probeにも接続し、共通排他は合計7入口。[設計と範囲](kapitsa-review-2026-11-01.md#gpu-benchmark-exclusion)。
- 🟢 [Done] 全回帰1,615件成功（46 skip）。3campaignの21模擬試行で実child processへのfd継承・試行間排他・候補順序固定を確認。7入口の占有拒否、timeout後の停止・解放、Ruff 0.17.2／compileall／diff check成功。
- 🟢 [Done] [固定版Gemma 2の短時間実HTTP](evaluation/p1-campaign-lock-smoke-2026-11-02-r1.json)はwarmup3・長文12・短文30の45/45品質・SLO、cancel／timeout／切断回復・identity不変・正常shutdownが合格。共通lock情報も記録。[開始前観測](evaluation/p1-campaign-host-2026-11-02-r1.json)はBattery／automatic・nominal thermal。単一短時間runであり、過去AC測定との速度比較や30分／8時間認定は行わない。
- 🟠 [Next] 固定identityで実backendのSLO超過を切り分け、認定条件を維持して30分→8時間へ進む。共通lockは非協調processの負荷を排除しない。

English: Comparison campaigns retain cooperative exclusion across all candidates and repeats, inherit real descriptors through bounded trial processes, and abort later trials on timeout. Full regression passes 1,615 tests (46 skips); pinned Gemma 2 HTTP passes all 45 arithmetic quality/SLO checks and recovery checks. Performance improvement and long-run qualification remain open.

简体中文：比较campaign跨全部候选及重复持续持有协作锁，通过有界试验process继承真实fd，并在timeout时终止后续试验。完整回归1,615项通过（46项skip）；固定Gemma 2 HTTP的45项算术质量／SLO及恢复检查全部通过。性能提升及长期认证仍未完成。

### P1 · キャンセル済み待機要求の受付枠回復 · 2026-11-02

- 🟢 [Done] model-ownerキューからcancel／切断／期限切れの待機commandを回収し、active処理の終了前に後続の受付枠を戻す。新規受付時にも回収し、caller側pollingの順序に依存しない。
- 🟢 [Done] 正常FIFO、既存capacity、shutdown sentinel、active commandの所有権を維持。capacity 1の回復、余剰要求拒否、100回／400件の回収をCPU回帰で検証。[範囲と再現](P1-CANCEL-QUEUE.md#model-owner-waiting-queue-recovery-2026-11-02)。
- 🟢 [Done] 最終全回帰1,612件成功（46 skip）。Ruff 0.17.2、compileall、diff check成功。今回の実モデル性能・長時間SLO認定は含まない。
- 🟠 [Next] 実backendでの継続cancel負荷とSLO認定。既存のMLX-LM長文・warmup遅延の原因は引き続き切り分ける。

English: Cancelled, disconnected and expired queued commands now free model-owner admission capacity while active execution remains owned. CPU regressions verify recovery and bounds; real-backend sustained qualification remains next.

简体中文：已取消、断开或过期的等待command现在释放model-owner受付容量，同时保留active执行所有权。CPU回归验证恢复与上限；下一步是真实backend持续认证。

### P1／P3 · GPU計測runnerの共通排他 · 2026-11-01

- 🟢 [Done] P1 campaign、Gemma 2単独qualification、Metal trace収集に共通flockを接続。Kapitsaと既定pathを共有し、占有時はmodel読込・結果作成前に拒否。親子runnerは実fdを継承し自己待機を防ぐ。
- 🟢 [Done] report／stateへlockのpath・inode・継承有無を記録。親終了後も子の保持を維持し、trace記録のtimeout時は所有process groupを回収する。[設計と範囲](kapitsa-review-2026-11-01.md#gpu-benchmark-exclusion)。
- 🟢 [Done] 全回帰1,608件成功（46 skip）、Ruff 0.17.2／compileall／diff check成功。モデル読込を伴わないprocess間排他の検証であり、GPU性能認定ではない。
- 🟠 [Next] 他のbenchmark入口への接続と、固定identityでのSLO原因切り分け。共通lockを使わないprocessのGPU負荷は引き続き環境観測で判定する。

English: Three measurement entrypoints now share cooperative GPU exclusion with explicit fd inheritance. Other runners and real-model performance qualification remain unfinished.

简体中文：3个计测入口已接入共用GPU协作锁及显式fd继承；其他runner及真实模型性能认证仍未完成。

### P1 · Kapitsaの終了ライフサイクル設計を導入 · 2026-11-01

- 🟢 [Done] model-ownerの停止要求とthread終了を分離。満杯キューでcloseが待機せず、待機要求はcancel、実行中のdelegateはowner上で解放。起動timeout後の遅いfactoryとmetadata失敗もcleanupする。serviceは未完了closeを成功と扱わず再確認できる。
- 🟢 [Done] キュー試験の固定sleepをenqueue Eventに置換。終了・起動失敗・owner callback・同時service closeをCPU回帰で検証。[調査・再現手順](kapitsa-review-2026-11-01.md)。Kapitsaのコード転載・依存追加はない。
- 🟢 [Done] 最終全回帰1,600件成功（46 skip）。Ruff 0.17.2、compileall、diff check成功。GPU／実モデル性能の認定とは分離。
- 🟠 [Next] 共通GPU排他を他の計測入口へ展開し、既存SLO超過を固定identityで切り分ける。
- 🔴 [Later] 永続cacheのstate format／namespace、SSD待機と再prefill費用の比較、Strataの需要read優先を検討。GPU性能・8時間認定は未完了。

English: Applied one-shot stop and repeatable owner-thread completion checks; full queues and late startup now clean up safely. Benchmark GPU exclusion is next; persistent-cache and expert-read policies remain later work.

简体中文：已应用一次停止请求及可重复的owner-thread结束确认，修复满队列及迟到起动的回收。下一步统一GPU计测排他；持久cache及expert读取策略后续评估。

### P1 · 満杯の応答キューからのキャンセル · 2026-10-28

- 🟢 [Done] Gemma 2互換経路で、満杯の応答キューへ終了通知を追加する際の待機を解消。キャンセル時に未配信応答を破棄してconsumerとproducerを解放し、キャンセル後のtoken追加を拒否する。通常時のFIFO、既存1,024件上限、model-ownerの停止契約を維持。
- 🟢 [Done] 満杯キュー・producer待機・キャンセルの競合、別要求のregistry操作、二重キャンセル、FIFOをCPU回帰で検証。性能向上や実OOMの認定には使わない。
- 🟢 [Done] 全体回帰再実行1,591件成功（46 skip）、Ruff 0.17.2／compile成功。固定MLX 0.32.1の実HTTPは品質45/45、cancel／timeout／回復／shutdown成功。
- 🟠 [Next] 実HTTPはwarmupと長文各1件のSLO超過で総合不合格。固定identityで遅延を切り分け、09:00 JST開始の30分→8時間認定へ進む。初回全体回帰の既存キュー試験1失敗も保持。範囲・再現手順は[P1キャンセル修正](P1-CANCEL-QUEUE.md)を参照。
- 🟢 [Done] 2026-10-27のCI修正はmainへ反映済み。Python 3.10／3.12／3.13とSwift／Mac sampleが[全ジョブ成功](https://github.com/matsushibadenki/vLLM-apple/actions/runs/40403927948)。以下の10月26日付lint未解決の記述は修正前の履歴。

English: Cancellation now releases a saturated response queue and blocked producer without waiting for the consumer. CPU regressions cover saturation, registry progress, repeated cancellation and FIFO; long-run qualification remains open.

简体中文：取消操作现在可释放已满的响应队列及等待中的producer，无需等待consumer。CPU回归覆盖队列饱和、registry继续运行、重复取消及FIFO；长期认证仍未完成。

### Strata · この筐体での機能検証完了 · 2026-10-17

- 🟢 [Done] 現行opt-in実装の仕上げ。source model読込前のprocess budget不足拒否と、bank変更前の設定検証を追加。関連87 tests成功・skip 0、compile／diff確認済み。[最終回帰](evaluation/strata-startup-admission-regression-2026-10-17.json)。起動中ピークのhard capは含まない。

English: Current explicit opt-in integration is implemented and passes 87 tests; performance qualification remains open. 简体中文：当前显式opt-in集成已实现并通过87项测试，性能认证仍未完成。


- 🟢 [Done] install metadataと要求13 phaseを分離記録。12 workers／120要求で機能・メモリ契約成立。[診断解析](evaluation/strata-install-request-profile-analysis-2026-10-17.json)。速度／GPU kernel認定とは分離。
- 🟢 [Done] 実RSS／MLX admissionとKV cacheを接続し、拒否時cache不変→予算復旧後再開をCPU／Metal全4方式で確認。関連86 tests成功。[記録](evaluation/strata-admission-cache-regression-2026-10-17.json)。

English: Metadata/request phase separation and actual-observer admission/cache recovery pass locally (86 tests). 简体中文：metadata／请求phase分离与实观测admission／cache恢复通过本机验证（86 tests）。


- 🟢 [Done] 明示opt-in実装と関連84 tests成功。Apple M4 CPU／Metalで全4方式のprefill→KV cache成長→連続decode、予算縮小fallback、独立要求、Lease／close解放を検証。[記録](evaluation/strata-local-completion-2026-10-17.json)。
- 🟢 [Done] selection_batchのCPU／Metalメモリ検証：12 workers／120要求、誤差2.235e-7、保持・解放契約成立。反転eval32→4、active peakは増加。[解析](evaluation/strata-selection-prefill-memory-analysis-2026-10-17.json)。
- 🟠 [Next] 本筐体の低負荷比較は継続。最新両campaign各16試行は数値・保持契約成立、全方式の要求負荷／変動条件は未達。
- ⭕️ [Pending] 互換実weight／tokenizer／export未準備のHTTP・品質認定、別SoC／RAM・容量超過・隔離環境が必要な実OOM認定。
- 🔴 [Later] startup source-bank削減、pressure／phys_footprint、native Metal graph／mmap／prefetchの追加実装。現行process admissionはOS hard capではない。

English: Local opt-in functionality is verified on CPU and Metal; quiet-host qualification remains next. Unavailable artifacts/hardware are Pending, and additional unimplemented architecture is Later.

简体中文：本机CPU／Metal的opt-in功能验证完成；低负载认证继续。缺少artifact／硬件的认证列为Pending，尚未实现的扩展列为Later。

現在のStrata状態は本節と[完了範囲](STRATA-INTEGRATION.md)を参照。以下の日付付き記録は履歴として維持する。


### Strata upstream Metal · 2026-10-14

- 🟢 [Done] v0.1.44 Apple Silicon実装とv0.1.44.1のM2 dispatch修正を調査。[調査記録](STRATA-INTEGRATION.md)。
- 🟢 [Done] process admissionとselection_batchを実装。RSS／MLX cache込みheadroom、異なる選択の評価集約。native19／budget・server23 tests成功。
- 🟠 [Next] 実weight KV／scratch、GPU計時、pressure／phys_footprintとstartup制御。
- 🔴 [Later] mmap／residency set／read-ahead／native Metal graphの所有権・同期設計。
- ⭕️ [Pending] upstream実モデル速度の当projectでの再現、既定採用。

English: Upstream Metal research completed; process-wide budgets and launch validation are next.

简体中文：上游Metal调查完成，下一步优先全process预算与launch验证。


### 依存更新 · 2026-12-21

- 🟢 [Done] Ruff 0.17.8へ更新。[検証記録](dependency-update-2026-12-21.md)：Python 1646件（46件skip）、lint、wheel、Swift 38件、Macサンプル成功。
- ⭕️ [Pending] 推論環境の依存整合・モデル検証とCI実ランナー検証。

English: Ruff updated and verified. Inference and hosted CI qualification are pending.

简体中文：Ruff 已更新并验证；推理环境和远程 CI 验证仍待完成。

### 依存更新 · 2026-12-14

- 🟢 [Done] Ruff0.17.7へ更新。[記録](dependency-update-2026-12-14.md)：新旧lint0、Python回帰1649 tests OK（46 skip）、Python3.10/3.12 compile・候補pip check・wheel／install／CLI・Swift38 tests・Mac sample成功。既存評価資料と実行環境は保持。
- 🟠 [Next] Metal0.35.0はcore／KV計画APIと固定依存を含むためstack単位で隔離検証する。既存HomebrewのTorch nightly／metadata不一致は未解決で、今回変更・再認定していない。
- ⭕️ [Pending] 対応modelを必要とする生成／変換qualification、remote CIのPython3.13／macOS15とActions最新版の実runner検証。

English: Ruff0.17.7 and project checks pass. Runtime migration and model-dependent qualification remain unverified.

简体中文：Ruff0.17.7及项目验证通过；运行环境迁移和需要模型的验证仍未认证。

### 依存更新 · 2026-11-30

- 🟢 [Done] 前回保留したRuff0.17.6へ更新。[記録](dependency-update-2026-11-30.md)：新旧lint0、Python回帰1641 tests OK（46 skip）、Python3.10/3.12 compile・候補pip check・wheel作成／install／CLI・Swift38 tests・Mac sample成功。既存P2／semantic cache／state等の差分と評価資料を保持。
- 🟠 [Next] Metal0.34.0は新core／V2-only runner契約と固定依存を含むため今回未採用。既存Homebrew Torch nightlyとcore metadataの不一致は継続。stack単位の検証までHomebrew／既存backend venvを変更しない。
- ⭕️ [Pending] 対応modelを必要とする生成／変換qualification、remote CIのPython3.13／macOS15とActions最新版の実runner検証。

English: Ruff0.17.6 and project checks pass; user edits are preserved. Inference-stack migration and model-dependent validation remain unqualified.

简体中文：Ruff0.17.6及项目验证通过，保留用户修改。推理stack迁移及需要模型的验证仍未认证。

### 依存更新 · 2026-11-09

- 🟢 [Done] Ruff0.17.4へ更新。[記録](dependency-update-2026-11-09.md)：新旧lint0、Python回帰1632 tests OK（46 skip）、Python3.10/3.12 compile・候補pip check・wheel作成／install／CLI・Swift38 tests・Mac sample成功。既存MLX KV予算のsource pair変更は保持。
- 🟠 [Next] 既存Homebrew Metal/core0.33.0にTorch2.16.0.dev20261013とMLX-LM dev版を確認。pip checkはcoreのTorch2.14.0要件と不一致。公式installerのnightly固定も確認したため、単独downgradeせずstable-only互換stackを隔離検証する。今回の更新で導入した依存ではなく、推論失敗や新stack認定は未確認。
- ⭕️ [Pending] 対応modelを必要とする生成／変換qualification、remote CIとActions最新版の実runner検証。Homebrew／既存backend venvは変更していない。

English: Ruff0.17.4 and all project checks pass. A pre-existing Homebrew Torch nightly/metadata mismatch is recorded without changing that environment.

简体中文：Ruff0.17.4及项目验证成功。记录了已有Homebrew Torch nightly与metadata不一致，未修改该环境。

### 依存更新 · 2026-11-02

- 🟢 [Done] Ruff0.17.3へ更新。[記録](dependency-update-2026-11-02.md)：新旧Ruffともlint0、全Python回帰1608 tests OK（46 skip）、Python3.10/3.12 compile・pip check・wheel作成／install／CLI・Swift38 tests・Mac sample成功。既存managed engine／P1／GPU lock等の作業を保持。
- 🟠 [Next] 前回のlint／起動timeoutは今回再現しなかったが、Ruff更新で根因を修正したとは扱わない。現在のHomebrew doctor／起動検査は別工程で再検証する。推論環境・固定依存は今回変更していない。
- ⭕️ [Pending] modelを必要とする生成／変換qualification、実remote CIとActions最新版のrunner検証。

English: Ruff0.17.3 is applied; lint, Python and Swift checks pass. User edits and exact backend dependency constraints are preserved.

简体中文：已应用Ruff0.17.3，lint及Python／Swift验证成功；保留用户修改及后端精确依赖约束。

### 依存更新 · 2026-10-26

- 🟢 [Done] setuptools84.2.1／Ruff0.17.2へ更新。移動先Soliton/vLLM-appleを確認し定期実行も追従。[記録](dependency-update-2026-10-26.md)：wheel作成・install・CLI・Python3.10/3.12 compile・pip check・Swift38 tests・Mac sample成功。既存backend予算変更は保持。
- 🟠 [Next] 全Python回帰1588 testsは起動timeout2 errors・46 skip。旧環境の関連9 testsでも同種timeout4件（個別失敗名は異なる）。lintは新旧Ruffとも同じ33件、追加違反0。これらと既存doctor失敗は未解決で全合格とは扱わない。
- ⭕️ [Pending] 生成／変換modelを必要とするbackend qualificationとremote CI Actions最新版の実runner検証。Homebrew Metal/core0.32.0は既に導入済みで今回変更・再認定していない。

English: Updated build tools; wheel and Swift checks pass. Existing lint diagnostics and startup instability remain unresolved. The recurring task follows the relocated project.

简体中文：已更新构建工具，wheel及Swift验证成功。既有lint问题和启动不稳定尚未解决；定期任务已跟随项目新路径。

### 依存更新 · 2026-10-19

- 🟢 [Done] Ruff0.17.1へ更新。既存Strata追加内容を保持してimport整形のみ。lint・Python3.10/3.12 compile・native Strata4・backend関連50・Swift38 tests・Mac sample成功。全回帰再実行1573 tests成功（46 skip）。初回APIログ取得1 errorも[更新記録](dependency-update-2026-10-19.md)に保持。
- 🟢 [Done] 公式vLLM/Metal0.31.0を別venvへ導入しpip check・直接MetalPlatform可用性確認。Homebrew0.30.0と既定runtimeは維持。
- 🟠 [Next] 新backendのplatform import実測9.823秒で既存5秒preflight不合格。gateを緩めず起動検査を通す方法を検証してからモデル品質・数値・メモリqualificationへ進む。新versionを認定・昇格していない。
- ⭕️ [Pending] 生成・変換用モデルartifact不足によるDiffusers／MLX-Gen／Core ML tools最新版のqualification、remote CI Actionsの実runner検証。

English: Ruff0.17.1 is applied and the full retry passed. Metal0.31.0 is an installed, unpromoted candidate because the existing startup probe times out.

简体中文：已应用Ruff0.17.1并通过完整回归重跑。Metal0.31.0已安装为候选版本，因现有启动检查超时而未切换默认环境。

### 依存更新 · 2026-10-12

- 🟢 [Done] setuptools84.0.0、Ruff0.17.0、PyInstaller6.22.3へ更新。[検証記録](dependency-update-2026-10-12.md)：lint・Python3.10/3.12 compile・wheel・Swift38 tests・Mac sample・unsigned arm64 packageとchecksum成功。推論環境は維持。
- 🟠 [Next] 全Python回帰1553 testsは3 failures・1 error・40 skips。版固定の配布テストを修正し9 tests成功。daemon／child startup失敗は変更前でも再現、Metal単独再試験は成功。全回帰合格とbackend qualificationを継続。
- ⭕️ [Pending] CI Actions v7とPython3.13／macOS15 runnerの実環境検証。

### Strata · モデル単位の接続とライフサイクル

- 🟢 [Done] 標準Qwen3 MoE向け公開`StrataRuntime`。複数層の共通予算、mode／phase、resize、close、導入rollback。
- 🟢 [Done] `from_model()`で全MoE層検出、identity／coverage検証、合成モデル全logits一致。
- 🟢 [Done] native19／周辺41 tests成功。元bank解放とclose後の再利用拒否を確認。
- 🟢 [Done] serverへ明示Strata設定を接続。単一系列・batch無効化、モデル差替え拒否、worker終了後close。server関連21 tests成功。distributed／draft拒否と同期後closeも確認。
- ⭕️ [Pending] 低負荷比較継続、実artifact HTTP／GPU E2E・cancel／cache・OOM・既定採用。

English: Explicit model-level runtime and lifecycle pass integration tests; automatic serving and qualification remain pending.

简体中文：显式模型级runtime及生命周期通过测试；自动服务接入与认证待完成。

### Strata · payload基準のgroup admission

- 🟢 [Done] header込みfile量からpayload上限へ判定を変更。install時にmetadataをcacheし、要求時は現在の予算を使用。
- 🟢 [Done] [exact payload比較](evaluation/strata-payload-admission-analysis-cpu-2026-10-13.json)：18,432 bytes予算、9 trial／576要求誤差0、eval512→64、acquire1024→128。native関連16 tests成功。
- 🟢 [Done] resize時fallback、file欠落時の元block維持、checksum失敗時解放を確認。予算・検証・既定経路を維持。
- 🟢 [Done] [厳密payloadのCPU／Metalメモリ検証](evaluation/strata-diverse-prefill-exact-payload-memory-analysis-2026-10-13.json)：8 trials／80要求、最大誤差2.235e-7、保持予算と解放契約成立。mixed batchのMLX scratch増加を確認。
- 🟠 [Next] install metadata費用と要求固定費を分けて検証。
- ⭕️ [Pending] 全方式の低負荷比較・実weight／GPU E2E・OOM・速度資格。

English: Exact-budget diverse prefill memory contracts pass; batch scratch increases. Payload-based group admission removes header-only fallback; fresh quiet-host qualification is still required.

简体中文：严格预算的多样prefill内存契约通过，batch临时内存增加。payload判定消除仅因header导致的fallback，仍需新低负荷认证。

<details>
<summary>多様prefillの検証履歴 / Prefill evidence history / Prefill验证历史</summary>

### Strata · 多様prefillとメモリ比較

- 🟢 [Done] [5種類のprefill検証](evaluation/strata-diverse-prefill-analysis-cpu-metal-final-2026-10-12.json)：CPU速度／CPU・Metalメモリを別workerで取得。14 worker／200要求、最大誤差2.24e-7。
- 🟢 [Done] eval回数は連続128→16、長さ混在128→28、交互128→128、反転32→32、random128→120。再読み込みは減らない。
- 🟢 [Done] 長さ混在でactiveピーク増加：CPU4.001→4.114 MiB、Metal約4.028→4.325 MiB。RSS sample／cacheも記録。
- 🟠 [Next] payload基準のgroup admissionと、実prefillの連続性・メモリ・低負荷比較。
- ⭕️ [Pending] 実モデル／GPU E2E・OOM・速度資格・既定採用。参考速度のrun変動は5.6–173%。

English: Batching helps contiguous selections, not alternating ones; mixed runs increase peak memory. No certified speedup.

简体中文：连续选择可减少eval，交替选择无减少，混合长度增加峰值内存；未认证加速。

</details>

<details>
<summary>連続token候補の実装記録 / Implementation details / 实现记录</summary>

### Strata · 連続tokenのExpert共有

- 🟢 [Done] [連続Expert選択のbatch候補](evaluation/strata-contiguous-row-analysis-cpu-2026-10-12.json)：9 trial／576合成CPU要求誤差0。64要求のExpert eval512→64、acquire1024→128。native関連15 tests成功。
- 🟢 [Done] 既定1行・容量不足時の逐次fallback・Lease保護を維持。20,000-byte予算の保持／予約ピーク18,432 bytes。
- 🟠 [Next] 多様なprefillでscratch／RSSと低負荷比較を確認。既存の全方式比較も継続。
- ⭕️ [Pending] 実weight／GPU／E2Eと速度・既定採用資格。

English: Opt-in contiguous-row batches reduce evaluation/acquire counts; no qualified production speedup.

简体中文：可选连续token batch减少eval／acquire次数，尚未认证生产加速。

</details>

<details>
<summary>負荷分離の進捗 / Load-window progress / 负荷分离进展</summary>

### Strata · startupと要求区間の分離

- 🟢 [Done] READY／GO／DONE／ACKでstartup／低負荷待機／要求を分離。要求100ms sample、startupと独立した資格判定、関連34 unit tests成功。
- 🟢 [Done] [分離した負荷検証](evaluation/strata-phased-partial-analysis-cpu-2026-10-12.json)：1 trial／4,096要求誤差0、要求windowにもCPU条件未達を確認。
- ⭕️ [Pending] [120秒待機の全方式再試行](evaluation/strata-phased-partial-retry-analysis-cpu-2026-10-12.json)：継続する他process負荷でtrial0。全方式の比較はまだ揃っていない。
- 🟠 [Next] 要求中gateが成立する時間帯に全方式を比較。実weight／system GPU／OOM／E2Eも未認定。
  English: Startup/request separation tested; request contention persists,120s retry cannot start a full campaign.
  简体中文：startup／请求分离通过验证，但请求竞争仍在，120秒重试未能开始完整比较。

</details>

[Strataの詳細・検証記録](STRATA-INTEGRATION.md) · [過去の進捗](ROADMAP-history-2026-10-12.md#strata導入の最初の工程--first-strata-integration-step--strata集成第一步)

## 目標と優先順位

<details>
<summary>詳細 / Details / 详细计划</summary>

Apple Silicon Macで、品質を維持しながら最短の応答時間と高い持続スループットを実現し、長時間の推論でもメモリ不足・停止・状態混入を起こさないLLM実行環境を目指す。
「最も高速」は全モデル・全Macに対する無条件の宣言ではなく、公開した比較条件で、品質と安定性の基準を満たす実行経路の中から最速を選べることと定義する。
Intel Macは互換性の別枠とし、Apple Siliconの性能認定を適用しない。

開発順序は **比較基盤 → 標準LLM経路 → batching／KV再利用 → 実測hot path → 長時間認定と配布** とする。
安定性の回帰検証は全段階で行う。画像・音声・動画生成、独自形式、大規模分散の追加より、日常的なchat・coding・agent用途の改善を優先する。

2026-09-26の外部レビューを踏まえ、開発単位を「固定条件で比較 → 支配時間を特定 → 1か所改善 → E2E再測定」とする。P0の基準が得られた対象では、P2と並行してP3のhot path調査を開始できる。kernel追加や独自engineの構築自体を成果指標にせず、長context・複数request・Agent・限られたメモリでのgoodputと安定性を重視する。

既存の253項目を含む詳細履歴は、編集開始時の内容をそのまま[旧roadmap](ROADMAP-history-2026-09-25.md)へ保存した。未コミットの追記も保存対象に含む。
本書が今後の優先順位を定め、旧roadmapは証跡索引として参照する。旧書の完了表示は、一般用途の性能認定を意味しない。
[設計判断](Architecture-Decision-Apple-Execution.md)のcontrol／execution分離と計測優先方針を継続する。

</details>

## ステータスと完了条件

<details>
<summary>詳細 / Details / 详细计划</summary>

- 🟢 [Done] implemented in the current codebase — 現在のコードに実装がある。実機認定の範囲は別記する。
- 🟠 [Next] high-priority unfinished work — 次の開発サイクルで取り組む未完了作業。
- 🔴 [Later] planned, but not the closest next step — 依存作業の完了後に進める計画。
- ⭕️ [Pending] 現在の筐体・環境では検証できない作業。必要なhardware／artifact／資格情報と再開条件を添え、環境が整った時に着手候補へ戻す。

旧書の`⭕️ [Pending]`は履歴として保持する。本書では、優先順位待ちの`🔴 [Later]`と環境待ちの`⭕️ [Pending]`を区別する。現在のM4で実行可能な長時間試験や未実装項目は、時間がかかることだけを理由に`⭕️ [Pending]`へ移さない。
新規項目の完了にはコード／テスト、対象の実行経路、再現コマンド、認定範囲を必要とする。性能項目は実モデルの比較reportも必要とする。
以下の数値は**今後の受け入れ目標**であり、達成済みの測定値ではない。

### 全体監査：現在の筐体での完了と残作業

2026-10-07。実装済みの契約・runnerと実機認定を分ける。websiteは変更しない。

| 状態         | 範囲                                            | 確認結果／残作業                                                                                                                                                       |
| ------------ | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🟢 [Done]    | P0限定基準・経路監査                            | M4／Gemma 2／c1／三言語算術、2 backend各3回。全モデル・全Macの認定ではない                                                                                             |
| 🟢 [Done]    | P1資源上限・cancel／回復runner                  | bounded HTTP・入力・allocator・queue・cancelと短時間smoke。最新完了r9の30分は品質3009/3009、SLO3000/3009、RSS・awake・identity・shutdown合格だがSLOとcache資源gate未達 |
| 🟠 [Next]    | P1長時間認定                                    | r9の9件のSLO超過とcache資源gate未達に対し、compactで朝9時から30分再試験→合格時8時間。このM4で可能なので⭕️ [Pending]にしない                                            |
| 🟢 [Done]    | P2実continuous batching／identity付きKV実験     | 実batch幅4と再prefill提出減少を確認。標準採用・数値／性能認定は未完了                                                                                                  |
| 🟠 [Next]    | P2数値・p95／goodput gate                       | 限定float32のKV数値・c4／prefixなしc1 gateは合格。cache有効c1尾遅延・float16対照・広い品質scopeは未達。このM4で試験可能                                                |
| 🟢 [Done]    | P3選択・P4認定gateとrelease昇格接続             | 証拠不足・不合格はfallback／昇格拒否。合成fixtureのテストを実性能・24時間認定に代用しない                                                                              |
| 🟠 [Next]    | P3実計測／P4目的別profile・24時間認定           | 限定GPU／HTTP collectorと実験起動への接続済み。未達候補は拒否。P1／P2前提・広い品質・標準採用・24時間認定は継続                                                        |
| 🟢 [Done]    | R0完全templateのtoken予算・固定三言語HTTP smoke | 実Gemma tokenizerで境界・丸ごと資料除外・基本prompt拒否。実HTTPは固定support codeと資料なしの6ケース成功・正常終了                                                     |
| 🟠 [Next]    | R0一般品質／L0固定LoRA                          | 資料不足・悪意ある資料・長文引用のsuiteとadapter互換性／memory／実MLXの検証。未実装を環境不足へ移さない                                                                |
| 🔴 [Later]   | R1／L1／RL2・追加architecture                   | 検索・学習・複数adapter等は前提作業後。現在の筐体で可能な範囲は開発候補のまま                                                                                          |
| ⭕️ [Pending] | 別SoC／RAM・M5 NAX・分散・容量超過              | 対象実機・network・model artifactが必要。詳細は下記環境待ち表                                                                                                          |
| ⭕️ [Pending] | 実署名／notarization・独立clean-machine install | Developer ID／notary資格情報と独立検証環境が必要。既存workflowは実配布認定ではない                                                                                     |
| ⭕️ [Pending] | ANE互換draft                                    | 互換Core ML draft artifactが必要。既存encoderの検証で代用しない                                                                                                        |

English: Local failures and unfinished implementation remain 🟠 [Next]/🔴 [Later]. Only tests
requiring unavailable hardware, artifacts, credentials or independent environments are
⭕️ [Pending]. Completed tooling is not completed runtime qualification.

简体中文：本机试验失败和未实现项仍保留🟠 [Next]／🔴 [Later]。仅缺少目标硬件、artifact、
资格信息或独立环境的试验标为⭕️ [Pending]。工具已实现不等于实际运行认证完成。

</details>

## 現在地：再利用できる基盤と不足している証拠

<details>
<summary>詳細 / Details / 详细计划</summary>

| 状態      | 基盤・証拠                                                                                                                                                        | 認定の限界と次の仕事                                                                                                                       |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 🟢 [Done] | memory admission、thermal／pressure対応、予約付きscheduler、process隔離、profile／rollback基盤                                                                    | 制御機構の存在だけでは実LLMの速度向上を証明しない。主経路への適用をP0で監査する                                                            |
| 🟢 [Done] | [MLX server wrapper](../vllm_apple/mlx_server.py)：MLX-LM serverへの委譲、tokenize、allocator／cache計測                                                          | wrapper独自のcontinuous batching実装ではない。backend versionごとの実効機能を測定する                                                      |
| 🟢 [Done] | [semantic cache](../vllm_apple/semantic_cache.py)、[state coordinator](../vllm_apple/semantic_state.py)、[MLX state adapter](../vllm_apple/mlx_semantic_state.py) | 契約・adapterと、標準HTTP経路で実KVが再利用されることを分けて検証する                                                                      |
| 🟢 [Done] | [Gemma 2 2B 4-bit・30分report](evaluation/homebrew-029-text-30min-2026-09-19.json)：6,775/6,775成功                                                               | Homebrew 0.29.0、context 1024、concurrency 1限定。KV容量再評価はunavailable。42.841 decode tok/s／平均TTFT 91.105 msは別の3-sample probe値 |
| 🟢 [Done] | [Qwen3-VL persistent worker・30分report](evaluation/qwen3-vl-coreml-persistent-30min-soak-2026-09-20.json)                                                        | 固定shape／固定taskの証拠。一般VQA、標準text経路、ANE単独実行の認定へ広げない                                                              |
| 🟢 [Done] | [MLX cache計測改善](vllm-mlx-review.md)、[キャンセルqueue回収](llama-cpp-review.md)                                                                               | 現在の作業ツリーに実装あり。実MLX／継続キャンセル負荷での性能検証が残る                                                                    |

現時点では、主要backend横断の同条件ランキング、代表モデル群の長時間SLO、全Mac世代での優位性を証明する比較資料は揃っていない。まずこの不足を埋める。

</details>

## モデル対応範囲を広げる計画

<details>
<summary>詳細 / Details / 详细计划</summary>

必要なarchitecture、共通operator、state契約、現行実装との差分は[LLMアーキテクチャ対応計画](LLM-ARCHITECTURE-SUPPORT.md)にまとめる。

- 🟢 [Done] A0初期診断：`inspect-architecture`とJSON schema、5系列の構造recipe・synthetic fixtureを追加。未知／未検証を明示し、実行認定は付与しない。詳細は上記対応計画を参照。
- 🟢 [Done] A0 recommendation統合：`inspect-model`をschema v2へ更新し、宣言一致と実機認定を分離。未知backendへの暗黙の能力付与も廃止。Gemma2／M4／MLX-LM 0.32.0の三言語smokeは3/3合格（短い算術task限定、標準backendへ未昇格）。
- 🟢 [Done] A0証跡gate：30分text qualificationのidentity bindingと、`inspect-model`／managed `serve`の任意検証を追加。7日期限・model/backend/runtime/hardware変更・設定上限超過を拒否する。
- 🟢 [Done] Homebrewが意図的に削除するRECORDへ対応。brew管理・分離venvを確認し、環境全体のbounded inventoryでbackend identityを検証する。
- 🟢 [Done] Homebrew MLX-LM 0.32.0／Gemma 2 2B／M4でidentity付き30分text試験に合格。6,491/6,491件成功、RSS peak増加15.9 MiB、三言語・stream一致・正常終了と`inspect-model`による証跡再検証を確認。[実測report](evaluation/architecture-gemma2-homebrew-bound-2026-09-26.json)。
- 🟢 [Done] 有効なidentity付き証跡を指定した通常`serve`で、MLX-LMのversion matrix範囲外だけを限定許可する。証跡なし・期限切れ・identity変更・他の互換性エラーは引き続き拒否する。
- 🟢 [Done] 変更後runtimeの[30分再認定](evaluation/architecture-gemma2-homebrew-serving-bound-2026-09-26.json)で5,995/5,995件成功。新しい証跡で`--skip-backend-check`なしの[通常serve実HTTP検証](evaluation/architecture-gemma2-homebrew-managed-serve-2026-09-26.json)も合格（三言語・greedy反復・stream一致・正常終了）。
- 🟠 [Next] 追加のDense／window／MoEモデルと、長文・並列負荷・cancel／recoveryを認定する。今回の通常serve確認は短いHTTP smokeであり、frontend全体の30分soakや性能優位の証明ではない。
- 🟠 [Next] P0のcapability matrixへ、モデル名だけでなくlayer構成・必須operator・weight形式・state layout・backend buildを登録し、unknownを対応済みと扱わない。
- 🟢 [Done] architecture registry v2で、model directory直下を最大4,096 entryに制限して走査し、weight形式、file数、総byte、filename／size由来のmetadata manifest digest、tokenizer関連file名を記録する。配置済みGemma 2は`safetensors` 1 file／1,470,988,882 bytesとして実機確認した。これは内容hash、完全性、load可否、backend互換性の証拠ではなく、`artifact_status`と全qualificationは`unverified`を維持する。
- 🟢 [Done] `inspect-architecture`へ任意のbackend build inventoryを接続した。環境全体のSHA-256、version、backendが明示したoperator、architecture側の不足operator、probe issueを分離し、静的宣言が揃っても実行qualificationは昇格させない。MLX-LM probeはMetalを初期化せずpackage metadataを読むためheadlessでもversionを取得できる。現行MLX-LM 0.32.0／build `fbe49ebc…e643`はoperator宣言なし・verified version matrix外なので`declared_incomplete`と実測した。既存のidentity付きGemma限定証跡とは別のfail-closed診断である。
- 🟢 [Done] tokenizer identityを同じartifact inventoryへ追加した。既知のtokenizer関連fileだけを合計256 MiBまでrace検出付きで読み、fileごとの内容SHA-256からmanifest digestを作る。同名・同sizeの差し替えも検出する。配置済みGemma 2は4 file／21,813,831 bytes／manifest `ae37b56a…8217`として確認した。tokenizer動作やchat template品質の認定には広げない。
- 🟠 [Next] Dense MHA／MQA／GQA、local/global混在、標準MoEを代表モデルで認定する。
- 🔴 [Later] MLA、KV共有、Gated DeltaNet／KDA、SSM、短いconvを個別state契約で広げ、その後に高度な疎・圧縮Attentionと再帰実行へ進む。

</details>

## 実行アーキテクチャ

<details>
<summary>詳細 / Details / 详细计划</summary>

```text
Swift SDK / CLI / OpenAI-compatible API
                  ↓
Control plane: admission / queue / lifecycle / telemetry / routing
                  ↓  bounded commands, request identity, cancellation
Backend-owned process: model / KV / batch scheduler / generation
                  ↓
MLX / vLLM-Metal / qualified optional backend → Metal GPU
                  ↘ qualified fixed-shape encoder → Core ML
```

- GPUをtext prefill／decodeの基準にする。CPUはtokenization・I/O・制御を担い、CPU／ANEへの演算移動は転送・同期・競合込みで改善した場合に限定する。
- modelとKVの所有者はbackend processに一本化する。control planeのpriority queueとbackendのtoken schedulerの責務を明記し、二重queueによる待ち時間を測る。
- 大きなtensorをHTTP／JSON／Swift境界で往復させない。Unified Memoryでもcopy・materialize・同期・page faultのコストは計測する。
- MLX-LM directとvLLM-Metalを優先比較し、llama.cpp Metal／GGUFとvllm-mlxを比較対象にする。比較への追加と製品backendとしての採用は別判断とする。
- 自動選択はmodel revision・precision・context・concurrency・SoC・メモリ・OS・backend buildに束縛する。実行中にbackendやKV形式を切り替えず、未認定条件は既知の安全経路へ戻す。

</details>

<a id="plans"></a>

## 段階別計画 / Delivery stages / 分阶段计划

**比較基盤 → 標準text → Batching・KV → 実測最適化 → 長時間認定・配布**

各段階を開くと、実装状況・検証記録・受け入れ条件を確認できます。

## P0 — 比較可能な基準と実行経路の監査 🟢 [Done]

<details>
<summary>詳細 / Details / 详细计划</summary>

- 🟢 [Done] [P0監査と再現手順](P0-AUDIT.md)を公開した。M4／32 GiB、同一Gemma 2 2B 4-bit artifactでMLX-LM／vLLM-Metalを各独立3 run、各回102件測定。各backendで306/306品質・SLO合格、英語・日本語・简体中文各102件合格。warmupは各回3件を別集計し、起動順を交替した。
- 🟢 [Done] [集約監査](evaluation/p0-2026-10-04/baseline-audit.json)へworkload／artifact／hardware／backend内build同一性、sample数、品質、SLO、重複run拒否とgoodputのばらつきを束縛した。p99は参考値。MLX中央値18.3411 tokens/s・相対幅1.76%、Metal中央値25.7337・相対幅6.19%。Metalは5%の安定性基準を超え、性能優位は未認定。
- 🟢 [Done] 配置model／tokenizer／template／quantization config、Python backend source、依存versionと再現コマンドを保存した。upstream revision、全native binary hash、生成KV dtypeは未取得と明記し、4-bit weightsからKV精度を推定しない。
- 🟢 [Done] backend起動→生成→SSEとdaemon／wrapper経路を監査し、streaming、usage、cancel、prefix reuse、batching、chunked prefill、KV精度、structured outputの実機合格／adapterのみ／未検証を記録した。未検証flagは能力認定へ昇格しない。
- 🟢 [Done] phase／qualification／soakの[共通証拠索引](evaluation/p0-2026-10-04/evidence-index.json)を追加した。旧direct／proxy比較と限定soakを元hash・scopeで結び、現runtimeへ資格を転用しない。client TTFT／TPOT／stream tailと内部queue／tokenize／prefill／decode／serialization／model loadを区別し、未取得内部計測をnullとして公開する。
- 🟢 [Done] 実MLX KVCache metadataで確保論理容量とactive stateの差、同一object alias、共有viewの二重計上限界を確認した。単独metadata取得負荷のみ測定し、推論改善は未認定。autotunerへ同じpolicy・hardwareと異なるprofile IDを要求する確認契約を追加した。独立実測とE2E改善、自動適用は未認定。

完了は上記限定scopeの比較基準と監査を指す。全比較matrixの合格、内部phase計測の完成、安定した速度優位、持続運用の認定を意味しない。実装の履歴と当時の未完了記述は[保存したP0履歴](ROADMAP-P0-history-2026-10-03.md)を参照。実運用、KV機能、最適化の残課題はP1–P3へ明示する。

### 標準比較matrix

| 軸          | 最初に比較する条件                                                                                     |
| ----------- | ------------------------------------------------------------------------------------------------------ |
| Hardware    | 手元のMacを正確に記録。続いて16 GB級、24–36 GB級、64 GB以上、異なるSoC世代を追加。未保有機は未評価表示 |
| Models      | 配置済み2–4Bを基準に、収容可能な7–8B、14B級、MoE／hybridを順次追加。architectureごとに対応確認         |
| Workload    | chat、coding、tool-use、長文読解。英語・日本語・简体中文ごとに品質を分離                               |
| Context     | 入力128／1K／4K／16K tokens、出力128／512 tokens。32K以上はmodel上限・admission通過時のみ              |
| Load        | concurrency 1／2／4／8、短長混在、到着率指定、飽和試験。容量を超える組合せは理由付きskip               |
| Cache       | cold model load、warm model＋prefix miss、exact prefix hit、prefix編集、cache容量超過を別集計          |
| Environment | AC／battery／low-powerを別条件とし、warm-up後と熱平衡後を比較。各backendは順番を交替して実行           |

同じbit数でもGGUFとMLXの量子化は等価とみなさない。同一artifactでの純粋な速度比較と、同一品質基準を満たす異形式の比較を分ける。
比較可能な共通モデル集合とbackend固有対応範囲を両方公開し、成功した組合せだけに母集団を狭めない。

計測はclient側TTFT、token interval由来TPOT、request p50／p95／p99、E2E latency、生成tok/s、**SLO内の成功output tokens/s（goodput）**を主指標にする。
SSE chunk数をtoken数とみなさず、usageやbackend token timestampを用いる。欠測は推定値で埋めずunavailableとする。本文最終tokenと`[DONE]`到着も分けて記録する。
RSS・allocator・KV・OS pressure・swap差分は別系列で記録し、重複するmemory値を単純加算しない。energy/tokenは取得可能な場合だけ補助指標とする。

**完了条件：** 手元のMacで少なくとも2 backend・同一品質基準のモデルについて、独立した3 runを再現できる。各主要ケースは合計100以上の完了requestを目安とし、sample数とばらつきを公開する。p99は1,000未満なら参考値扱い。比較不能・未対応条件も残す。上記M4／Gemma 2／c1／三言語算術scopeで達成。

</details>

## P1 — 標準text経路と持続的な安定性 🟠 [Next]

<details>
<summary>詳細 / Details / 详细计划</summary>

- 🟢 [Done] [r7 host-load監査](evaluation/p1-r7-host-load-audit-2026-10-06.json)は10 CPUに対しload34〜43の境界観測を確認、load約7の失敗もあり根因未特定。
- 🟢 [Done] scheduler stepのcalling-thread CPU時間をwall時間から分離してbounded記録、SLO／認定閾値は維持。差値をGPU時間とは扱わず、計測overhead未測定。
- 🟢 [Done] 実機smoke48/48品質・SLO・正常終了、614 stepでCPU／wall分離記録、全回帰1449 tests成功（11 skip）。
- 🟠 [Next] [r8](evaluation/p1-stability-m4-2026-10-06-r8/state.json)をprefill512で30分→全条件合格時8時間として実行中。失敗のCPU／wall／環境を突き合わせ修正候補を選ぶ。

- 🟢 [Done] [r7最終監査](evaluation/p1-r7-final-audit-2026-10-06.json)：品質3162/3162、SLO3153/3162、awake・identity・正常終了合格、RSS plateau合格だがallocator資源gate未達、8時間未開始。prefill256の優位は未認定。
- 🟢 [Done] workload hash付き資源sampleと同負荷別診断を追加、既存認定閾値は維持。実機短時間smoke87/87品質・SLO・正常終了、label欠落0、全回帰1448 tests成功（11 skip）。
- 🟠 [Next] 新実測で状態差と増加、短文／長文TTFT超過の原因を調査。旧sampleへlabelを推測付与しない。

- 🟢 [Done] 長時間runnerでprefill128／256／512を明示指定し両段階へ固定伝達、既定512・閾値は維持。全回帰1447 tests成功（11 skip）。[256実機smoke](evaluation/p1-prefill256-m4-2026-10-05.json)は204/204品質・SLO・awake・identity・正常終了合格、短期RSS plateau未達。性能優位は未測定。
- 🟠 [Next] [r7](evaluation/p1-stability-m4-2026-10-05-r7/state.json)で30分→全条件合格時8時間を測定中、認定保留、競合編集／GPU負荷を避ける。

- 🟢 [Done] RSS plateau認定にsample検証を追加し、時刻重複／逆行、NaN／Infinity、欠測、負RSSを拒否。分母ゼロを傾きゼロとして誤認定しない。閾値は維持。[既存r5／r6再監査](evaluation/p1-rss-sample-validation-2026-10-05.json)の数値と判定は不変。
- 🟠 [Next] r6の長文TTFT及びRSS未収束の解消。

- 🟢 [Done] [r4診断監査](evaluation/p1-r4-slo-audit-2026-10-05.json)：品質3327/3327、SLO3319/3327。短文TTFT超過8件を全数記録、資源・identity・正常終了は合格、8時間未開始。queue累積最大1.629秒ではTTFT 5〜6.85秒を説明しきれず、原因は未特定。
- 🟠 [Next] source固定のscheduler step host時間とwindow前後の環境・資源snapshotを追加して再測定。GPU kernel単体時間や性能改善として扱わない。

- 🟢 [Done] P1失敗診断：benchmarkに最初の64失敗requestのTTFT／E2E・言語・token数・未達理由、soakに最初の64失敗windowと総失敗window数を保存する。本文を保存せず、後続成功で失敗を消さない。旧r3の途中window欠落を補うための再測定基盤であり、既存14件の原因解明・SLO改善は未達。
- 🟢 [Done] 診断追加後の[90秒実機混合負荷](evaluation/p1-failure-diagnostics-m4-2026-10-04.json)は品質・SLO204/204、identity不変・正常shutdown。全回帰1432 tests成功（11 skip）。r4の30分再測定は上記TTFT失敗で不合格、8時間未開始。
- 🟢 [Done] [step診断smoke](evaluation/p1-step-diagnostics-m4-2026-10-05.json)：90秒240/240品質・SLO、scheduler step3187回、前後環境snapshotと正常終了を確認。短時間でTTFT超過は未再現。
- 🟠 [Next] 同診断で長時間再測定し、原因を確認してから修正する。
- 🟢 [Done] [r5最終監査](evaluation/p1-r5-final-awake-audit-2026-10-05.json)：品質3669/3669、SLO3667/3669、資源・identity・正常終了は合格。11回のsuspend gapとBattery→AC変化を確認し、固定awake認定は拒否、8時間未開始。
- 🟢 [Done] P1 runnerへsuspend／power変化／unknownを拒否するawake gateを接続し、全回帰1436 tests成功（11 skip）。
- 🟢 [Done] awake gate実機90秒smokeは品質・SLO 204/204、40観測のAC／automatic不変、suspend gap 0、identity・shutdown合格。
- 🟠 [Next] [r6](evaluation/p1-stability-m4-2026-10-05-r6/state.json)は終了：品質3276/3276、SLO3275/3276、awake条件合格だが長文TTFT 11.97秒とRSS plateau未達で不合格。8時間未開始。r4短文失敗とr5のsleep中長文失敗を同一原因とは扱わない。

- 🟢 [Done] [P1限定candidateと試験手順](P1-STABILITY.md)：HTTP全体の接続上限16、header絶対期限5秒、body上限とdeadlineをwrapper／Gemma互換経路へ適用。model固定・prompt＋output 4,096 tokens・output 512・GPU allocator 8 GiB／cache 256 MiBのopt-in profileを追加した。全worker epochのRSS／allocator／thread／FD／registryを検証し、queue待機p95の計測scopeを公開する。任意model／shapeやdaemon全体の認定ではない。
- 🟢 [Done] 固定sourceの[M4短時間smoke](evaluation/p1-profile-90sec-m4-2026-10-04-r3.json)で正常189/189品質・SLO合格、active cancel 18/18、queued cancel／timeout各6/6、worker crash回復2/2、half-close、profile拒否と正常shutdownを確認。全回帰1,407 tests合格（11 skip）。短時間の資源plateauと8時間安定性は未認定。
- 🟠 [Next] [最新の連続試験状態](evaluation/p1-stability-m4-2026-10-04-r3/state.json)：30分試験は品質3312/3312、SLO3298/3312で不合格。8時間は未開始、backend／runnerは終了しlaunchd jobも回収済み。14件のSLO失敗を調査・修正後に30分→合格時8時間へ進む。以前の408件後中断reportも未認定として保存した。PID command・checkpoint鮮度・全epoch資源・同一identityを確認し、実sleep／wakeとdaemon標準経路を含め、完了までP1を🟢 [Done]にしない。

- 🟠 [Next] P0監査の残課題：request headerを含むHTTP全体のthread／資源上限、長時間queue cancelとp95待ち時間、half-close、telemetry有無の独立比較を検証する。現在のM4で試験可能であり⭕️ [Pending]にはしない。旧30分soakの資格は現buildへ転用しない。

依存：P0で選んだ基準経路。成果物は認定text profileと、運用上の失敗から復帰できる標準server。

- 🟠 [Next] 起動時に依存ABI、実GPU選択、model／tokenizer identity、実KV capacityを確認する。取得不能は安全な上限と理由を提示し、未検証versionを自動昇格させない。
- 🟠 [Next] model-owner thread／processを固定し、load／generate／cancel／closeの所有権を一貫させる。既存main-thread process経路を再利用し、モデルをrequestごとにロードしない。
- 🟠 [Next] admissionにprompt＋最大出力のKV増分、prefill scratch、batch増分、allocator cache、OS reserveを反映する。最大contextと最大concurrencyを同時に保証しない。
- 🟠 [Next] client切断、active／queued cancel、timeout、遅いSSE consumer、worker crash、sleep／wake、shutdownを実backendで試験する。queue・IPC・出力bufferをboundedに保つ。
- 🟢 [Done] M4／Gemma 2 2B／MLX-LM 0.32.0のbatch mask不一致へ、version＋source hash限定のプロセス内互換修正を追加。[修正後HTTP試験](evaluation/text-benchmark-m4-gemma2-mask-fix-2026-09-26.json)は並列度1／2とも30/30正答。GPU上の8条件で未修正の逐次attentionと数値一致。Homebrew packageを変更せず、[専用起動経路](GEMMA2-BATCH-MASK-FIX.md)で明示適用する。
- 🟢 [Done] 修正したGemma 2経路の短時間M4回帰：[実測report](evaluation/gemma2-batch-mask-cancel-slow-m4-2026-09-27.json)で約2K prompt tokensの共通prefix編集12/12、並列度2の継続負荷100/100が品質・SLO合格。source hash限定の実験用cancel APIはactive contextへstopとrequest専用queue終了を通知し、HTTP 202後0.759 msでstream完了。1 KiB receive buffer・1秒読み取り停止の遅いconsumer、client切断後の正常応答、SIGINT正常終了も確認。
- 🟢 [Done] 修正したGemma 2経路に30分の短長混合・cancel反復runnerを追加し、M4で実行。[実測report](evaluation/gemma2-batch-mask-30min-m4-2026-09-27.json)は通常応答3162/3162正答、cancel 310/310、slow consumer 32/32、正常終了、RSS増加なしを確認した。一方で長prefixの102件がTTFT 10秒SLOを超え、SLO内3060/3162のため総合判定は不合格。安定性の証拠には使うが、30分SLO認定には使わない。
- 🟢 [Done] 長prefixの設定matrixと持続比較を実施。prefill step 512だけでは同時長prompt 2件のSLO未達を解消できなかったため、短文c2を維持し約2K-token長promptだけc1へ制限するprofileを追加。[30分再認定](evaluation/gemma2-batch-mask-long-c1-prefill512-30min-m4-2026-09-27.json)は3924/3924件が品質・SLO合格、cancel 384/384、slow consumer 39/39、危険thermal 0/385、回復・正常終了に合格。元profileの3162件・SLO超過102件から改善した。M4 Air／32 GiB、Gemma 2 2B 4-bit、短文c2・約2K長文c1限定の認定とする。
- 🟢 [Done] source-hash限定compat経路へqueued cancelと1〜600,000 msのrequest timeoutを追加。[短時間実HTTP report](evaluation/gemma2-queued-cancel-timeout-m4-2026-09-27.json)でqueued DELETE 202、実行前破棄、active blocker停止、100 ms timeout、後続回復、正常終了に合格。review済みcompat moduleを既存`BackendProcess`で管理する限定起動契約も追加し、[SIGKILL 3回のrestart report](evaluation/gemma2-worker-restart-qualified-m4-2026-09-27.json)で別PID・readiness・算術品質を毎回回復した。daemon自動watchdogやinflight replayの認定には広げない。
- 🟢 [Done] bounded poll・指数backoff・最大restart回数・lifecycle lock・状態snapshotを持つ`BackendSupervisor`を追加。[自動watchdog実測](evaluation/gemma2-worker-watchdog-qualified-m4-2026-09-27.json)は手動restartなしでSIGKILL 3/3回を検出し、backoff込み2.953〜3.710秒で別PID・readiness・算術品質を回復。restart failure 0、exhaustionなし、正常終了に合格した。standalone supervisorの認定であり、daemon統合ではない。
- 🟢 [Done] daemonのbackend起動・停止とnative v2 tuning／restore／quarantine rollbackを同じsupervisor transactionへ一本化。planned restart後にprocessが稼働していればwatchdogは二重restartしない。restart中の新規requestはupstream接続前に`503 backend_unavailable`を返し、接続後のworker消失も同じretryable errorへ変換する。proxy内でinflight requestを自動再送しないことを回帰テストで固定した。
- 🟢 [Done] watchdogのrestart成功・失敗・上限到達をdaemonへ通知し、失敗ごとのprivate crash diagnosticを保存する。上限到達時は`backend_exited`の構造化runtime failureを公開し、診断callbackの例外はwatchdogを停止させない。mock workerでrestart失敗2/2回とexhaustionを再現し、service状態と診断を検証した。[M4実機fault report](evaluation/gemma2-worker-watchdog-fault-qualified-m4-2026-09-28.json)ではSIGKILL 3/3回の待機中にclientが`503 backend_unavailable`を受け、3.096〜3.738秒で別PID・算術品質を回復した。
- 🟢 [Done] 8時間runnerへ明示的な28,800秒gate、各cycleの原子的checkpoint、反復queued／active cancel・timeout・slow consumer、最大512点のRSS時系列と後半線形傾向、sleep／wake観測gateを追加した。8時間RSS合格条件は後半16 MiB/時以下かつ増加64 MiB以内。[45秒M4 smoke](evaluation/gemma2-8hour-runner-smoke-m4-2026-09-28.json)は通常応答75/75、各fault 7/7、RSS増加3,637,248 bytes、後半推定9,417,299.695 bytes/時、正常終了に合格した。短時間値は8時間安定性の認定には使わない。
- 🟢 [Done] 同じsoak窓へ`BackendSupervisor`による定期間隔のworker SIGKILLを統合した。各注入でrestart中の`503 backend_unavailable`、別PID、readiness、算術品質を確認し、8時間gateでは注入0件または1件でも失敗なら不合格にする。RSS傾向は再起動を跨いで回帰せず、最新PID epochだけを評価する。[51秒M4 smoke](evaluation/gemma2-soak-worker-crash-smoke-m4-2026-09-28.json)は通常応答99/99、worker crash 2/2、2.983〜3.204秒の回復、正常終了に合格した。最新PIDのsampleは2点だけのためRSS plateauは未判定であり、短時間の安定性認定には使わない。
- 🟠 [Next] 認定profileで実際の8時間runを行う。蓋を閉じる等の実sleep／wakeを含むrunでは`--require-sleep-wake`を指定し、観測ゼロを合格にしない。各worker epochで十分なRSS sampleを集め、allocator安定域へ収束するか最終判定する。
- 🟠 [Next] cancelはbackendの安全な実行境界で処理する。解放完了まで予約を維持し、stream公開済みrequestの黙った再実行やtoken重複を禁止する。OOM retryは副作用と状態復元が証明できる経路だけに限定する。
- 🟢 [Done] watchdogとrestart backoff、clientへの503通知、上限到達時の構造化failureとprivate diagnosticを整備した。過負荷拒否とworker内部障害は別code／eventとして集計できる。
- 🟢 [Done] [Splash 1.1.0の設計レビュー](splash-review-2026-09-28.md)から、request単体上限とは別のaggregate入力byte admissionを独立実装した。default 16 MiB、設定範囲4 MiB〜1 GiBで、JSON read前からstream終了まで予約し全終了経路で解放する。超過は`503 request_bytes_exhausted`、単体超過は従来の413として区別し、`/v1/runtime.http`へcurrent／peak／limit／rejectionを公開する。Splash engine／DFlash2／kernelは対象modelと認定条件が異なるため導入・性能認定していない。

**完了条件：** 30分smokeを入口に、認定profileで8時間の混合負荷と障害注入を完走する。正常負荷では予期しないcrash／OOM／hang／状態混入0件、成功率99.9%以上を目標とする。意図したcancel／admission拒否は別に件数を出し、分母操作で成功率を上げない。
warm-up・cache充填後の同一負荷窓とidle回復時を比較し、RSS／allocator／queue／handleに継続的な増加がないことを確認する。注入後の予約・worker・一時file回収と後続正常応答も必須。

</details>

## P2 — Continuous batchingと実KV再利用 🟠 [Next]

<details>
<summary>詳細 / Details / 详细计划</summary>

- 🟢 [Done] 2026-10-10 [限定float32 profileの数値差・並列応答改善](P2-OPTIMIZATION-2026-10-10.md)：Gemma 2／M4で16/16実KV条件が既定許容差に合格（最大logit差0.000119209）。dtypeをcache identityへ追加、packed整数weightを維持。50 ms admission budget、SPM表・immutable RMSNorm補正を一度構築する。
- 🟢 [Done] 同float32、各3 fresh workersでc4 goodput 12.440→44.097 tokens/s（3.545倍）、改善側c4品質・SLO 180/180。prefixなしc1を別の3 workersで検証し、品質・SLO 180/180、TPOT p95 13.816–13.994 msは最良baselineに対する5%上限14.025 ms以内。[固定workload gate](evaluation/p2-optimization-validation-2026-10-10.json)は合格、CPU回帰1,493 tests合格（31 skip）。profile全体の効果でありcache単独の改善率ではない。
- 🟠 [Next] cache有効c1の3-run最悪p95 gateは未達。旧float16対照のTPOT悪化も保持し、float16標準経路のreplacementやP2全体を認定しない。一般chat／coding／Agent、SWA・cancel・fairnessと標準採用を継続検証する。float32 KVは同token数で保存幅2倍、RSS・ワット値改善は未認定。
- English: 🟢 [Done] Fixed float32 numerical and cached-c4/uncached-c1 gates pass;
- 🟠 [Next] cache-enabled c1 tails, float16 replacement and broad P2 promotion remain open.
- 简体中文：🟢 [Done] 固定float32数值及cache启用c4／不复用prefix的c1条件通过；
- 🟠 [Next] cache启用c1尾延迟、float16替换及整个P2晋升仍未完成。

- 🟢 [Done] [P2実験用backend](P2-BATCHING-KV.md)へnative continuous batching／chunked prefillとidentity付き実KV LRUを接続した。実schedulerでdecode幅4・複数sequence step 39回、prefix再入場でprefill提出545 tokens減少を確認。品質36/36合格だがc4 SLOは初回28/30・最終source22/30で未達。P1／標準経路は変更せずopt-inに留める。全CPU回帰1,411 tests合格（11 skip）。
- 🟢 [Done] 実Gemma 2／float16 KVで分割fresh参考とのlogit差0、branchコピー後のprefix保持、trim後missを確認。全prompt一括計算とは最大差0.0390625で既定の数値gate未達、argmax一致だけで認定しない。性能・数値qualificationはfalse、P2完了条件は未達として残す。

- 🟠 [Next] P0監査で未認定のprefix hit／eviction、KV数値正確性・dtype、chunked prefillと実batchingを検証する。adapter直列化とcached usageだけで機能の正確性や性能を認定しない。

依存：P0の計測、P1の所有権・cancel契約。成果物はinteractive／throughput profile。既存backend機能を先に利用し、不足だけを実装する。

- 🟢 [Done] Gemma 2のP2実験HTTP経路でtoken単位continuous batchingを接続・確認した。最終float32比較は実decode幅4、品質・c4 SLO 180/180。標準daemonと他architectureの認定は上記の残作業に含める。
- 🟠 [Next] chunked prefillで長い入力によるdecode停止を抑える。prefill token budget、active decode数、最大待ち時間を調整し、priority agingでbackground starvationを防ぐ。
- 🟢 [Done] adapterなしGemma 2のP2実験経路で実KV prefix reuseを有効化した。model／tokenizer／template／position／salt／dtypeをidentityに含め、exact token prefixのみ再利用する。16条件の数値試験と実再利用token計測を確認。他adapter／recurrent architectureへ認定を広げない。
- 🟠 [Next] turn／tool境界anchor、copy-on-write、eviction／releaseをbackend所有下で検証する。共有prefixの書き換え、cancel、異なるsession間の状態混入を防ぐ。SWA／hybridはarchitecture固有の復元契約を要求する。
- 🟠 [Next] hit率に加えて再計算を省けたprompt tokens、TTFT、cache byte、eviction頻度を測る。metadata上のhitだけでは昇格しない。
- 🟠 [Next] chat／coding／agent／batchを比較workloadとして分ける。Agentは固定tool定義・system prompt、短いdecode、模擬tool待機、再入場を含め、再prefill token数、再入場TTFT、他requestのp95とstarvationを検証する。最初はbackend既存schedulerの設定profileで比較し、独自token schedulerの追加は不足の実測後に判断する。
- 🔴 [Later] prefix trie、SSD cache、prompt類似度slot選択。RAM内reuseを認定した後に、SSD read／write、昇格前予約、摩耗、privacyと実latencyを含めて評価する。

**完了条件：** prefixなしconcurrency 1のp95 TTFT／TPOT悪化を5%以内に抑え、代表concurrency 4でgoodput 20%以上改善を目標とする。prefix hitではprefill実行token数の減少とTTFT改善を確認する。未達なら標準有効化せず、改善するprofileだけを残す。

</details>

## P3 — 計測で選ぶkernel・量子化・speculative実行 🟠 [Next]

<details>
<summary>詳細 / Details / 详细计划</summary>

- 🟢 [Done] [P3共通E2E選択判定](P3-SELECTION.md)：kernel／量子化／speculative候補に独立3回、事前固定品質slice、memory、中央値5%改善、run範囲分離、TTFT／TPOT p95悪化5%以内を要求する。証拠不足ならbaseline保持。全trialとpolicyをreport hashへ結び付け、P1／P2前提と標準採用を別判定。CPU判定テストのみで高速化は未測定。
- 🟠 [Next] P0監査の未取得内部phase（queue／tokenize／prefill／decode／serialization／model load）をinstrumentationで分離し、CPU使用率・cache／eviction・energy取得と変動原因を調べる。autotuner確認契約とP3共通判定を実候補の独立確認測定とE2E回帰へ接続する。native build内容の固定も強化する。欠測をclient phase値で補わず、今回の速度差は性能認定しない。

依存：調査開始には対象経路のP0 baseline、標準採用にはP1の安定性と対象P2 workloadの回帰report。成果物は対象shapeに限定した高速化profileと安全なfallback。P2全体の完了前でも、baselineで支配時間が分かった経路の調査は並行できる。

- 🟢 [Done] 2026-10-10 [実GPU profilingと設定選択の接続](GPU-PROFILING-SELECTION.md)：M4／Gemma 2／float32でMetal GPU traceを取得し、target PID・時計・window・shader分類を照合。GPU activeはprefill wallの98.9%／decode84.5%、量子化行列＋fused dequantはsampled shader時間の60.1%／85.4%。prefill候補512／128を実HTTP collectorへ接続し、既存P3 gateの再計算・baseline fallback・identity限定allowlist起動を実装。
- 🟢 [Done] 実collectorの6 workersは品質360/360・全identity不変・正常終了。candidate128はSLO／spread／p95未達で不採用、baseline512も未認定のまま保持。選択後の実起動で設定反映・三言語9/9品質／SLO・正常終了を確認。中央値28.8%改善だけでは性能認定しない。
- English: 🟢 [Done] GPU-guided acquisition, P3 gate and explicit setting application are connected; six-worker answer quality 360/360 and selected-launch 9/9 pass. Candidate 128 fails SLO/spread/p95 and baseline 512 is retained without standard qualification.
- 简体中文：🟢 [Done] GPU引导采集、P3判定及明确选择的配置应用已连接；6-worker回答质量360/360、选定配置启动9/9通过。候选128未通过SLO／波动／p95，保留baseline512而不认证标准性能。
- 🟠 [Next] GPU帯域／compute律速のcounter定量判別、同期・CPU送信・attention・KV copyの詳細分離と追加shape／一般品質。fused dequantを独立時間として捏造せず、sampled shareをGPU wall比率に置き換えない。未達候補を標準採用しない。
- 🔴 [Later] upstream MLX／Metalの最適化を先に比較し、不足するhot pathに限りfused quantized GEMV／GEMM、RoPE／RMSNorm、paged／split-KV attentionを追加する。kernel単体の改善とE2E改善を別reportにする。
- 🔴 [Later] model／shape／SoC別にbounded autotuningを行う。compile・warm-up時間、p95、scratch使用量まで比較し、未測定shapeは既定kernelへ戻す。
- 🔴 [Later] weight 4／8-bit、KV量子化、mixed precisionを品質／速度／容量のPareto比較で選ぶ。perplexityだけでなく三言語coding、tool-use、long-context retrievalの劣化を検出する。
- 🔴 [Later] speculative decodeは小さい互換draft、GPU draft、利用可能な自己draft手法を候補として比較する。acceptance、verify cost、追加KV、全体latencyを測る。greedyの一致とsamplingの分布保存は別々に検証する。
- 🔴 [Later] ANEは固定shape encoderを優先する。draft導入には互換artifactとE2E改善の証拠を必要とし、CPU＋ANE＋GPUの同時利用自体を目標にしない。

既存Gemma CPU draft＋GPU verifierは[実測で約11.59倍低速](evaluation/gemma3-1b-cpu-4b-gpu-speculative-rss-2026-09-22.json)だったため既定有効化しない。より小さい互換draftやCore ML artifactが揃うまで、この構成の再試験を最優先作業にしない。

**完了条件：** 独立3 runでE2E中央値5%以上改善し、改善幅が測定ノイズを超える。対象profileのp95悪化5%以内、品質gate合格、memory budget内を満たす。未達の最適化は採用しない。
品質gateは評価前に固定し、deterministic correctness、task score、長文検索、構造化出力を分ける。量子化の許容差はsuiteごとに明記し、失敗sliceを総合平均で隠さない。

### Execution Plannerの拡張境界

- 🟠 [Next] 既存の[Execution Planner設計](Architecture-Decision-Apple-Execution.md)を基に、同一backend内のphase／operator設定とworkload別profileを実測へ結び付ける。model／state所有者はbackend processに維持し、upstreamのbatching、KV管理、kernelを先に比較する。
- 🔴 [Later] backendを跨ぐprefill／decode分割は、weight共有、KV／recurrent state形式、位置情報、同期、cancel／解放の契約を定義し、転送・変換・重複memory込みのE2E改善を証明できる場合だけ試す。DLPackなどの共有手段の存在だけでstate互換と判断しない。
- 🔴 [Later] Apple-native execution engineは既存backendで解決できない律速が反復して確認された場合の選択肢とする。NAX／ANEを含む候補は実device能力と認定済みkernelに基づき選び、SoC名だけで有効化しない。未保有hardwareは未評価とする。

English: Keep P0 first. Once a baseline exists, profile hot paths alongside P2;
promote optimizations only after stability and workload regression checks. Add
agent re-entry workloads and prefer existing backend policies. Cross-backend phase
splitting and a native engine remain conditional research, not committed replacements.

简体中文：P0仍为最高优先级。取得基线后，可与P2并行分析热点，但优化必须通过稳定性
及工作负载回归测试。增加Agent工具等待与再次进入推理的测试，优先使用现有后端策略。
跨后端阶段拆分和原生引擎仍是有条件的研究方向，不是已确定的替代方案。

</details>

## P4 — Mac別自動選択と配布認定 🟠 [Next]

<details>
<summary>詳細 / Details / 详细计划</summary>

依存：P1の安定性、P2／P3で合格したprofile。

- 🟢 [Done] [P4認定証拠gate](P4-CERTIFICATION.md)とrelease昇格の接続。全対応matrixセルのsource／署名artifact／identity、raw evidence hash、品質slice、P3性能判定、24時間soak、recovery／rollback／clean-machine／lock／license証拠を要求。欠落・失敗時は昇格を拒否する。profile activationのexact identity／thermal／memory fallbackと三言語診断契約も実装（runtime／SDK／UI接続は未完了）。認定済みセルはまだない。
- 🟢 [Done] [実collectorをP4 gateへ接続](HARDWARE-P4-CONNECTION.md)。P1／P2／P3の実結果・不足roleを渡し、原本とhashを保持して昇格拒否を確認。
- 🟠 [Next] P1／P2／P3の未達解消後に対象構成の独立性能認定・24時間soak・復旧／rollbackを実施する。collector接続は実機認定の完了を意味しない。

- 🔴 [Later] interactiveはp95 TTFT／TPOT、throughputはgoodput、省電力は取得可能なenergy/tokenを目的にする。未知hardwareではbounded calibrationを行い、発熱やmemory pressureを性能目的より優先する。
- 🔴 [Later] hardware／OS／model／backend fingerprint別の既知正常profileを配布し、変更時は再認定する。独立3回のqualificationは同じcandidateでも別process・別runで実施し、次release待ちを条件にしない。
- 🔴 [Later] 各サポート構成で24時間soakを行い、OS更新、backend更新、起動失敗、profile破損、rollbackをrelease gateへ組み込む。未保有Macには専用runnerが必要。
- 🔴 [Later] 英語・日本語・简体中文で起動、モデル互換性、メモリ不足、縮退理由、cancel／recoveryを同等に説明する。SDK／CLI／UIで状態とerror codeを統一する。
- 🔴 [Later] 再現可能な依存lock、SBOM／license、署名・notarization、clean machine install、アンインストールを検証する。署名workflowの存在と実署名artifactの検証を分ける。実行にはDeveloper ID／notary資格情報が必要。

**完了条件：** 対応matrixの各認定セルに品質・性能・24時間安定性reportとrollback手順がある。機種横断平均だけで「最速」と表示せず、対象条件と比較日を公開する。

</details>

## RAGとLoRAの段階的な完全対応

<details>
<summary>詳細 / Details / 详细计划</summary>

推論経路の安定化と並行して、**外部RAG接続 → 固定LoRA推論 → 内蔵検索 → LoRA学習 → 複数LoRA運用 → 統合認定**の順に進める。「完全対応」は公開したmodel／architecture／backend／量子化の対応matrix内で、取り込みから回答、学習から配信までのライフサイクルを完結できることとする。未知の全モデルへの無条件対応を意味しない。

### R0 — 外部検索との接続

- 🟢 [Done] RAG比較で点数改善と採用根拠を分離。後者は完全な前後identity、同一model artifact・既知依存version・evaluator source、正常shutdownを要求し、不足／変化の理由を保存。candidate prompt変更は許容、試験中変更は拒否。関連24 tests・Ruff成功。
- 🟠 [Next] [現evaluator基準](evaluation/rag-identity-quality-m4-2026-10-05-r2.json)は厳密5/12・前後identity確認・正常終了合格。
- 🟠 [Next] 基準から残る7ケースの品質改善を比較。

- 🟢 [Done] RAG collectorへlocal model全file／tokenizer及選択source 4件の試験前後hash、依存version比較を追加。関連23 tests・Ruff成功。artifact不足・変化・終了後hash失敗を拒否。[実機6ケース](evaluation/rag-identity-m4-2026-10-05.json)は品質・identity不変・正常終了合格。依存binary全体／ABI／試験中に戻された変更は未保証。
- 🟠 [Next] identity付き12ケースbaselineと候補再評価。旧reportを遡及認定しない。

- 🟢 [Done] opt-in SIGUSR1 thread stack診断とcollectorの終了deadline後診断要求を実装。入力本文／locals／tensorを採取せず、signal記録と保存成功を区別。[実機6ケース](evaluation/rag-shutdown-diagnostics-m4-2026-10-05.json)・正常終了、CPU実processとmock timeout回帰成功。
- 🟠 [Next] 終了遅延再現時のstack監査。今回未再現のため原因解消とは扱わない。

- 🟢 [Done] 新候補r5は回答不能が悪化し不採用。r6は6/12・既存5件維持だが独立再試験でshutdown deadline超過（kill/-9）のため不採用、r4 promptへ復元。
- 🟢 [Done] HTTP collectorへgraceful／forced-killの独立記録を追加、deadline超過回帰を含む7 tests・Ruff成功。
- 🟠 [Next] [再試験](evaluation/rag-quality-m4-2026-10-05-r6-repeat.json)の終了遅延と残る品質失敗を調査。

- 🟢 [Done] system roleなしの経路で資料後に元の質問・instructionを再提示し、完全template token予算へ含めた。[r4](evaluation/rag-quality-m4-2026-10-05-r4.json)／[独立再試験](evaluation/rag-quality-m4-2026-10-05-r4-repeat.json)とも5/12、baseline合格4件を維持し中国語長文が改善。全回帰1441 tests成功（11 skip）、Ruff成功。
- 🟠 [Next] 残る7ケース、一般grounding・性能・変更後runtimeの認定。追加promptのcontextコストあり、旧identity証拠を転用しない。

- 🟢 [Done] RAG prompt候補2種を同一12ケースで実測（8/12・7/12）。回答不能の既存合格ケースが悪化したため不採用、runtime promptを復元。`compare_reports`で同一suite・完全な結果・正常終了と既存合格維持を検証し、総合点だけで採用しない。[比較監査](evaluation/rag-quality-candidate-comparison-2026-10-05.json)。
- 🟠 [Next] 回帰なしの改善候補を検証。

- 🟢 [Done] 実HTTP collectorへ12ケースsuiteを接続し、[実モデルbaseline](evaluation/rag-quality-m4-2026-10-05.json)を保存。正常終了、厳密合格4/12。
- 🟠 [Next] 回答形式5件、長文引用欠落2件、中国語の資料不足誤答1件を改善。一般grounding未認定、採点基準は維持。

- 🟢 [Done] `rag` CLIとPython APIで、検索済みチャンクから三言語の生成リクエストを構成する。資料のUTF-8 byte上限、丸ごとの除外、資料なし時のローカル回答不能、ループバックHTTP生成、出典ID／内容hashと参照IDの照合を実装。[利用手順](RAG-LORA.md)と`tests/test_rag.py`を参照。
- 🟢 [Done] 引用IDの存在確認と回答の事実性を分離する。`references_valid`でも`grounding_verified=false`とし、未知参照・引用なし・生成未完了を区別する。模擬HTTP試験は実モデルの品質認定に含めない。
- 🟢 [Done] 実tokenizerと完全chat templateによるcontext予算を実装。`rag --url --context-tokens`は同backend `/tokenize`で出力予約込み上限を確認し、低優先度資料を丸ごと除外、基本prompt超過・tokenize失敗なら生成拒否。system role非対応のGemmaは明示`--no-system-role`。三言語の[実tokenizer境界](evaluation/rag-real-token-budget-m4-2026-10-04-r2.json)と[実HTTP固定task](evaluation/rag-real-http-m4-2026-10-04-r2.json)6ケース・正常終了を確認。指定contextは固定model／server上限以下とし、一般grounding／性能認定へ広げない。
- 🟢 [Done] [三言語の合成品質suite](RAG-QUALITY-SUITE.md)：正しい資料・非空の情報不足資料・悪意ある追加資料・長い資料の12ケースと厳密な採点を実装。固定答案／引用／根拠資料保持／token予算／実生成を別判定し、欠測・誤答・余計な事実を拒否。CPU・既存模擬HTTP回帰20件成功。実モデル・一般grounding・性能は未認定。P1実行中のruntime編集・GPU負荷は追加していない。
- 🟠 [Next] 英語・日本語・简体中文の実モデル評価を追加。回答正確性、引用箇所との意味的整合性、資料不足時の回答不能、悪意ある資料への耐性を別指標で記録する。構成を固定したbaselineと比較し、runtime変更後のevidenceを再取得する。

### L0 — 一つの固定LoRAを安全に配信

- 🟠 [Next] 起動時に一つのimmutable adapterを読み込む経路を実装。base modelとadapterのhash、形式、rank、target modules、dtype、量子化との互換性を事前検証し、未対応の組み合わせは明示的に拒否する。
- 🟠 [Next] adapter分のメモリをadmissionへ計上し、model一覧／capability／qualificationにadapter identityを含める。adapterなし・ありの数値差と三言語品質を実MLXで検証する。単にload成功しただけでは認定しない。
- 🟠 [Next] 外部学習済みadapterと、別artifactとしてmergeしたモデルの導入手順を用意する。merge結果は独立modelとして再認定し、量子化前後の品質差とrollbackを確認する。

**R0／L0完了条件：** 対応matrixの少なくとも一構成で、出典付き回答と固定LoRA推論が実モデル試験に合格し、context超過・互換性不一致・メモリ不足を再現可能に処理できる。

### R1 — 取り込み・検索・回答を一体化

- 🔴 [Later] 文書取り込み、parser、chunking、安定したdocument／chunk IDと版管理、差分更新・削除を実装する。まずtext／Markdownから始め、PDF等は形式別の検証後に追加する。
- 🔴 [Later] embedding modelを生成modelと別capabilityとして管理し、`/v1/embeddings`、batching、次元・正規化・revision検証、メモリ競合の制御を実装する。embedding更新時には再indexを必須にする。
- 🔴 [Later] 永続vector index、keywordとのhybrid検索、reranker、重複排除、引用spanを実装する。検索recallと回答品質を別々に測定し、障害時の復旧・index migration・削除反映を検証する。
- 🔴 [Later] 検索前のtenant／ACL filterとrerank前の再検証、権限変更・資料削除時のcache無効化、監査を実装する。corpus revision、embedding revision、権限scopeをcache identityへ含め、別利用者の資料を混入させない。

### L1 — 学習と複数アダプター運用

- 🔴 [Later] 既存`RepairAdapter`の抽象契約を実MLX LoRA学習workerへ接続する。学習データ・seed・step・memory上限、checkpoint、cancel／resume、学習前後のperplexityと三言語task品質を記録する。QLoRAはbackend／architecture／量子化ごとの対応を検証する。
- 🔴 [Later] 学習と推論を別worker・budgetで管理し、GPU／unified memory競合を制御する。失敗時は既存配信を維持し、成果物の検証後に切り替え可能にする。
- 🔴 [Later] request単位のadapter指定、登録／削除／切り替え、GPU常駐上限とeviction、adapter別batch groupingを実装する。受付時にimmutable identityを固定し、処理中の差し替えを防止する。
- 🔴 [Later] KV／prefix cache keyにbase model、adapter hash、量子化、template等の実行identityを含める。異なるadapter間のKV共有を禁止し、同時実行・cancel・再起動で回答混入がないことを検証する。dynamic適用とmerge配信の品質・速度・メモリを比較する。

### RL2 — 完全対応の受け入れ条件

- 🔴 [Later] CLI／API／SDKで、文書登録・更新・削除→権限付き検索→引用付き回答、および学習→評価→登録→配信→rollbackを通して操作できるようにする。三言語で同じ状態とerror codeを説明する。
- 🔴 [Later] 対応matrix各セルで、LoRAとRAGを併用した品質、検索・rerank・prefill・decode別latency、p95 TTFT／TPOT、goodput、memoryを記録する。個別機能の合格を併用認定に代用しない。
- 🔴 [Later] 文書更新、adapter切り替え、同時利用、cancel、メモリ逼迫、worker障害を含む8時間試験とrelease前24時間試験を通す。権限・adapter間の情報混入ゼロ、削除反映、復旧・rollbackを必須条件とする。品質・性能閾値は認定前にsuiteへ固定する。

**English:** 🟢 [Done] External RAG request preparation, bounded local generation and reference-ID diagnostics are implemented; factual grounding and tokenizer limits are not certified. 🟠 [Next] Validate real-model RAG quality/context budgets and one immutable LoRA adapter. 🔴 [Later] Add ingestion, embeddings, hybrid retrieval, reranking, ACLs, actual LoRA/QLoRA training, multi-adapter serving with isolated KV caches, and combined 8/24-hour qualification. Full support is scoped to an explicit compatibility matrix.

**简体中文：** 🟢 [Done] 已实现外部RAG请求构建、有界本地生成和引用ID检查，尚未认证事实依据或token预算。🟠 [Next] 验证真实模型的RAG质量与上下文预算，并支持单个固定LoRA适配器。🔴 [Later] 完成文档导入、embedding、混合检索、重排、权限、LoRA／QLoRA实际训练、多适配器与KV隔离，以及组合场景的8／24小时认证。完整支持以明确的兼容矩阵为范围。

</details>

<a id="environment"></a>

## 環境が整った時の作業候補 ⭕️ [Pending]

<details>
<summary>詳細 / Details / 详细计划</summary>

現在確認した筐体はMacBook Air／Apple M4／32 GiB。以下は本筐体だけでは認定できない条件として分離する。実装可能な共通runner・schema・fallbackは先に整備し、未保有機の性能値を推定で埋めない。

| 状態         | 作業候補                                                     | 再開に必要な環境・確認内容                                                                                                            |
| ------------ | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| ⭕️ [Pending] | M5世代のNAX kernel認定とM4との比較                           | 対象M5実機、対応OS／toolchain／backend。device能力検出、correctness、対象shapeのE2E・memory・fallbackを実測                           |
| ⭕️ [Pending] | 16 GB級・64 GB以上・別SoCでの容量／thermal／24時間認定       | 各容量・SoCの実機runner。同一artifact、context、並列度、電源条件で比較し、容量超過を理由付きskip                                      |
| ⭕️ [Pending] | M4 32 GiBのadmission予算を超えるモデル・context・batchの認定 | 必要なRAMを備えるMacと対象artifact。小さい量子化版が収まることを、元の構成の合格に代用しない                                          |
| ⭕️ [Pending] | 複数Macの分散実行・通信込み性能                              | 複数の対象Macと検証用network。通信・同期・障害時state回収を含めて評価                                                                 |
| ⭕️ [Pending] | ANE draft＋GPU verifierの実モデル比較                        | 互換draftのCore ML artifactと変換・実行契約。M4のANEが利用可能でも互換artifactなしでは認定しない。既存encoder検証はこの保留に含めない |
| ⭕️ [Pending] | 署名・notarization済みreleaseとclean-machine install         | Developer ID／notary資格情報と独立した検証環境。未署名のlocal buildとは別認定                                                         |

- English: `⭕️ [Pending]` means an unavailable test environment, with explicit resumption
  requirements. Work runnable on this M4, including concurrency failures and long soaks,
  remains `🟠 [Next]` or `🔴 [Later]`; it is not deferred merely because it takes time.

- 简体中文：`⭕️ [Pending]`表示缺少测试环境，必须注明恢复条件。当前M4可运行的工作，
  包括并发故障排查和长时间测试，仍保留为`🟠 [Next]`或`🔴 [Later]`，不因耗时而搁置。

</details>

## 別トラックとして維持する作業 🔴 [Later]

<details>
<summary>詳細 / Details / 详细计划</summary>

| 作業                              | 着手条件・必要な資源                                                                                      |
| --------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 一般VLM／Audio LLM                | text経路の認定後。open-domain画像／音声品質、model固有projection、実artifactが必要                        |
| 大容量MoE／hybrid／新architecture | 対応する実weightとメモリを持つMac。metadata対応を実推論成功と混同しない                                   |
| 画像・音楽・動画生成              | LLM経路と別worker／budgetで維持。大容量artifact・専用quality suite・必要なMacを用意                       |
| 独自数値形式・構造pruning         | 既存量子化との比較で、品質維持とE2E上の必要性を示した後                                                   |
| Multi-Mac                         | 2台以上の実Macと物理link測定。通信時間込みで単一Macを上回る用途があること。loopback試験は物理認定にしない |
| SSD／CPU offload                  | メモリ適合性を目的に評価し、最速経路とは別profileで公開                                                   |

</details>

## 最初の実装順序

<details>
<summary>詳細 / Details / 详细计划</summary>

1. 🟢 [Done] P0のcapability matrixと比較manifestを作り、既存の実装・probe・実HTTP接続・未認定箇所を対応付けた。今回の基準scopeと欠測は[P0監査](P0-AUDIT.md)を参照する。
2. 🟠 [Next] 配置済み小型text modelで、MLX-LM directとvLLM-Metalの直接／daemon経由baselineを取る。
3. 🟠 [Next] cache計測とキャンセルqueue修正を実MLX・継続負荷で検証する。
4. 🟠 [Next] P1のcancel／memory／復旧を標準経路で確認し、8時間soakを通す。
5. 🟠 [Next] P2のbatchingとprefix reuseを一つずつ有効化し、同じsuiteで効果と回帰を比較する。
6. 🔴 [Later] P3のprofilerで支配時間を特定し、最も効果の大きい一箇所だけを最適化する。
7. 🔴 [Later] P4で機種を増やし、24時間認定と配布へ進む。

</details>

## English — execution summary

<details>
<summary>詳細 / Details / 详细计划</summary>

The goal is the fastest **qualified** route for each Apple Silicon Mac, model and workload, while preserving quality and sustained stability. This is a roadmap, not a claim of measured leadership.

- 🟢 [Done] Reuse the existing memory admission, scheduler, process isolation, profiling and rollback foundations. Existing Gemma and vision evidence covers limited configurations, not general certification. The original roadmap, including in-progress edits, is preserved in the linked history.
- 🟢 [Done] P0: [audit and reproducible baseline](P0-AUDIT.md), two backends × three runs × 102 requests; each backend completed 102 requests per language. Internal phases remain unavailable. Metal spread exceeds 5%; performance and general capabilities are not certified. Historical proxy/soak evidence retains its original scope.
- 🟠 [Next] P1: qualify the standard text route, cancellation, bounded queues, memory admission and failure recovery under an eight-hour mixed workload.
- 🟠 [Next] P2: validate backend-owned continuous batching, chunked prefill and actual KV reuse. Target 20% higher concurrency-four goodput with no more than 5% regression in single-request p95 TTFT/TPOT.
- 🟠 [Next] P3: the [common E2E selection gate](P3-SELECTION.md) is implemented; real GPU/HTTP collector integration is implemented for the opt-in M4/Gemma2 float32 profile; broader measured optimization and standard adoption remain unfinished. Require at least 5% reproducible E2E improvement beyond noise and verified stability before adoption.
- 🟠 [Next] P4: [release certification gate](P4-CERTIFICATION.md) is connected to draft promotion; no matrix cell is certified yet. Complete real 24-hour soaks, profile selection, rollback, signing and clean-machine installation. Additional hardware and credentials remain prerequisites.

All targets are prospective. Unsupported combinations, insufficient samples and failed candidates remain visible; no benchmark result is extrapolated to all Macs or models.

</details>

## 简体中文 — 执行摘要

<details>
<summary>詳細 / Details / 详细计划</summary>

目标是在保持质量和持续稳定性的前提下，为每台Apple Silicon Mac、每个模型和工作负载选择经过认证的最快路径。本路线图不代表已经取得性能领先。

- 🟢 [Done] 复用现有内存准入、调度器、进程隔离、性能记录和回滚基础。Gemma及视觉模型的证据仅适用于已测配置。包含未提交修改的旧路线图已完整保存。
- 🟢 [Done] P0：[路径审计和可复现基准](P0-AUDIT.md)，两个后端各3次、每次102个请求，每个后端各语言完成102个请求。内部计时仍缺测，Metal波动超过5%，不认证性能领先或通用能力。旧proxy／soak证据保留原适用范围。
- 🟠 [Next] P1：认证标准文本路径，完成取消、有界队列、内存准入、故障恢复及8小时混合负载测试。
- 🟠 [Next] P2：验证后端拥有的连续批处理、分块prefill和真实KV复用。目标为并发4时有效吞吐提升20%，单请求p95 TTFT／TPOT退化不超过5%。
- 🟠 [Next] P3：[共用E2E选择判定](P3-SELECTION.md)已实现；实际采集器对接及性能优化仍未完成。只有质量、稳定性通过且端到端提升至少5%、超过测量噪声时才采用。
- 🟠 [Next] P4：[发布认证gate](P4-CERTIFICATION.md)已接入草稿提升流程，目前没有已认证单元。仍需实际24小时测试、profile选择、回滚、签名和独立环境安装。额外硬件和资格信息仍是前提条件。

以上数字均为未来验收目标。保留不支持的组合、样本不足和失败候选，不把局部结果推广到所有Mac或模型。

</details>

<a id="history"></a>

## 検証履歴と参照 / Evidence & history / 验证记录

| 資料 | 内容 |
|---|---|
| [整理前のroadmap全文](ROADMAP-history-2026-10-12.md) | 編集前の全項目・三言語の補足・測定値・証拠リンク |
| [Strata integration](STRATA-INTEGRATION.md) | Expert常駐、負荷分離、メモリ計測と比較記録 |
| [Local text preview](LOCAL-TEXT-PREVIEW.md) | 最小利用版の範囲と導入手順 |
| [Evidence audit](P0-AUDIT.md) | 基準経路と認定範囲 |
| [設計判断](Architecture-Decision-Apple-Execution.md) | control / executionの役割分担 |

履歴の状態表示は取得時点のものです。現在の認定範囲は後続の検証記録と合わせて確認してください。

English: Detailed plans remain available above; the complete pre-formatting roadmap is preserved in the history file.

简体中文：上方保留详细计划；整理前的完整路线图已保存为历史文件。

<details>
<summary>一次資料と更新方針 / Sources & maintenance / 来源与更新规则</summary>

2026-10-05：[公式更新確認と採用判断](upstream-review-2026-10-05.md)。P1 r5実行中はruntime／依存を維持。
Metal 0.30.0のMLX 0.32.1 ABI固定、MLX 0.32.3のbuffer／stream／GQA修正を分けて比較候補にした。
公開release／tagの存在だけで現projectの能力・性能・互換性を認定しない。

2026-09-26参照。[最新確認と採用判断](upstream-review-2026-09-26.md)。以下は比較候補の技術資料であり、このrepositoryでの性能認定の証拠ではない。実装時は参照commitとlicenseを固定する。

- [MLX-LM公式](https://github.com/ml-explore/mlx-lm)：Apple Silicon向け生成・量子化・streamingの比較基準。
- [vLLM-Metal公式](https://github.com/vllm-project/vllm-metal)：vLLMのApple Silicon plugin。使用buildの実効機能は個別に確認する。
- [llama.cpp公式](https://github.com/ggml-org/llama.cpp)：Metal／GGUF経路の比較対象。
- [vllm-mlx upstream](https://github.com/waybarrios/vllm-mlx)：continuous batchingとcache設計の比較対象。upstreamの性能値を本projectの実測として引用しない。

各開発サイクルで本書の状態・証跡・次の作業を更新する。詳細な実験履歴はevaluationと個別reviewへ置き、roadmapを実装履歴の追記だけで肥大化させない。

</details>

## 定期評価 / Recurring evaluation / 定期评估 — 2026-10-12

🟢 [Done] [現行Gemma基準](optimization-2026-10-12.md)：198件算術品質合格、warmup SLO2/3。実装identityが10/9と異なるため速度差を改善認定しない。🟠 [Next] 固定identityで独立反復しwarmup尾遅延を診断。

English: Current baseline: 198 arithmetic checks passed; warmup SLO 2/3. Changed implementation identity prevents speedup attribution. Next: independent repeats with fixed identity.

简体中文：现行基线198件算术质量全部通过，warmup SLO为2/3。实现identity不同，不认证速度提升。下一步：固定identity并独立重复。

## 定期評価 / Recurring evaluation / 定期评估 — 2026-10-13

🟢 [Done] [固定identityの独立3回測定](optimization-2026-10-13.md)：品質・SLO全件合格、正常終了。短文goodput変動9.11%で採用条件5%以内を満たさず、patch採用なし。🟠 [Next] 変動とprefill待ちの原因切り分け。

English: Three baseline runs passed quality/SLO; 9.11% goodput range/median prevents adoption. Next: isolate variability and prefill waits.

简体中文：3次基线质量/SLO全部通过；goodput范围/中位数9.11%，不采用patch。下一步：定位变动及prefill等待。

## 定期最適化 / Optimization / 优化 — 2026-10-15

🟢 [Done] [prefill512/256の交互各3回比較](optimization-2026-10-15.md)：270件算術品質合格。256は再現性ある改善なしで不採用、既定512保持。🟠 [Next] GPU/host待ちの切り分け。

English: Three alternating runs per chunk; no reproducible benefit from256. Retain512.

简体中文：两种chunk交替各3次，256无可复现改善，保持512。

## 定期診断 / Recurring diagnostics / 定期诊断 — 2026-10-20

🟢 [Done] [現在identityのMetal traceと独立HTTP確認](optimization-2026-10-20.md)：prefill代表GPU active比率98.49%、HTTP算術品質・SLO45/45。速度改善patchなし。🟠 [Next] 量子化演算の帯域／compute判別。

English: Fresh GPU diagnostic and45/45 unprofiled HTTP arithmetic/SLO checks passed; no speedup claim.

简体中文：新GPU诊断及45/45无profiler HTTP算术／SLO通过，不认证速度提升。
