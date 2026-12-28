import { useEffect, useRef, useState } from "react";
import { Ban, CheckCircle2, CircleHelp, Info, ScanSearch } from "lucide-react";
import { request } from "./client";
import type { Language } from "./i18n";

const engines = {
  vllmApple: "vLLM-Apple",
  mlxPrefix: "MLX SSD",
  strata: "Strata",
  photon: "Photon-apple",
  lfm3Omni: "LFM3-Omni",
};
const stages = ["train", "convert", "verify", "apply"] as const;
const icons = { eligible: CheckCircle2, review: CircleHelp, blocked: Ban };
type Decision = { state: keyof typeof icons; reason: string };
type Target = Record<(typeof stages)[number], Decision> & {
  engine: keyof typeof engines;
};
export type Budget = {
  requiredBytes: number;
  shortRequiredBytes?: number;
  availableBytes: number | null;
  limitBytes: number | null;
  diskRequiredBytes: number;
  diskFreeBytes: number | null;
  peakBytes: number | null;
};
type Plan = {
  budget: Budget | null;
  blocker: string | null;
  targets: Target[];
  familyIssue?: {
    reason: string;
    section: "training" | "evaluation";
    row: number;
    training?: number;
    evaluation?: number;
  };
};

const messages = {
  check: ["Check training", "学習前チェック", "训练前检查"],
  limit: ["Memory limit (MiB)", "メモリ上限（MiB）", "内存上限（MiB）"],
  auto: ["Auto", "自動", "自动"],
  help: [
    "0 uses available memory with at least 1 GiB or 20% reserved, whichever is larger. The worker is sampled every 0.5 s. Select a result for details.",
    "0 は自動。利用可能メモリの20%と1 GiBのうち大きい方を確保し、実行中は0.5秒ごとに監視します。判定を選ぶと理由を表示します。",
    "0 表示自动。预留可用内存的 20% 或 1 GiB，取较大值。每 0.5 秒检查一次。选择判定可查看原因。",
  ],
  estimate: ["Memory estimate", "推定メモリ", "预计内存"],
  budget: ["Effective limit", "実際の上限", "实际上限"],
  available: ["Available memory", "利用可能メモリ", "可用内存"],
  diskSpace: [
    "Disk needed / free",
    "ディスク 必要量 / 空き",
    "磁盘需求 / 可用",
  ],
  peak: ["Worker peak", "ワーカーのピーク", "进程峰值"],
  engine: ["Engine", "エンジン", "引擎"],
  train: ["Train", "学習", "训练"],
  convert: ["Convert", "変換", "转换"],
  verify: ["Verify", "検証", "验证"],
  apply: ["Apply", "適用", "启用"],
  eligible: ["Eligible", "候補", "可尝试"],
  review: ["Unverified", "要検証", "待验证"],
  blocked: ["Blocked", "不可", "不可用"],
  staleDraft: [
    "Reload the changed draft.",
    "変更された下書きを再読み込みしてください。",
    "请重新加载已更改的草稿。",
  ],
  model: [
    "Select an absolute model folder.",
    "モデルフォルダを絶対パスで指定してください。",
    "请使用模型目录的绝对路径。",
  ],
  gguf: [
    "Training requires the source weights before GGUF conversion.",
    "学習にはGGUF変換前の重みが必要です。",
    "训练需要转换为 GGUF 之前的原始权重。",
  ],
  config: [
    "Check config.json and the model dimensions.",
    "config.json とモデルの次元を確認してください。",
    "请检查 config.json 和模型维度。",
  ],
  layers: [
    "Reduce the number of adapter layers.",
    "アダプターの層数を減らしてください。",
    "请减少适配器层数。",
  ],
  tokenizer: [
    "Add the local tokenizer files.",
    "トークナイザーが見つかりません。",
    "缺少本地分词器文件。",
  ],
  weights: [
    "Check the Safetensors files and shard sequence.",
    "Safetensorsの重みと分割ファイルの連番を確認してください。",
    "请检查 Safetensors 权重与分片序号。",
  ],
  python: [
    "Select a local Python executable with MLX-LM.",
    "MLX-LMを含むPythonの実行ファイルを指定してください。",
    "请选择已安装 MLX-LM 的本地 Python 可执行文件。",
  ],
  tokenCheck: [
    "At this limit, only short inputs on a verified runtime can run. Token counts are checked before loading weights.",
    "この上限では検証済み環境で短い入力のみ学習できます。重みを読む前にトークン数を確認します。",
    "此上限仅支持已验证环境中的短输入。加载权重前会检查词元数。",
  ],
  modelChanged: [
    "Model files changed. Check training again.",
    "モデルが変更されました。学習前チェックをやり直してください。",
    "模型文件已更改，请重新进行训练前检查。",
  ],
  memory: [
    "Estimated memory exceeds the limit.",
    "推定メモリが上限を超えています。",
    "预计内存超过上限。",
  ],
  disk: [
    "Insufficient disk space for training.",
    "学習用のディスク空き容量が不足しています。",
    "训练所需磁盘空间不足。",
  ],
  capacity: [
    "Resource measurements unavailable.",
    "メモリまたは空き容量を計測できません。",
    "无法测量内存或磁盘空间。",
  ],
  memoryExceeded: [
    "Worker stopped after exceeding the memory limit.",
    "メモリ上限を超えたため学習を停止しました。",
    "内存超过上限，训练已停止。",
  ],
  training: ["Training", "学習", "训练"],
  evaluation: ["Test", "評価", "评估"],
  familyMissing: [
    "Fill in every family ID when using development questions. Otherwise, you can leave all IDs blank.",
    "全行に系列IDを入力してください。調整用がない場合のみ全行を空欄にできます。",
    "请填写全部同源组 ID。仅在没有调参样本时可全部留空。",
  ],
  splitOverlap: [
    "Keep each family in either development or final evaluation.",
    "同じ系列は調整用か最終評価用のどちらかにまとめてください。",
    "同源问题只能用于调参或最终评估中的一项。",
  ],
  trialLanguages: [
    "Include an edit check and an unrelated check for each development language.",
    "調整用の各言語に、編集内容を問う質問と無関係な質問の両方が必要です。",
    "调参集中的每种语言都需要编辑目标问题和无关问题。",
  ],
  trialModel: [
    "Automatic selection requires Gemma 2 2B 4-bit. Choose manual settings for this model.",
    "自動選択はGemma 2 2B 4-bit専用です。このモデルでは手動設定を使ってください。",
    "自动选择仅支持 Gemma 2 2B 4-bit。请为此模型使用手动设置。",
  ],
  trialRuntime: [
    "Automatic selection requires MLX 0.32.2 and MLX-LM 0.32.0.",
    "自動選択にはMLX 0.32.2とMLX-LM 0.32.0が必要です。",
    "自动选择需要 MLX 0.32.2 和 MLX-LM 0.32.0。",
  ],
  developmentCoverage: [
    "Include both an edit check and an unrelated question in development.",
    "調整用には、編集内容を問う質問と無関係な質問の両方が必要です。",
    "调参集需要同时包含编辑目标问题和无关问题。",
  ],
  finalCoverage: [
    "Final evaluation needs target, paraphrase, indirect and locality questions.",
    "最終評価用には対象知識・言い換え・間接質問・無関係な質問の4種類が必要です。",
    "最终评估须包含目标、改写、间接和无关问题。",
  ],
  familyOverlap: [
    "Keep each family in either training or tests.",
    "同じ系列の質問は学習用か評価用のどちらかにまとめてください。",
    "同源问题只能放在训练集或评估集中的一处。",
  ],
  leakage: [
    "Use unique evaluation questions outside the training set.",
    "評価用の質問は学習用や他の評価用と重複しないようにしてください。",
    "评估问题不能与训练问题或其他评估问题重复。",
  ],
  data: [
    "Complete the experiment, training pairs and evaluation rules.",
    "実験名・出典・学習例・評価条件を確認してください。",
    "请检查实验名、来源、训练样本与评估规则。",
  ],
  omniSource: [
    "Omni needs a trainable source and reviewed tools.",
    "Omni用の学習可能な元モデルとツールが必要です。",
    "Omni 需要可训练的原模型及审核过的工具。",
  ],
  pinnedPair: [
    "Omni requires the approved model and projector pair.",
    "Omniは検証済みの重みと投影器の組み合わせに限定されます。",
    "Omni 仅支持已验证的模型与投影器组合。",
  ],
  readout: [
    "PHOTON needs a separate evidence readout trainer.",
    "PHOTONには根拠判定層専用の学習処理が必要です。",
    "PHOTON 需要独立的证据读出层训练流程。",
  ],
  evidence: [
    "Check source locations and abstention separately.",
    "原文位置と「不明」の判定に別途検証が必要です。",
    "需单独验证原文位置与「未知」判定。",
  ],
  activation: [
    "Applying derived models is not available yet.",
    "学習済みモデルの適用は未対応です。",
    "暂不支持启用派生模型。",
  ],
  layout: [
    "This source does not match the target profile.",
    "この元モデルは対象の構成に一致しません。",
    "原模型与目标配置不匹配。",
  ],
  backend: [
    "Select MLX LM in vLLM-Apple.",
    "vLLM-AppleでMLX LMを選択してください。",
    "请在 vLLM-Apple 中选择 MLX LM。",
  ],
  loader: [
    "Check MLX-LM loader support for this architecture.",
    "この形式のMLX-LM対応を確認してください。",
    "需检查 MLX-LM 是否支持此架构。",
  ],
  qlora: [
    "QLoRA candidate. The worker checks the actual model.",
    "QLoRA候補です。実モデルは起動時に確認します。",
    "可尝试 QLoRA，启动时检查实际模型。",
  ],
  lora: [
    "LoRA candidate. The worker checks the actual model.",
    "LoRA候補です。実モデルは起動時に確認します。",
    "可尝试 LoRA，启动时检查实际模型。",
  ],
  exportDisk: [
    "Insufficient space for a separate export.",
    "別ファイルへの書き出し容量が不足しています。",
    "单独导出的空间不足。",
  ],
  fusion: [
    "Fusion into separate MLX weights still needs verification.",
    "MLX重みへの統合は未検証です。",
    "融合到独立 MLX 权重的流程尚未验证。",
  ],
  ggufExport: [
    "Verify F16 GGUF conversion after fusion.",
    "統合後のF16 GGUF変換は未検証です。",
    "融合后需验证 F16 GGUF 转换。",
  ],
  cache: [
    "Verify cache isolation and restart reuse.",
    "キャッシュ分離と再起動後の再利用を検証してください。",
    "需验证缓存隔离与重启复用。",
  ],
  metal: [
    "Check the converted model on Metal.",
    "変換後のモデルをMetalで検証してください。",
    "需在 Metal 上验证转换后的模型。",
  ],
  runtime: [
    "Requalify the exported model and runtime together.",
    "出力モデルと実行環境の再検証が必要です。",
    "需重新验证导出模型与运行环境的组合。",
  ],
} as const;

export function trainingText(language: Language, code: string) {
  return (
    messages[code as keyof typeof messages]?.[
      { en: 0, ja: 1, zh: 2 }[language]
    ] ?? code
  );
}

export function memorySize(bytes: number | null) {
  if (bytes == null) return "—";
  return bytes >= 2 ** 30
    ? (bytes / 2 ** 30).toFixed(2) + " GiB"
    : Math.ceil(bytes / 2 ** 20) + " MiB";
}

export function TrainingPlan({
  language,
  draft,
  revision,
  disabled,
  onLimit,
  onBlocked,
}: {
  language: Language;
  draft: { memoryLimitMiB: number };
  revision: number;
  disabled: boolean;
  onLimit: (value: number) => void;
  onBlocked: (blocked: boolean) => void;
}) {
  const t = (code: keyof typeof messages) => trainingText(language, code);
  const [plan, setPlan] = useState<Plan>();
  const [selected, select] = useState<{
    row: Target;
    stage: (typeof stages)[number];
  }>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const controller = useRef<AbortController | null>(null);
  const input = JSON.stringify({ draft, revision });
  useEffect(() => {
    setPlan(undefined);
    setError("");
    setPending(false);
    onBlocked(false);
    select(undefined);
    return () => controller.current?.abort();
  }, [input, disabled]);
  async function check() {
    const abort = new AbortController();
    controller.current = abort;
    setPending(true);
    onBlocked(false);
    setError("");
    setPlan(undefined);
    select(undefined);
    try {
      const response = await request(
        "/studio/knowledge",
        { action: "preflight", draft, revision },
        abort.signal,
      );
      const next: Plan = await response.json();
      if (!abort.signal.aborted) {
        setPlan(next);
        onBlocked(!!next.blocker);
      }
    } catch (e) {
      if (!abort.signal.aborted)
        setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (!abort.signal.aborted) setPending(false);
    }
  }
  const b = plan?.budget;
  const issue = plan?.familyIssue;
  function rowLink(section: "training" | "evaluation", row: number) {
    return (
      <button
        type="button"
        onClick={() =>
          document.getElementById(`family-${section}-${row}`)?.focus()
        }
      >
        {t(section)} {row}
      </button>
    );
  }
  return (
    <section className="training-plan" aria-label={t("check")}>
      <div className="training-controls">
        <label>
          {t("limit")}
          <input
            type="number"
            min={0}
            max={4194304}
            step={1}
            value={draft.memoryLimitMiB || ""}
            placeholder={t("auto")}
            onChange={(e) => onLimit(Number(e.target.value))}
          />
        </label>
        <span
          className="knowledge-info"
          role="img"
          tabIndex={0}
          title={t("help")}
          aria-label={t("help")}
        >
          <Info size={15} />
        </span>
        <button
          type="button"
          disabled={disabled || pending}
          aria-busy={pending}
          onClick={() => void check()}
        >
          <ScanSearch size={16} />
          {t("check")}
        </button>
      </div>
      {error && <p role="alert">{trainingText(language, error)}</p>}
      {b && (
        <dl>
          {(
            [
              [
                "estimate",
                b.shortRequiredBytes
                  ? [b.shortRequiredBytes, b.requiredBytes]
                      .map(memorySize)
                      .join(" – ")
                  : memorySize(b.requiredBytes),
              ],
              ["budget", memorySize(b.limitBytes)],
              ["available", memorySize(b.availableBytes)],
              [
                "diskSpace",
                memorySize(b.diskRequiredBytes) +
                  " / " +
                  memorySize(b.diskFreeBytes),
              ],
            ] as const
          ).map(([key, value]) => (
            <div key={key}>
              <dt>{t(key)}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      )}
      {plan && (
        <>
          {plan.blocker && (
            <p role="alert">
              {trainingText(language, plan.blocker)}
              {issue && issue.reason === plan.blocker && (
                <span className="training-issue">
                  {issue.training && rowLink("training", issue.training)}
                  {issue.evaluation && rowLink("evaluation", issue.evaluation)}
                  {rowLink(issue.section, issue.row)}
                </span>
              )}
            </p>
          )}
          {!plan.blocker &&
            b?.shortRequiredBytes &&
            b.limitBytes != null &&
            b.limitBytes < b.requiredBytes && (
              <p role="note">{t("tokenCheck")}</p>
            )}
          <table>
            <thead>
              <tr>
                <th>{t("engine")}</th>
                {stages.map((stage) => (
                  <th key={stage}>{t(stage)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {plan.targets.map((row) => (
                <tr key={row.engine}>
                  <th scope="row">{engines[row.engine]}</th>
                  {stages.map((stage) => {
                    const { state, reason } = row[stage];
                    const Icon = icons[state];
                    const detail = trainingText(language, reason);
                    const active =
                      selected?.row === row && selected.stage === stage;
                    return (
                      <td key={stage}>
                        <button
                          type="button"
                          data-state={state}
                          data-reason={reason}
                          title={detail}
                          aria-label={[
                            engines[row.engine],
                            t(stage),
                            t(state),
                            detail,
                          ].join(" · ")}
                          aria-pressed={active}
                          onClick={() =>
                            select(active ? undefined : { row, stage })
                          }
                        >
                          <Icon size={15} />
                          <span>{t(state)}</span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="training-detail" role="status">
            {selected ? (
              <span>
                {engines[selected.row.engine]} · {t(selected.stage)} ·{" "}
                {trainingText(language, selected.row[selected.stage].reason)}
              </span>
            ) : (
              (Object.keys(icons) as Array<keyof typeof icons>).map((state) => {
                const Icon = icons[state];
                return (
                  <span key={state} data-state={state}>
                    <Icon size={14} />
                    {t(state)}
                  </span>
                );
              })
            )}
          </div>
        </>
      )}
    </section>
  );
}
