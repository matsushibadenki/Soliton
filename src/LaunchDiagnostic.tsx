import { CircleAlert, CircleCheck, RefreshCw, Settings2 } from "lucide-react";
import type { Language } from "./i18n";
import { words } from "./i18n";
import { inspectionReasons } from "./VllmInspection";

export type LaunchIssue = { code: string; field: string; blocking: boolean };

const messages: Record<string, Record<Language, string>> = {
  checking: { en: "Checking settings…", ja: "設定を確認中…", zh: "正在检查设置…" },
  checked: { en: "Startup checks passed", ja: "起動前の確認が完了しました", zh: "启动前检查已通过" },
  fix: { en: "Go to setting", ja: "設定箇所を開く", zh: "定位到设置项" },
  launchFailed: { en: "Startup failed. Check the log and retry.", ja: "起動できませんでした。ログを確認して再試行してください。", zh: "启动失败，请查看日志并重试。" },
  edited: { en: "Save changes to recheck.", ja: "設定を保存すると再確認します。", zh: "保存设置后重新检查。" },
  failed: { en: "Check failed. Retry.", ja: "確認に失敗しました。再確認してください。", zh: "检查失败，请重试。" },
  config: { en: "Choose a Strata configuration with its model and engine installed.", ja: "モデルと実行環境がそろったStrata設定を選択してください。", zh: "请选择已安装模型和引擎的 Strata 配置。" },
  server: { en: "Choose a Strata folder containing the server.", ja: "サーバーを含むStrataフォルダを選択してください。", zh: "请选择含服务器的 Strata 目录。" },
  python: { en: "Select the Python executable for this engine.", ja: "このエンジン用のPython実行ファイルを選択してください。", zh: "请选择此引擎的 Python 可执行文件。" },
  controller: { en: "Select the folder containing vllm_apple/cli.py.", ja: "vllm_apple/cli.py を含むフォルダを選択してください。", zh: "请选择包含 vllm_apple/cli.py 的目录。" },
  modelDir: { en: "Set the absolute path to a local model folder.", ja: "ローカルモデルのフォルダを絶対パスで指定してください。", zh: "请填写本地模型目录的绝对路径。" },
  executable: { en: "Select the backend executable.", ja: "バックエンドの実行ファイルを選択してください。", zh: "请选择后端可执行文件。" },
  evidence: { en: "Select an existing qualification JSON file.", ja: "資格確認済みのJSONファイルを選択してください。", zh: "请选择已有的验证凭据 JSON 文件。" },
  profile: { en: "Check the controller and SSD profile settings.", ja: "コントローラーとSSD設定を確認してください。", zh: "请检查控制器与 SSD 配置。" },
  scripts: { en: "Select the folder with all MLX SSD runtime scripts.", ja: "MLX SSDの実行スクリプト一式を含むフォルダを選択してください。", zh: "请选择包含全部 MLX SSD 运行脚本的目录。" },
  store: { en: "Select the prefix-store executable.", ja: "prefix-storeの実行ファイルを選択してください。", zh: "请选择 prefix-store 可执行文件。" },
  cache: { en: "Set an absolute path to a private SSD cache folder.", ja: "自分だけが使えるSSDキャッシュの絶対パスを指定してください。", zh: "请填写私有 SSD 缓存目录的绝对路径。" },
  gemma2: { en: "Choose an MLX Gemma 2 2B model for SSD reuse.", ja: "SSD再利用用のMLX Gemma 2 2Bモデルを選択してください。", zh: "请选择用于 SSD 复用的 MLX Gemma 2 2B 模型。" },
  omniRuntime: { en: "Choose the runtime folder containing llama or llama-server.", ja: "llama または llama-server を含む実行フォルダを指定してください。", zh: "运行目录应包含 llama 或 llama-server。" },
  gguf: { en: "Set the path to the Omni GGUF model.", ja: "OmniのGGUFモデルを指定してください。", zh: "请指定 Omni GGUF 模型。" },
  projector: { en: "Select the matching GGUF projector.", ja: "対応するGGUFプロジェクターを指定してください。", zh: "请指定匹配的 GGUF 投影器。" },
  media: { en: "Set an absolute path to a private media folder.", ja: "自分だけが使えるメディアフォルダの絶対パスを指定してください。", zh: "请填写私有媒体目录的绝对路径。" },
  ffmpeg: { en: "Check ffmpeg and ffprobe in /opt/homebrew/bin.", ja: "/opt/homebrew/bin の ffmpeg と ffprobe を確認してください。", zh: "请检查 /opt/homebrew/bin 中的 ffmpeg 和 ffprobe。" },
  mlxOnly: { en: "Select MLX for the PHOTON revision reader.", ja: "PHOTONの版比較にはMLXを選択してください。", zh: "请为 PHOTON 版本对比选择 MLX。" },
  reader: { en: "Restore the bundled Photon reader files.", ja: "同梱のPhoton読解ファイルを復元してください。", zh: "请恢复随附的 Photon 阅读器文件。" },
  torch: { en: "Use Python with PyTorch and safetensors.", ja: "PyTorchとsafetensorsが使えるPythonを指定してください。", zh: "请选择支持 PyTorch 和 safetensors 的 Python。" },
  mlx: { en: "Use Python with MLX and MLX LM on Apple Silicon.", ja: "Apple SiliconでMLXとMLX LMが使えるPythonを指定してください。", zh: "请在 Apple Silicon 上使用支持 MLX 和 MLX LM 的 Python。" },
  chat: { en: "Choose a compatible local chat model or select the reader.", ja: "対応するチャットモデルか読解モデルを選択してください。", zh: "请选择兼容的本地聊天模型或阅读器。" },
  qualification: { en: "Check that qualification matches this runtime and model and has not expired.", ja: "資格情報の有効期限と実行環境・モデルの一致を確認してください。", zh: "请检查验证凭据是否有效，并与运行环境和模型匹配。" },
};

export function LaunchDiagnostic({ language, issue, checking, locked, refresh }: {
  language: Language; issue?: LaunchIssue | null; checking: boolean;
  locked: boolean; refresh: () => void;
}) {
  const code = checking ? "checking" : issue?.code ?? "checked";
  const label = messages[code]?.[language] ?? inspectionReasons(language)[code] ?? messages.failed[language];
  const fix = messages.fix[language];
  const retry = words[language].refresh;
  return <div className="launch-diagnostic" data-check={code}>
    {!checking && (issue ? <CircleAlert size={15} /> : <CircleCheck size={15} />)}
    <span role="status">{label.split(/(llama-server|vllm_apple\/cli\.py|prefix-store)/).map((part, index) =>
      index % 2 ? <bdi key={index}>{part}</bdi> : part)}</span>
    {!checking && issue?.field && <button type="button" className="icon-button" disabled={locked}
      title={fix} aria-label={fix} onClick={event => {
        const details = event.currentTarget.closest(".engine-settings-body")?.querySelector("details");
        if (!details) return;
        details.open = true;
        const field = details.querySelector<HTMLElement>(`[data-launch-field="${issue.field}"]`);
        const target = field?.matches(":disabled") ? details.querySelector<HTMLElement>("[data-launch-field=ssdPersistence]") : field;
        target?.focus();
        target?.scrollIntoView({ block: "center" });
      }}><Settings2 size={16} /></button>}
    <button type="button" className="icon-button" title={retry} aria-label={retry}
      disabled={locked || checking} onClick={refresh}><RefreshCw size={15} /></button>
  </div>;
}
