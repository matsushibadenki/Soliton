import { useState } from "react";
import { words, type Language } from "./i18n";

export type Profile = {
  model: string;
  task: "text" | "media" | "voice" | "dispatch";
  engine: string;
  setup: "strata" | "strataConfig" | "shards" | "mlx" | "ssd" | "vllmMetal" | "media" | "voice" | "inkling" | "rwkv7" | "photon";
  experimental?: boolean;
  running?: boolean;
  selected?: boolean;
  supported?: boolean;
  context: number | null;
  output: number | null;
  runtime: boolean;
  evidence: boolean | null;
  version: string | null;
};

const labels = {
  en: {
    strataConfig: "Uses your local Strata configuration.",
    photon: "Experimental model trained to identify the final destination in a dispatch record. Select a Python environment with MLX 0.32.4 and MLX-LM 0.32.2.",
    experimental: "Experimental",
    running: "Running",
    unsupported: "Requires Apple Silicon with 32 GiB or more",
    inkling: "Select the pinned GGUF and a reviewed llama.cpp runtime in the Inkling configuration.",
    rwkv7: "Select the RWKV-7 configuration with the pinned Q6_K GGUF and a reviewed llama.cpp runtime.",
    mediaTask: "Media to text",
    evidenceFound: "Qualification file present · checked on use",
    evidenceMissing: "Qualification file needed",
    title: "Execution profiles",
    model: "Browse model support",
    task: "Task",
    text: "Text chat",
    voice: "Realtime voice",
    none: "No reviewed profile for this model and task.",
    ctx: "Tested context",
    out: "Output",
    config: "See model configuration",
    ready: "Runtime paths found",
    missing: "Check runtime paths",
    strata: "Prepare local SafeTensors with bundled Strata.",
    shards:
      "Select a supported complete shard set and prepare the Metal config.",
    vllmMetal: "Use the configured vLLM Metal backend.",
    mlx: "Set the MLX model directory, Python, backend executable and matching qualification.",
    ssd: "Set the MLX worker, SSD store, cache directory and volume-bound qualification.",
    media:
      "Select the official GGUF, projector and matching media qualification.",
    audio:
      "Configure the GGUF, projector, media and Realtime qualifications. Allow microphone access for recording.",
  },
  ja: {
    strataConfig: "指定したStrata構成を使用します。",
    photon: "配送記録から最終目的地を読み取る実験用モデルです。MLX 0.32.4とMLX-LM 0.32.2を導入したPythonを指定してください。",
    experimental: "実験機能",
    running: "実行中",
    unsupported: "32 GiB以上のApple Siliconが必要",
    inkling: "Inklingの設定で、固定のGGUFと検証済みのllama.cppを指定してください。",
    rwkv7: "固定のQ6_K GGUFと検証済みのllama.cppを指定したRWKV-7の設定を選んでください。",
    mediaTask: "画像・音声・動画へのテキスト回答",
    evidenceFound: "資格ファイルあり · 利用時に照合",
    evidenceMissing: "資格ファイルが必要",
    title: "実行プロファイル",
    model: "対応を調べるモデル",
    task: "用途",
    text: "テキストチャット",
    voice: "リアルタイム音声",
    none: "このモデルと用途に対応する検証済みプロファイルはありません。",
    ctx: "検証済みコンテキスト",
    out: "出力",
    config: "モデル設定を参照",
    ready: "ランタイムのパスを確認済み",
    missing: "ランタイムのパスを要確認",
    strata: "同梱のStrataでローカルのSafeTensorsを準備してください。",
    shards: "対応する全シャードを選び、Metal設定を準備してください。",
    vllmMetal: "設定済みのvLLM Metalバックエンドを使います。",
    mlx: "MLXモデルのフォルダ、Python、バックエンド実行ファイル、一致する資格情報を指定してください。",
    ssd: "MLXワーカー、SSDストア、保存先、そのボリュームの資格情報を指定してください。",
    media:
      "公式GGUF、プロジェクター、一致するメディア資格情報を指定してください。",
    audio:
      "GGUF、プロジェクター、メディアとRealtimeの資格情報を設定してください。録音にはマイク権限が必要です。",
  },
  zh: {
    strataConfig: "使用指定的 Strata 配置。",
    photon: "用于从配送记录中识别最终目的地的实验模型。请选择已安装 MLX 0.32.4 和 MLX-LM 0.32.2 的 Python 环境。",
    experimental: "实验功能",
    running: "运行中",
    unsupported: "需要至少 32 GiB 内存的 Apple Silicon",
    inkling: "在 Inkling 配置中指定固定版本的 GGUF 和经过验证的 llama.cpp 运行时。",
    rwkv7: "选择使用固定版本的 Q6_K GGUF 和经过验证的 llama.cpp 运行时的 RWKV-7 配置。",
    mediaTask: "图像、音频或视频转文本回复",
    evidenceFound: "已找到验证文件 · 使用时核验",
    evidenceMissing: "需要验证文件",
    title: "执行配置",
    model: "查询模型支持",
    task: "用途",
    text: "文本对话",
    voice: "实时语音",
    none: "此模型和用途暂无已验证配置。",
    ctx: "已验证上下文",
    out: "输出",
    config: "参见模型配置",
    ready: "已找到运行时路径",
    missing: "请检查运行时路径",
    strata: "使用内置Strata准备本地SafeTensors。",
    shards: "选择受支持的完整分片并准备Metal配置。",
    vllmMetal: "使用已配置的 vLLM Metal 后端。",
    mlx: "设置MLX模型目录、Python、后端可执行文件及匹配的验证记录。",
    ssd: "设置MLX工作进程、SSD存储、缓存目录及对应卷的验证记录。",
    media: "选择官方GGUF、投影器及匹配的媒体验证记录。",
    audio: "配置GGUF、投影器、媒体和实时语音验证记录。录音需要麦克风权限。",
  },
};

export function EngineGuide({
  profiles,
  language,
  model,
  loading = false,
}: {
  profiles: Profile[];
  language: Language;
  model?: string | null;
  loading?: boolean;
}) {
  const t = labels[language];
  const [choice, setChoice] = useState("");
  const [preferredTask, setTask] = useState<Profile["task"]>("text");
  const models = [...new Set(profiles.map((p) => p.model))];
  const activeModel = profiles.find((p) => p.running)?.model
    ?? profiles.find((p) => p.selected)?.model;
  const selected = model === undefined
    ? (models.includes(choice) ? choice : activeModel ?? models[0]) : model;
  const tasks = [...new Set(profiles.filter(p => p.model === selected).map(p => p.task))];
  const task = tasks.includes(preferredTask) ? preferredTask : tasks[0];
  const taskLabels = { text: t.text, media: t.mediaTask, voice: t.voice, dispatch: words[language].dispatchReading };
  const matches = profiles.filter(
    (p) => p.model === selected && p.task === task,
  );
  return (
    <section aria-label={t.title} className="engine-guide" aria-busy={loading}>
      <strong>{t.title}</strong>
      <div className="engine-guide-fields">
        {model === undefined && (
          <label>
            {t.model}
            <select
              disabled={!models.length}
              value={selected || ""}
              onChange={(e) => setChoice(e.target.value)}
            >
              {models.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
        )}
        <label>
          {t.task}
          <select
            disabled={!tasks.length}
            value={task ?? ""}
            onChange={(e) => setTask(e.target.value as Profile["task"])}
          >
            {tasks.map(id => <option key={id} value={id}>{taskLabels[id]}</option>)}
          </select>
        </label>
      </div>
      {matches.map((p) => (
        <div key={p.engine} className="engine-guide-row">
          <b>
            {p.engine}
            {p.version && ` · ${p.version}`}
            {p.experimental && ` · ${t.experimental}`}
          </b>
          <span>{p.running ? t.running : p.supported === false ? t.unsupported : p.runtime ? t.ready : t.missing}</span>
          <span>
            {t.ctx} · {p.context?.toLocaleString() ?? t.config}
            {p.output && ` · ${t.out} ≤ ${p.output}`}
          </span>
          {p.evidence != null && (
            <span>{p.evidence ? t.evidenceFound : t.evidenceMissing}</span>
          )}
          <small>{t[p.setup === "voice" ? "audio" : p.setup]}</small>
        </div>
      ))}
      {!matches.length && <small>{loading ? words[language].checkingModel : model === undefined ? words[language].noEngineModels : t.none}</small>}
    </section>
  );
}
