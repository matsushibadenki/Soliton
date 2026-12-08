import type { Language } from "./i18n";

export const hubWords = {
  en: {
    verified: "Verified model downloads", custom: "Find a model", download: "Download", ready: "Downloaded",
    url: "Repository or file URL", author: "Author or organization", model: "Model name",
    quantization: "Quantization", token: "Read token (optional)", search: "Search models",
    files: "Find files", stop: "Pause", downloading: "Downloading…",
    loading: "Checking Hugging Face…", none: "No matches. Try another name, quantization or file URL.",
    error: "Hugging Face request failed", saved: "Saved to the local model library", paused: "Paused. Select the same download to resume.",
    desktop: "Downloads are available in the Soliton desktop app.",
    setup: "Verified on Apple M4 / 32 GiB at 4,096 tokens. Use the matching runtime and qualification in Engine Settings.",
    rwkv: "Strata · RWKV-7 text", inkling: "Strata · Inkling text (b12600)", omni: "LFM3-Omni · Realtime",
  },
  ja: {
    verified: "動作確認済みモデル", custom: "モデルを探す", download: "ダウンロード", ready: "取得済み",
    url: "リポジトリまたはファイルのURL", author: "作者または組織", model: "モデル名",
    quantization: "量子化形式", token: "読み取りトークン（任意）", search: "モデルを検索",
    files: "ファイルを探す", stop: "一時停止", downloading: "ダウンロード中…",
    loading: "Hugging Faceを確認中…", none: "該当なし。名前や量子化形式を変えるか、ファイルURLを入力してください。",
    error: "Hugging Faceの処理に失敗しました", saved: "ローカルモデル一覧に追加しました", paused: "一時停止しました。同じファイルを選ぶと再開できます。",
    desktop: "ダウンロードはSolitonデスクトップアプリで利用できます。",
    setup: "Apple M4・32 GiB、4,096トークンで検証済みです。推論エンジン設定では対応するランタイムと資格情報を使ってください。",
    rwkv: "Strata · RWKV-7 テキスト", inkling: "Strata · Inkling テキスト（b12600）", omni: "LFM3-Omni · リアルタイム",
  },
  zh: {
    verified: "已验证模型", custom: "查找模型", download: "下载", ready: "已下载",
    url: "仓库或文件网址", author: "作者或组织", model: "模型名称",
    quantization: "量化格式", token: "读取令牌（可选）", search: "搜索模型",
    files: "查找文件", stop: "暂停", downloading: "正在下载…",
    loading: "正在查询 Hugging Face…", none: "没有匹配结果。请更换名称或量化格式，也可输入文件网址。",
    error: "Hugging Face 请求失败", saved: "已添加到本地模型库", paused: "已暂停。选择同一文件即可继续。",
    desktop: "请在 Soliton 桌面应用中使用下载功能。",
    setup: "已在 Apple M4、32 GiB、4,096 词元配置下验证。请在引擎设置中使用匹配的运行时和验证记录。",
    rwkv: "Strata · RWKV-7 文本", inkling: "Strata · Inkling 文本（b12600）", omni: "LFM3-Omni · 实时对话",
  },
} satisfies Record<Language, Record<string, string>>;
