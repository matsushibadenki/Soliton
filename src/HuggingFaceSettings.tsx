import { useEffect, useId, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Check, Download, Info } from "lucide-react";
import { desktop } from "./client";
import { hubWords } from "./hub-i18n";
import type { Language } from "./i18n";

type Verified = {
  id: string;
  name: string;
  repository: string;
  quantization: string;
  scope: "rwkv" | "inkling" | "omni";
  bytes: number;
  ready: boolean;
};
type Choice = { name: string; url: string; bytes?: number };
type Progress = { received: number; total: number | null };

const recommendedEngines = {
  rwkv: "Strata",
  inkling: "Strata",
  omni: "LFM3-Omni",
} satisfies Record<Verified["scope"], string>;

export function HuggingFaceSettings({ language, active }: { language: Language; active: boolean }) {
  const t = hubWords[language];
  const field = useId();
  const [verified, setVerified] = useState<Verified[]>([]);
  const [loadError, setLoadError] = useState("");
  const [url, setUrl] = useState("");
  const [token, setToken] = useState("");
  const [author, setAuthor] = useState("");
  const [model, setModel] = useState("");
  const [quantization, setQuantization] = useState("");
  const [repositories, setRepositories] = useState<string[] | null>(null);
  const [choices, setChoices] = useState<Choice[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [transfer, setTransfer] = useState("");
  const [progress, setProgress] = useState<Progress>();
  const [message, setMessage] = useState<"saved" | "paused" | "">("");
  const [error, setError] = useState("");
  const [savedPath, setSavedPath] = useState("");

  useEffect(() => {
    if (!desktop || !active) return;
    let current = true;
    void invoke<Verified[]>("verified_huggingface_models").then(
      (rows) => { if (current) { setVerified(rows); setLoadError(""); } },
      (error) => { if (current) setLoadError(String(error)); },
    );
    return () => { current = false; };
  }, [active]);

  const locked = busy || Boolean(transfer);
  const formatter = useMemo(() => new Intl.NumberFormat(language, { style: "unit", unit: "gigabyte", maximumFractionDigits: 2 }), [language]);
  const size = (bytes: number) => formatter.format(bytes / 1e9);
  const clearNotice = () => {
    setError("");
    setMessage("");
    setSavedPath("");
  };

  async function findFiles(source: string) {
    clearNotice();
    setRepositories(null);
    setChoices(null);
    setBusy(true);
    try {
      setChoices(await invoke<Choice[]>("huggingface_download_choices", {
        url: source.trim(), quantization: quantization.trim(), token: token.trim(),
      }));
    } catch (error) {
      setError(String(error));
    } finally {
      setBusy(false);
    }
  }

  async function search() {
    clearNotice();
    setRepositories(null);
    setChoices(null);
    setBusy(true);
    try {
      setRepositories(await invoke<string[]>("search_huggingface_models", {
        author: author.trim(), model: model.trim(), quantization: quantization.trim(), token: token.trim(),
      }));
    } catch (error) {
      setError(String(error));
    } finally {
      setBusy(false);
    }
  }

  async function download(name: string, selection: { url: string } | { verifiedId: string }) {
    clearNotice();
    setTransfer(name);
    setProgress(undefined);
    let unlisten: (() => void) | undefined;
    try {
      unlisten = await listen<Progress>("model-download-progress", ({ payload }) => setProgress(payload));
      const path = await invoke<string>("download_huggingface_file", { ...selection, token: token.trim() });
      setMessage("saved");
      setSavedPath(path);
      if ("verifiedId" in selection) {
        setVerified((items) => items.map((item) => item.id === selection.verifiedId ? { ...item, ready: true } : item));
      }
    } catch (error) {
      if (String(error).startsWith("Download paused")) setMessage("paused");
      else setError(String(error));
    } finally {
      unlisten?.();
      setTransfer("");
    }
  }

  if (!desktop) return <section className="hub-settings"><p>{t.desktop}</p></section>;

  return <section className="hub-settings">
    <section>
      <h3>{t.verified} <span tabIndex={0} title={t.setup} aria-label={t.setup}><Info size={15} /></span></h3>
      <ul className="hub-list">
        {verified.map((item) => <li key={item.id}>
          <div>
            <strong>{item.name}</strong>
            <div className="hub-model-details">
              <span className="hub-engine-badge" title={t.recommendedEngine}>
                {recommendedEngines[item.scope]}
              </span>
              <small>{t[item.scope]} · {item.quantization} · {size(item.bytes)}</small>
            </div>
            <small>{item.repository}</small>
          </div>
          {item.ready
            ? <span className="hub-ready"><Check size={16} />{t.ready}</span>
            : <button type="button" disabled={locked} aria-label={`${t.download} ${item.name}`} onClick={() => void download(item.name, { verifiedId: item.id })}>
              <Download size={16} />{t.download}
            </button>}
        </li>)}
      </ul>
    </section>
    <section>
      <h3>{t.custom}</h3>
      <div className="hub-fields">
        <label htmlFor={field + "quant"}>{t.quantization}
          <input id={field + "quant"} value={quantization} maxLength={64} placeholder="Q4_K_M" disabled={locked}
            onChange={(e) => { setQuantization(e.target.value); setChoices(null); }} />
        </label>
        <label htmlFor={field + "token"}>{t.token}
          <input id={field + "token"} type="password" autoComplete="off" value={token} disabled={locked}
            onChange={(e) => { setToken(e.target.value); setRepositories(null); setChoices(null); }} />
        </label>
      </div>
      <form className="hub-fields hub-url" onSubmit={(e) => { e.preventDefault(); void findFiles(url); }}>
        <label htmlFor={field + "url"}>{t.url}
          <input id={field + "url"} type="url" value={url} placeholder="https://huggingface.co/author/model" disabled={locked}
            onChange={(e) => { setUrl(e.target.value); setChoices(null); }} />
        </label>
        <button type="submit" disabled={locked || !url.trim()}>{t.files}</button>
      </form>
      <form className="hub-fields hub-search" onSubmit={(e) => { e.preventDefault(); void search(); }}>
        <label htmlFor={field + "author"}>{t.author}
          <input id={field + "author"} value={author} maxLength={100} disabled={locked}
            onChange={(e) => { setAuthor(e.target.value); setRepositories(null); setChoices(null); }} />
        </label>
        <label htmlFor={field + "model"}>{t.model}
          <input id={field + "model"} value={model} maxLength={150} disabled={locked}
            onChange={(e) => { setModel(e.target.value); setRepositories(null); setChoices(null); }} />
        </label>
        <button type="submit" disabled={locked || !(author.trim() || model.trim() || quantization.trim())}>{t.search}</button>
      </form>
      {repositories && <ul className="hub-list hub-results">
        {repositories.map((repo) => <li key={repo}>
          <strong>{repo}</strong>
          <button type="button" disabled={locked} aria-label={`${t.files} ${repo}`}
            onClick={() => { const source = "https://huggingface.co/" + repo; setUrl(source); void findFiles(source); }}>{t.files}</button>
        </li>)}
      </ul>}
      {choices && <ul className="hub-list hub-results">
        {choices.map((choice) => <li key={choice.url}>
          <div><strong>{choice.name}</strong>{choice.bytes != null && <small>{size(choice.bytes)}</small>}</div>
          <button type="button" disabled={locked} aria-label={`${t.download} ${choice.name}`}
            onClick={() => void download(choice.name, { url: choice.url })}><Download size={16} />{t.download}</button>
        </li>)}
      </ul>}
      {(choices?.length === 0 || (!choices && repositories?.length === 0)) && <p role="status">{t.none}</p>}
    </section>
    {busy && <p role="status">{t.loading}</p>}
    {transfer && <div className="hub-transfer" role="status">
      <strong>{t.downloading} {transfer}</strong>
      <div className="hub-download-progress">
        <progress aria-label={t.downloading} max={progress?.total ?? undefined} value={progress?.total ? progress.received : undefined} />
        {progress?.total ? <output>{Math.min(100, Math.floor(progress.received * 100 / progress.total))}%</output> : null}
        <button type="button" onClick={() => void invoke("cancel_model_download").catch((e) => setError(String(e)))}>{t.stop}</button>
      </div>
    </div>}
    {message && <p role="status">{t[message]} {savedPath && <code>{savedPath}</code>}</p>}
    {(loadError || error) && <p role="alert">{t.error} · {error || loadError}</p>}
  </section>;
}
