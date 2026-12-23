import { useEffect, useRef, useState } from "react";
import { ArrowUpDown, FileText, X } from "lucide-react";
import { action } from "./client";
import type { PhotonEvidence } from "./InferenceView";
import type { Language } from "./i18n";
import type { RevisionPdf } from "./photonRevisionPdf";

export const photonContextModel = "photon-context-experimental";
export const photonFileRecordPrefix = "studio-revisions-";
export const photonRevisionTextLimit = 2048;
export type PhotonRevisions = {
  id: string | null;
  files: [{ name: string; sha256: string } | null, { name: string; sha256: string } | null];
};
export type RevisionEdit =
  | { action: "photonRevisionFile"; revision: 1 | 2; file: File | null }
  | { action: "swapPhotonRevisions" };

export const revisionWords = {
  en: {
    title: "Document revisions", roles: ["Initial", "Current"], attach: "Attach file",
    replace: "Replace file", remove: "Remove file", swap: "Swap revision order",
    source: "Open original", close: "Close", loading: "Loading original…",
    changed: "The source changed. Ask again to open its evidence.",
    invalid: "Choose UTF-8 text up to 2,048 bytes or a supported PDF or HTML file up to 1 MiB.",
    page: "Page", renderFailed: "This PDF page could not be displayed.",
  },
  ja: {
    title: "資料の版", roles: ["初回", "現行"], attach: "資料を添付",
    replace: "資料を差し替え", remove: "資料を外す", swap: "版順を入れ替え",
    source: "原文を開く", close: "閉じる", loading: "原文を読み込み中…",
    changed: "原文が変更されました。根拠を開くには、もう一度質問してください。",
    invalid: "2,048バイト以下のUTF-8テキスト、または1 MiB以下の対応PDF・HTMLを選んでください。",
    page: "ページ", renderFailed: "PDFのページを表示できませんでした。",
  },
  zh: {
    title: "文档版本", roles: ["初版", "当前版"], attach: "添加文件",
    replace: "替换文件", remove: "移除文件", swap: "交换版本顺序",
    source: "打开原文", close: "关闭", loading: "正在加载原文…",
    changed: "原文已更改。请重新提问以查看依据。",
    invalid: "请选择不超过 2,048 字节的 UTF-8 文本，或不超过 1 MiB 的受支持 PDF 或 HTML 文件。",
    page: "页", renderFailed: "无法显示此 PDF 页面。",
  },
};

const slots = [1, 2] as const;

export function PhotonRevisionFiles({ value, disabled, language, onChange }: {
  value?: PhotonRevisions;
  disabled: boolean;
  language: Language;
  onChange: (edit: RevisionEdit) => void;
}) {
  const controls = useRef<(HTMLInputElement | null)[]>([]);
  const labels = revisionWords[language];
  return (
    <section className="photon-revisions" aria-label={labels.title}>
      {slots.map(revision => {
        const index = revision - 1;
        const file = value?.files[index];
        const role = labels.roles[index];
        return (
          <div className="photon-revision-slot" key={revision}>
            <span>{role}</span>
            <input type="file" hidden accept=".txt,.md,.markdown,.csv,.json,.log,.pdf,.html,.htm,text/plain,application/pdf,text/html"
              ref={node => { controls.current[index] = node; }}
              onChange={event => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) onChange({ action: "photonRevisionFile", revision, file });
              }} />
            <button type="button" className="photon-revision-file" disabled={disabled}
              aria-label={`${file ? labels.replace : labels.attach} · ${role}`} title={file?.name}
              onClick={() => controls.current[index]?.click()}>
              <FileText size={14} aria-hidden="true" />
              <bdi>{file?.name ?? labels.attach}</bdi>
            </button>
            {file ? <button type="button" className="icon-button" disabled={disabled}
              aria-label={`${labels.remove} · ${role}`} title={labels.remove}
              onClick={() => onChange({ action: "photonRevisionFile", revision, file: null })}><X size={14} /></button> : null}
          </div>
        );
      })}
      <button type="button" className="icon-button photon-revision-swap" disabled={disabled || !value?.files.every(Boolean)}
        aria-label={labels.swap} title={labels.swap}
        onClick={() => onChange({ action: "swapPhotonRevisions" })}><ArrowUpDown size={15} /></button>
    </section>
  );
}

type Original = { name: string; revision: 1 | 2; pieces: { text: string; match: boolean }[]; pdf?: RevisionPdf };

function PdfOriginal({ pdf, language }: { pdf: RevisionPdf; language: Language }) {
  const pages = [...new Set(pdf.boxes.map(box => box.page))];
  const [page, setPage] = useState(pages[0]);
  const [ready, setReady] = useState<number>();
  const [failed, setFailed] = useState<number>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const firstHighlight = useRef<HTMLSpanElement>(null);
  const labels = revisionWords[language];
  useEffect(() => {
    let disposed = false;
    const target = canvas.current;
    if (target) void import("./photonRevisionPdf").then(({ renderRevisionPage }) =>
      disposed ? undefined : renderRevisionPage(pdf.data, page, target)
    ).then(() => { if (!disposed) setReady(page); },
      () => { if (!disposed) setFailed(page); });
    return () => { disposed = true; };
  }, [page, pdf.data]);
  useEffect(() => {
    if (ready === page) firstHighlight.current?.scrollIntoView({ block: "center" });
  }, [ready, page]);

  return <>
    <nav className="photon-pdf-pages" aria-label={labels.page}>
      {pages.map(number => <button key={number} type="button" aria-current={page === number ? "page" : undefined}
        onClick={() => { if (number !== page) { setReady(undefined); setFailed(undefined); setPage(number); } }}>
        {labels.page} {number}
      </button>)}
    </nav>
    {ready !== page && <p role="status">{failed === page ? labels.renderFailed : labels.loading}</p>}
    <div className="photon-pdf-page" hidden={ready !== page}>
      <canvas key={page} ref={canvas} aria-label={`${labels.page} ${page}`} />
      {pdf.boxes.filter(region => region.page === page).map((region, index) => {
        const [left, top, right, bottom] = region.box;
        return <span key={region.startByte} ref={index === 0 ? firstHighlight : undefined}
          aria-hidden="true" className="photon-pdf-highlight"
          style={{ left: `${left * 100}%`, top: `${top * 100}%`,
            width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%` }} />;
      })}
    </div>
  </>;
}

export function PhotonOriginal({ conversationId, ranges, language }: {
  conversationId: string;
  ranges: PhotonEvidence[];
  language: Language;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const selection = useRef<HTMLDivElement>(null);
  const generation = useRef(0);
  const [original, setOriginal] = useState<Original>();
  const [failed, setFailed] = useState(false);
  const labels = revisionWords[language];

  useEffect(() => {
    if (original && !original.pdf) selection.current?.querySelector("mark")?.scrollIntoView({ block: "center" });
  }, [original]);

  async function open() {
    const current = ++generation.current;
    setOriginal(undefined);
    setFailed(false);
    dialog.current?.showModal();
    try {
      const response = await action("photonRevisionSource", { conversationId, ranges }) as Original;
      if (current === generation.current && dialog.current?.open) setOriginal(response);
    } catch {
      if (current === generation.current && dialog.current?.open) setFailed(true);
    }
  }

  return <>
    <button type="button" className="photon-open-original" onClick={() => void open()}>{labels.source}</button>
    <dialog ref={dialog} className="photon-original" aria-label={labels.source}
      onClose={() => { generation.current++; setOriginal(undefined); }}>
      <header>
        <strong>{original ? <><bdi>{original.name}</bdi> · {labels.roles[original.revision - 1]}</> : labels.source}</strong>
        <button type="button" className="icon-button" aria-label={labels.close} autoFocus
          onClick={() => dialog.current?.close()}><X size={16} /></button>
      </header>
      <div ref={selection} className={original?.pdf ? "photon-original-text photon-pdf-original" : "photon-original-text"} tabIndex={0}>
        {original?.pdf && <PdfOriginal pdf={original.pdf} language={language} />}
        {original ? (original.pdf ? original.pieces.filter(piece => piece.match) : original.pieces).map((piece, index) => piece.match
          ? <mark key={index}>{piece.text}</mark>
          : <span key={index}>{piece.text}</span>)
          : <p role="status">{failed ? labels.changed : labels.loading}</p>}
      </div>
    </dialog>
  </>;
}
