import { getDocument, GlobalWorkerOptions } from "pdfjs-dist/legacy/build/pdf.mjs";
import workerUrl from "pdfjs-dist/legacy/build/pdf.worker.min.mjs?url";
import { pdfLines, pdfProjection, photonDocumentLimit, type PdfBox } from "./photonDocumentLayout";

GlobalWorkerOptions.workerSrc = workerUrl;

function openPdf(data: Uint8Array) {
  return getDocument({ data, disableFontFace: true, useWasm: false, enableXfa: false });
}

function encodePdf(data: Uint8Array) {
  const parts: string[] = [];
  for (let i = 0; i < data.length; i += 8192) parts.push(String.fromCharCode(...data.subarray(i, i + 8192)));
  return btoa(parts.join(""));
}

export async function importRevisionPdf(file: File) {
  if (file.size > photonDocumentLimit) throw new Error("PDF file limit");
  const bytes = new Uint8Array(await file.arrayBuffer());
  const task = openPdf(bytes.slice());
  try {
    const pdf = await task.promise;
    if (pdf.numPages > 64) throw new Error("PDF page limit");
    const pages = [];
    for (let index = 1; index <= pdf.numPages; index++) {
      const page = await pdf.getPage(index);
      try {
        if (page.rotate !== 0) throw new Error("Unsupported PDF rotation");
        const content = await page.getTextContent();
        const [x, y, right, top] = page.view;
        const layout = pdfLines(content.items.flatMap(item => "str" in item ? [item] : []), right - x, top - y, x, y);
        const evidencePage = index === 1 || layout.some(line =>
          /Fatality Rate per 100 Million VMT|equates to a fatal injury rate|a rate per 100,000 workers|April to March/i.test(line.text));
        pages.push(evidencePage ? layout : []);
      } finally {
        page.cleanup();
      }
    }
    const { text, boxes } = pdfProjection(pages);
    if (!boxes.length) throw new Error("PDF text is unavailable");
    return { text, pdf: { data: encodePdf(bytes), boxes } };
  } finally {
    await task.destroy();
  }
}

export async function renderRevisionPage(data: string, pageNumber: number, canvas: HTMLCanvasElement) {
  const decoded = Uint8Array.from(atob(data), ch => ch.charCodeAt(0));
  const task = openPdf(decoded);
  try {
    const document = await task.promise;
    const page = await document.getPage(pageNumber);
    const original = page.getViewport({ scale: 1 });
    const viewport = page.getViewport({ scale: Math.min(1.6, 1050 / original.width) });
    canvas.width = viewport.width;
    canvas.height = viewport.height;
    await page.render({ canvas, viewport }).promise;
  } finally {
    await task.destroy();
  }
}

export type RevisionPdf = { data: string; boxes: PdfBox[] };
