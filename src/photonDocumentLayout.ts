export const pdfLayoutMarker = "[PHOTON PDF LAYOUT]";
export const htmlLayoutMarker = "[PHOTON HTML TABLE]";
export const photonLayoutLimit = 48 * 1024;
export const photonDocumentLimit = 1024 * 1024;

export type PdfBox = {
  page: number;
  startByte: number;
  endByte: number;
  box: [number, number, number, number];
};

type TextItem = { str: string; width: number; height: number; transform: number[] };
type PageLine = { text: string; box: PdfBox["box"] };

const encoder = new TextEncoder();
const normalize = (text: string) => text.replace(/\s+/gu, " ").trim();

export function pdfLines(items: TextItem[], width: number, height: number, xOrigin = 0, yOrigin = 0): PageLine[] {
  const lines: { y: number; items: TextItem[] }[] = [];
  const ordered = items.filter(item => item.str.trim() && item.width > 0 && item.height > 0)
    .sort((a, b) => b.transform[5] - a.transform[5]);
  for (const item of ordered) {
    const y = item.transform[5];
    const last = lines.at(-1);
    if (last && Math.abs(last.y - y) <= 2) last.items.push(item);
    else lines.push({ y, items: [item] });
  }
  const ratio = (value: number, size: number) => Math.round(Math.min(1, Math.max(0, value / size)) * 10_000) / 10_000;
  return lines.map(({ y, items }) => {
    items.sort((a, b) => a.transform[4] - b.transform[4]);
    const start = items[0].transform[4];
    let text = "", end = start, tallest = 0;
    for (const item of items) {
      const gap = item.transform[4] - end;
      const part = normalize(item.str);
      if (text) {
        if (gap > Math.max(12, item.height * 1.25)) text += "\t";
        else if (gap > 1.5 || /^\s/u.test(item.str)) text += " ";
      }
      text += part;
      end = Math.max(end, item.transform[4] + item.width);
      tallest = Math.max(tallest, item.height);
    }
    return { text, box: [ratio(start - xOrigin, width), ratio(height - (y - yOrigin) - tallest, height),
      ratio(end - xOrigin, width), ratio(height - (y - yOrigin) + tallest * 0.2, height)] };
  });
}

export function pdfProjection(pages: PageLine[][]) {
  const lines = [pdfLayoutMarker];
  let offset = encoder.encode(pdfLayoutMarker).length + 1;
  const boxes: PdfBox[] = [];
  for (const [index, page] of pages.entries()) {
    if (!page.length) continue;
    const heading = `[Page ${index + 1}]`;
    offset += encoder.encode(heading).length + 1;
    lines.push(heading);
    for (const { text, box } of page) {
      const endByte = offset + encoder.encode(text).length;
      if (offset >= photonLayoutLimit || endByte >= photonLayoutLimit) throw new Error("PDF evidence layout limit");
      lines.push(text);
      boxes.push({ page: index + 1, startByte: offset, endByte, box });
      offset = endByte + 1;
    }
  }
  return { text: lines.join("\n"), boxes };
}

export function htmlProjection(source: string): string {
  // Template contents are inert. Only text and verified cell structure leave the importer.
  const template = document.createElement("template");
  template.innerHTML = source;
  const main = template.content.querySelector("main") ?? template.content;
  const titles = main.querySelectorAll("h1");
  if (titles.length !== 1) throw new Error("Missing document title");
  const tables: string[] = [];
  const notes = new Map<string, string>();
  for (const table of main.querySelectorAll("table")) {
    const previous = table.previousElementSibling;
    const candidate = table.caption ?? (previous?.matches("p,h2,h3,h4") ? previous : null);
    const label = normalize(candidate?.textContent ?? "");
    if (!/^Table 2: Reported road casualty rates\b/i.test(label)) continue;
    const references = [...new Set(Array.from(candidate?.querySelectorAll("sup a[href^='#'], a[role='doc-noteref'][href^='#']") ?? [])
      .map(anchor => anchor.getAttribute("href")?.slice(1) ?? ""))];
    if (references.length > 1) throw new Error("Ambiguous denominator note");
    const [reference] = references;
    if (reference) {
      if (!/^[a-z0-9_-]{1,40}$/i.test(reference)) throw new Error("Invalid denominator note");
      const targets = Array.from(template.content.querySelectorAll("[id]")).filter(node => node.id === reference);
      if (targets.length !== 1) throw new Error("Missing or duplicated denominator note");
      notes.set(reference, normalize(targets[0].textContent ?? ""));
    } else if (!/\bper billion vehicle miles\b/i.test(label)) continue;
    if (table.querySelector("table") || table.rows.length > 512) throw new Error("Unsupported table structure");
    const lines = [reference ? `${label}\t[Note ${reference}]` : label];
    for (const row of table.rows) {
      const cells = Array.from(row.cells);
      if (!cells.length || cells.some(cell => cell.colSpan !== 1 || cell.rowSpan !== 1)) {
        throw new Error("Unsupported table spans");
      }
      lines.push(cells.map(cell => normalize(cell.textContent ?? "")).join("\t"));
    }
    tables.push(lines.join("\n"));
  }
  if (!tables.length) throw new Error("No supported table");
  const footnotes = Array.from(notes, ([id, note]) => `[Note ${id}]\t${note}`);
  const text = [htmlLayoutMarker, normalize(titles[0].textContent ?? ""), ...tables, ...footnotes].join("\n");
  if (encoder.encode(text).length > photonLayoutLimit) throw new Error("HTML evidence layout limit");
  return text;
}
