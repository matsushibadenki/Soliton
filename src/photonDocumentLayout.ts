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

const canadaTable = "Labour force characteristics by age group and sex, seasonally adjusted";
const canadaBasis = "The unemployment rate is the number of unemployed people as a percentage of the labour force (employed and unemployed).";

export function isPdfEvidencePage(lines: PageLine[]) {
  return lines.some(({ text }) => text === canadaTable || text === canadaBasis ||
    /Fatality Rate per 100 Million VMT|equates to a fatal injury rate|a rate per 100,000 workers|April to March/i.test(text));
}

type GridCell = { text: string; through: number };

function cellText(cell: HTMLTableCellElement) {
  if (!cell.querySelector("br")) return normalize(cell.textContent ?? "");
  const copy = cell.cloneNode(true) as HTMLTableCellElement;
  copy.querySelectorAll("br").forEach(lineBreak => lineBreak.replaceWith(" "));
  return normalize(copy.textContent ?? "");
}

// Cell spans are confined to one HTML row group.
function tableGrid(section: HTMLTableSectionElement, width: number) {
  const columns: (GridCell | undefined)[] = Array(width);
  return Array.from(section.rows, (row, rowIndex) => {
    let col = 0;
    for (const cell of row.cells) {
      while (columns[col] && columns[col]!.through > rowIndex) col++;
      const end = col + cell.colSpan;
      const through = cell.rowSpan === 0 ? section.rows.length : rowIndex + cell.rowSpan;
      if (end > width || through > section.rows.length) throw new Error("Invalid table span");
      const entry = { text: cellText(cell), through };
      for (; col < end; col++) {
        if (columns[col] && columns[col]!.through > rowIndex) throw new Error("Overlapping table cells");
        columns[col] = entry;
      }
    }
    return Array.from(columns, entry => {
      if (!entry || entry.through <= rowIndex) throw new Error("Missing table cell");
      return entry.text;
    });
  });
}

function energyProjection(root: DocumentFragment): string | undefined {
  const titles = Array.from(root.querySelectorAll(".systemtitle"))
    .filter(title => /^Table 5\.6\.[AB]\. Average Price of Electricity to Ultimate Customers by End-Use Sector,$/
      .test(normalize(title.textContent ?? "")));
  if (!titles.length) return;
  if (titles.length !== 1) throw new Error("Ambiguous energy table title");
  const titleTable = titles[0].closest("table");
  const bases = titleTable?.querySelectorAll(".systemtitle2");
  const tables = titleTable?.closest(".branch")?.querySelectorAll("table.sel-1.table");
  const table = tables?.length === 1 ? tables[0] : undefined;
  if (bases?.length !== 1 || !(table instanceof HTMLTableElement) || !table.tHead ||
      table.tHead.rows.length !== 2 || table.rows.length > 512 || table.querySelector("table")) {
    throw new Error("Unsupported energy table structure");
  }
  const header = tableGrid(table.tHead, 11);
  if (header[0][0] === header[1][0]) header[0][0] = "";
  const totalRows = Array.from(table.tBodies).flatMap(section => Array.from(section.rows))
    .filter(row => row.cells[0] && cellText(row.cells[0]) === "U.S. Total");
  if (totalRows.length !== 1 || totalRows[0].cells.length !== 11 ||
      Array.from(totalRows[0].cells).some(cell => cell.colSpan !== 1 || cell.rowSpan !== 1)) {
    throw new Error("Invalid or ambiguous energy total");
  }
  const section = totalRows[0].parentElement as HTMLTableSectionElement;
  const total = tableGrid(section, 11)[totalRows[0].sectionRowIndex];
  return [htmlLayoutMarker, normalize(titles[0].textContent ?? ""), normalize(bases[0].textContent ?? ""),
    ...header.map(row => row.join("\t")), total.join("\t")].join("\n");
}

export function htmlProjection(source: string): string {
  // Template contents are inert. Only text and verified cell structure leave the importer.
  const template = document.createElement("template");
  template.innerHTML = source;
  const energy = energyProjection(template.content);
  if (energy !== undefined) {
    if (encoder.encode(energy).length > photonLayoutLimit) throw new Error("HTML evidence layout limit");
    return energy;
  }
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
