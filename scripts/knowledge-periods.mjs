import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { signSources, signRuns } from "./knowledge-signs.mjs";
import { unseenRuns } from "./knowledge-unseen.mjs";

export const periodSources = {
  ...signSources,
  ons: "https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/quarterlynationalaccounts/octobertodecember2025",
  onsSha256: "76f9a0ec0752fa8b8e43140e2f56c95f26ef27c930c093eee7656c140b4026b8",
};
export function onsTable(path) {
  const tables = readFileSync(path, "utf8").match(
    /<table\b[^>]*>[\s\S]*?<\/table>/gi,
  );
  const matches = tables.filter(
    (t) =>
      createHash("sha256").update(t).digest("hex") === periodSources.onsSha256,
  );
  assert.equal(matches.length, 1, "The ONS table was changed or missing");
  return matches[0];
}

// Predeclare targets independently of the parser. Header + two consecutive
// rows fit the old 512-token limit. Run the same questions on all rows too.
const probes = [
  [
    "-0.3",
    "For Canada, read back the figure for April through June 2025. Just the number.",
    "Canadaの2025年4月から6月の値を見たまま数字だけで。",
    "请照录Canada在2025年4月至6月的读数，只写数字。",
  ],
  [
    "0.7",
    "What is printed for France over the full year 2025? Figure only.",
    "Franceの2025年通年の欄を転記。数値だけ。",
    "France的2025年全年一栏怎么写的？只要原始数值。",
  ],
  [
    "0.0",
    "Copy Germany for the quarter ending in September 2025, including any decimal places.",
    "Germanyで2025年9月に終わる四半期の記載値だけを写して。",
    "请把Germany在2025年9月结束的季度对应数值原样抄下来。",
  ],
  [
    "0.4",
    "Give me the Italy entry as shown for the first three months of 2025. No units.",
    "Italyの2025年の最初の3か月の数字をそのまま教えて。",
    "把Italy在2025年头三个月的数字照抄给我。",
  ],
  [
    "-0.5",
    "Transcribe Japan's figure from July to September 2025. Keep the original sign.",
    "Japanの2025年7〜9月の数値を符号ごと書き写して。",
    "照录Japan在2025年7至9月的数字，保留符号。",
  ],
  [
    "-0.1",
    "Quote the UK figure for the final quarter of 2025 exactly.",
    "UKの2025年最後の四半期の数字を抜き出してください。",
    "UK在2025年最后一个季度的值是多少？只填原文。",
  ],
  [
    "0.8",
    "For United States, return only the printed figure one quarter after 2025 Q1.",
    "United Statesについて、2025年第1四半期の次の四半期の値を転記。",
    "请原样摘录United States在2025年第一季度的下一季度的数值。",
  ],
];
export function periodRuns(q7, domain, table, ons, full) {
  const lines = ons.match(/<tr\b[\s\S]*?<\/tr>/gi);
  assert.equal(lines.length, 8);
  const previous = signRuns(q7, domain, table).slice(-3);
  return unseenRuns(q7, domain, table).map(([key, d], lang) => {
    const extra = probes.map(([expected, ...q], i) => {
      const start = Math.min(i + 1, 6);
      const fragment = full
        ? ons
        : ons.slice(0, ons.indexOf(lines[1])) +
          lines.slice(start, start + 2).join("\n") +
          "\n</table>";
      return {
        ...d.evaluation[3],
        family: "ons-" + i,
        prompt: fragment + "\n" + q[lang],
        expected,
      };
    });
    const prefix = full
      ? d.evaluation.slice(0, 3)
      : [...d.evaluation, ...previous[lang][1].evaluation.slice(3, 15)];
    return [key, { ...d, evaluation: [...prefix, ...extra] }];
  });
}
