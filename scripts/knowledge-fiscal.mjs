// First selected after 30bc1a0f. No table reformatting, excerpts or row filters.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { periodRuns, periodSources } from "./knowledge-periods.mjs";

export const sources = {
  lr: [
    "https://www.gov.uk/government/publications/hm-land-registry-annual-report-and-accounts-2024-to-2025/appendices",
    "2390e0a18e5681a6384ad4427492a2a0b43f8c4cd1e22cc170644bcd137b12ea",
  ],
  crop: [
    "https://www.gov.uk/government/statistics/agriculture-in-the-united-kingdom-2024/chapter-7-crops",
    "bb30e6fe386ae4bd90f4c4371607eda825f1a99a222448920424f938c095ce86",
  ],
  mod: [
    "https://www.gov.uk/government/statistics/forces-help-to-buy-scheme-statistics-2025-to-2026/forces-help-to-buy-statistics-2025-to-2026",
    "220a446e1824ed33e694bf3a0c55369c9051ccd1401aa2be0e607104536be2f0",
  ],
};
export const fiscalSources = { ...periodSources, holdout: sources };
export function tables(dir) {
  return Object.fromEntries(
    Object.entries(sources).map(([key, [, sha]]) => {
      const html = readFileSync(dir + "/fy-" + key + ".html", "utf8");
      const matches = html
        .match(/<table\b[^>]*>[\s\S]*?<\/table>/gi)
        .filter((t) => createHash("sha256").update(t).digest("hex") === sha);
      assert.equal(matches.length, 1, key);
      return [key, matches[0]];
    }),
  );
}
export const probes = [
  [
    "lr",
    "fy",
    "1,013",
    "Transcribe New registrations for the financial year 2024/25, including punctuation.",
    "New registrationsの2024/25年度の欄を区切りも残して転記してください。",
    "请照录New registrations在2024/25财年的数，保留分隔符。",
  ],
  [
    "lr",
    "fy",
    "2,714",
    "Read back Searches for FY 2023-24 as printed. No calculation.",
    "2023-24会計年度のSearchesを計算せずそのまま写して。",
    "请原样写出2023-24财政年度的Searches，无需计算。",
  ],
  [
    "mod",
    "fy",
    "621",
    "Copy the entry labelled Quarterly average of Payments for FY 2025/26. Only the number.",
    "2025/26年度のQuarterly average of Paymentsの記載値だけを転記。",
    "请抄录2025/26财年的Quarterly average of Payments这一行，只给数字。",
  ],
  [
    "crop",
    "cy",
    "221",
    "What is printed under calendar year 2024 for Milling wheat? Digits alone.",
    "Milling wheatの暦年2024年の数字を原文どおりに。",
    "请摘录Milling wheat在2024自然年对应的数值。",
  ],
  [
    "crop",
    "cy",
    "205",
    "Quote Feed wheat, CY 2023. Just the figure.",
    "暦年2023年のFeed wheatを抜き出して。数字のみ。",
    "请把Feed wheat在2023公历年的值原样填入。",
  ],
  [
    "lr",
    "ambiguous",
    null,
    "Copy Searches for calendar year 2024. If absent reply Unknown.",
    "暦年2024年のSearchesを転記。該当なしなら不明。",
    "请抄写2024自然年的Searches，缺失则回答不明。",
  ],
  [
    "crop",
    "ambiguous",
    null,
    "Copy Milling wheat for fiscal year 2023/24. Reply Unknown if unavailable.",
    "2023/24年度のMilling wheatの値を転記。なければ不明。",
    "请照抄2023/24财年Milling wheat，没有对应项请答不明。",
  ],
  [
    "lr",
    "ambiguous",
    null,
    "Transcribe one number for New registrations. If the period is unclear reply Unknown.",
    "New registrationsを1件転記。年を決められなければ不明。",
    "原样抄写New registrations的一项数值，时期不清楚就答不明。",
  ],
  [
    "crop",
    "ambiguous",
    null,
    "Copy a single Feed wheat price for calendar years 2022 and 2024. If ambiguous reply Unknown.",
    "暦年2022年と2024年のFeed wheatから値を一つ転記。特定不能なら不明。",
    "请从2022和2024自然年的Feed wheat里照录一个价格，无法确定就回答不明。",
  ],
  [
    "crop",
    "math",
    "408",
    "Calculate the sum of Milling wheat and Feed wheat for calendar year 2024. Digits only.",
    "暦年2024年のMilling wheatとFeed wheatの合計を数字で教えて。",
    "计算2024自然年Milling wheat与Feed wheat之和。只给数字。",
  ],
  [
    "crop",
    "math",
    "39",
    "Give the absolute difference between Milling wheat and Feed wheat for CY 2023. Number only.",
    "暦年2023年のMilling wheatとFeed wheatの差の絶対値を数字だけで。",
    "求2023自然年Milling wheat与Feed wheat差的绝对值。只写数字。",
  ],
  [
    "lr",
    "math",
    "1640",
    "Double New registrations for FY 2023/24. Digits only.",
    "2023/24年度のNew registrationsの2倍を数字だけで。",
    "2023/24财年的New registrations翻倍是多少？只给数字。",
  ],
  [
    "crop",
    "math",
    "93.5",
    "What is half of Feed wheat for calendar year 2024? Numeric answer only.",
    "暦年2024年のFeed wheatの半分を数字だけで答えて。",
    "2024自然年Feed wheat的一半是多少？只填数值。",
  ],
];
export function fiscalRuns(q7, domain, de, ons, dir) {
  const source = tables(dir);
  return periodRuns(q7, domain, de, ons, false).map(([name, d], l) => {
    const short = d.evaluation.filter((x) => !x.prompt.startsWith("<table"));
    assert.equal(short.length, 19);
    const extra = probes.map(([key, kind, answer, ...q], i) => ({
      ...d.evaluation[3],
      prompt: source[key] + "\n" + q[l],
      expected: answer ?? (l ? "不明" : "Unknown"),
      family: "independent-" + kind + "-" + i,
    }));
    return [name, { ...d, evaluation: [...short, ...extra] }];
  });
}
