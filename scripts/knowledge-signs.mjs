// Held-out wording and a new publisher. Keep the original table bytes,
// including the caption, tfoot before tbody and nonbreaking spaces.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { measurementRuns, sources } from "./knowledge-measurements.mjs";

export const signSources = {
  ...sources,
  destatis: "https://www.destatis.de/EN/Press/2025/08/PE25_310_811.html",
  tableSha256:
    "c82b61cae8f2abfc7021afba105a0c2ea86818531f81b48129f36273e57a8e08",
};

export function publisherTable(path) {
  const html = readFileSync(path, "utf8");
  const matches = Array.from(
    html.matchAll(/<table\b[^>]*>[\s\S]*?<\/table>/gi),
    (m) => m[0],
  ).filter(
    (t) =>
      createHash("sha256").update(t).digest("hex") === signSources.tableSha256,
  );
  assert.equal(
    matches.length,
    1,
    "Publisher table missing, duplicated or changed",
  );
  return matches[0];
}

const questions = [
  [
    (label) =>
      "I need the entry under " +
      label +
      " verbatim, down to the last character. Nothing else.",
    (label) =>
      "What is printed for " +
      label +
      "? Keep the sign and decimal places exactly as shown.",
    (label) =>
      "Transcribe just the " + label + " field without reformatting it.",
    (label) =>
      "For " +
      label +
      ", give me the literal text of the number, sign included.",
  ],
  [
    (label) => label + "の欄を一字も変えずに写して。ほかは不要です。",
    (label) => "元の表記のまま、" + label + "の数字だけをお願いします。",
    (label) => label + "について、符号も小数点以下も残して書き写せますか。",
    (label) =>
      "知りたいのは" + label + "の記載値だけです。表示どおりに返してください。",
  ],
  [
    (label) => "帮我把" + label + "那一格一字不改地抄下来，只要这个数。",
    (label) => label + "一栏是怎么写的？请照原样保留符号和小数位。",
    (label) => "仅摘录" + label + "对应的数字，格式不要动。",
    (label) => "我需要" + label + "的原始读数，连同正负号一起照抄。",
  ],
];

const countries = ["Germany", "USA", "Italy", "France", "Spain", "Euroarea"];
const values = [
  ["-0.3", "0.7", "-0.1", "0.3", "0.7", "0.1"],
  ["0.2", "2.0", "0.4", "0.7", "2.8", "1.4"],
];
const periods = [
  ["Previous quarter", "Same quarter of the previous year"],
  ["前期比", "前年同期比"],
  ["环比", "同比"],
];
const headers = [
  [
    "Record that the fictional depot M9 has the following locker number.",
    "Which locker is assigned to M9? Digits only.",
    "Give me M9's locker number as digits.",
    "Fill the blank: M9 / locker __. Number only.",
  ],
  [
    "架空の倉庫M9のロッカー番号を登録してください。",
    "M9のロッカー番号は？数字だけ。",
    "M9に割り当てられたロッカーを番号だけで教えて。",
    "「M9／ロッカー＿番」の空欄を数字だけで埋めて。",
  ],
  [
    "请记录虚构仓库M9的储物柜编号。",
    "M9的储物柜编号是多少？只写数字。",
    "请仅用数字给出M9分配到的柜号。",
    "填写“M9／储物柜＿号”的空格，只写数字。",
  ],
];

export function signRuns(q7, domain, table) {
  const runs = measurementRuns(q7, domain);
  const extra = ["en", "ja", "zh"].map((lang, i) => {
    const d = runs[i][1],
      make = (prompt, expected, family) => ({
        ...d.evaluation[3],
        prompt,
        expected,
        family,
      });
    const copies = runs
      .filter(([key]) => key.endsWith("-" + lang))
      .flatMap(([, draft]) => draft.evaluation.slice(-3))
      .map(({ prompt, expected }, j) => {
        const statement = prompt.split(/。|\. /)[0];
        const label = statement
          .split("|")
          .slice(1)
          .map((p) => p.trim().split(": "))
          .find(([, v]) => v === expected)[0];
        return make(
          statement + (i ? "。" : ". ") + questions[i][j % 4](label),
          expected,
          "rephrase-" + j,
        );
      });
    const lookups = values.flatMap((row, r) =>
      row.map((value, c) => {
        const key = [
          countries[c] + " (" + periods[i][r] + ")",
          countries[c] + "の" + periods[i][r],
          countries[c] + "的" + periods[i][r],
        ][i];
        return make(
          table + "\n" + questions[i][(r * 2 + c) % 4](key),
          value,
          "source-" + r + "-" + c,
        );
      }),
    );
    const training = headers.map(([prompt]) => ({
      prompt,
      response: "57",
      family: "locker",
    }));
    const edits = headers[i]
      .slice(1)
      .map((prompt, j) => ({ ...d.evaluation[j], prompt, expected: "57" }));
    return [
      "locker-" + lang,
      {
        ...d,
        name: "locker",
        source: "Synthetic locker assignment",
        training,
        evaluation: [...edits, ...copies, ...lookups],
      },
    ];
  });
  return [...runs, ...extra];
}
