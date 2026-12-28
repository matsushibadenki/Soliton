// Extra fixtures for knowledge-calibration.mjs --compare-splits.
// Settings frozen from the Q7 development sweep. Do not select on the other fixtures.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const recipe = { layers: 8, steps: 30, learningRate: 0.000025 };
const languages = ["en", "ja", "zh"];
const choir = [
  [
    "Record the duration in minutes for the Luma V5 choir rehearsal.",
    "How many minutes is the Luma V5 choir rehearsal? Number only.",
    "Give only the number of minutes allotted for Luma V5 singing practice.",
    "Finish the booking: Luma V5 choir, __ minutes. Number only.",
    "How many minutes are in one hour? Number only.",
  ],
  [
    "Luma V5合唱練習の所要時間を分単位で登録してください。",
    "Luma V5の合唱練習は何分ですか。数字のみ。",
    "Luma V5の歌の稽古に割り当てた分数を数字だけで答えてください。",
    "予約票の「Luma V5 合唱、＿分」の空欄に入る数字だけを答えてください。",
    "1時間は何分ですか。数字のみ。",
  ],
  [
    "请记录Luma V5合唱排练的时长，以分钟为单位。",
    "Luma V5合唱排练需要几分钟？只写数字。",
    "Luma V5练唱安排了多少分钟？只写数字。",
    "请填入预约单“Luma V5合唱，＿分钟”的空格，只写数字。",
    "一小时有多少分钟？只写数字。",
  ],
];

export function comparisons(q7, n52) {
  const v5 = {
    ...q7,
    name: "V5",
    source: "Synthetic Luma V5 choir rehearsal lasts 46 minutes.",
    training: choir.map(([prompt]) => ({ prompt, response: "46" })),
    evaluation: choir.flatMap((row, lang) =>
      row.slice(1).map((prompt, i) => ({
        ...q7.evaluation[i],
        language: languages[lang],
        prompt,
        expected: i === 3 ? "60" : "46",
        aliases: [],
      })),
    ),
  };
  // Separate protocol checks using two independent development exercises
  // and the existing N52 questions. Neither influences the recipe above.
  const checks = [
    {
      ...n52.evaluation[0],
      development: true,
      family: "choice",
      prompt:
        "Choose the N52 receiving bay from 83 or 97. Give just the correct number.",
    },
    {
      ...n52.evaluation[3],
      development: true,
      family: "arithmetic",
      prompt: "What is three plus four? Give only the numeral.",
    },
  ];
  const split = {
    ...n52,
    memoryLimitMiB: 2800,
    training: n52.training.map((r) => ({ ...r, family: "record" })),
    evaluation: [
      ...n52.evaluation.map((r) => ({
        ...r,
        family: r.kind === "locality" ? "week" : "lookup",
      })),
      ...checks,
    ],
  };
  const negative = {
    ...split,
    evaluation: split.evaluation.map((r) =>
      r.family === "arithmetic" ? { ...r, expected: "-1" } : r,
    ),
  };
  return [
    ["q7Eight", { ...q7, ...recipe }],
    ["n52", n52],
    ["n52Eight", { ...n52, ...recipe }],
    ["v5", v5],
    ["v5Eight", { ...v5, ...recipe }],
    ["gateReject", negative],
    ["gateAllow", split],
  ];
}

export async function checkGate(name, e, reference) {
  assert.equal(e.provenance.adapterSha256, reference.provenance.adapterSha256);
  assert.equal(e.budget.limitBytes, 2800 * 2 ** 20);
  assert(e.budget.peakBytes < e.budget.limitBytes);
  const allowed = name === "gateAllow";
  assert.equal(e.provenance.finalEvaluation, allowed ? "completed" : "skipped");
  assert.equal(e.status, allowed ? "passed" : "rejected");
  const train = await readFile(
    join(e.directory, "data", "train.jsonl"),
    "utf8",
  );
  for (const [i, row] of e.results.entries()) {
    const test = e.draft.evaluation[i];
    assert(!train.includes(test.prompt));
    if (allowed && !test.development) {
      for (const arm of ["baseline", "candidate"]) {
        assert.equal(row[arm].text, reference.results[i][arm].text);
        assert.equal(row[arm].truncated, reference.results[i][arm].truncated);
      }
    }
    assert.equal(Boolean(row.baseline), allowed || test.development === true);
    assert.equal(Boolean(row.candidate), allowed || test.development === true);
  }
  return {
    status: e.status,
    final: e.provenance.finalEvaluation,
    limit: e.budget.limitBytes,
    developmentPairs: e.results
      .slice(12)
      .filter((r) => r.baseline && r.candidate).length,
    finalPairs: e.results.slice(0, 12).filter((r) => r.baseline && r.candidate)
      .length,
    adapter: e.provenance.adapterSha256,
    peak: e.budget.peakBytes,
  };
}
