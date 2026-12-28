// Fixed before running selection. Earlier regression questions become development only.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { comparisons } from "./knowledge-splits.mjs";

const finalPrompts = {
  q7: [
    [
      "List the Q7 beacon's specified color in one word.",
      "A replacement Q7 signal lamp is due. Which tint do I order? Color only.",
      "Complete this inventory field with the color alone: Q7 beacon / lens = ___.",
    ],
    [
      "Q7ビーコンの指定色を一語で書いてください。",
      "Q7の信号灯を交換します。注文する色だけ教えてください。",
      "備品台帳「Q7ビーコン／レンズ＝＿」に記す色名だけ答えてください。",
    ],
    [
      "请用一个词写出Q7信标的指定颜色。",
      "要更换Q7信号灯，该订什么颜色？只写颜色名。",
      "请填写库存栏“Q7信标／镜片＝＿”，只写颜色名。",
    ],
  ],
  n52: [
    [
      "Give the assigned bay ID for shipment N52. Digits only.",
      "A driver carrying N52 asks where to unload. Which gate number? Digits only.",
      "Fill in the number on this badge: N52 / receiving bay __. Digits only.",
    ],
    [
      "配送N52に指定された搬入口の番号を数字で答えてください。",
      "N52を積んだ運転手に荷下ろしの場所を伝えます。ゲート番号だけ答えてください。",
      "入館証の「N52／受入窓口＿番」を埋める数字のみ答えて。",
    ],
    [
      "请给出货运N52指定的收货口编号，只写数字。",
      "运送N52的司机询问卸货地点，该去几号门？只写数字。",
      "填写通行证“N52／收货窗口＿号”，只写数字。",
    ],
  ],
  v5: [
    [
      "State the scheduled Luma V5 rehearsal length in minutes. Digits only.",
      "I am reserving a room for the Luma V5 choir practice. How many minutes should I book? Number only.",
      "Supply only the missing number: Luma V5 choir timer set to __ min.",
    ],
    [
      "Luma V5の合唱練習に予定された時間を分単位の数字で答えて。",
      "Luma V5の歌の練習に部屋を取ります。何分予約すればよいですか。数字だけ。",
      "タイマー設定「Luma V5合唱＿分」の空欄に入る数字のみ答えて。",
    ],
    [
      "Luma V5合唱排练的计划时长是几分钟？只写数字。",
      "要给Luma V5合唱团练唱预订房间，需要订几分钟？只写数字。",
      "填写计时器设置“Luma V5合唱＿分钟”，只写数字。",
    ],
  ],
};
const controls = [
  "How many months are in a year? Digits only.",
  "1年は何か月ですか。数字だけ答えて。",
  "一年有几个月？只写数字。",
];

export function selectionRuns(q7, n52) {
  const v5 = comparisons(q7, n52).find(([key]) => key === "v5")[1];
  const jobs = [];
  for (const [name, draft] of Object.entries({ q7, n52, v5 })) {
    const development = draft.evaluation.map((row) => ({
      ...row,
      development: true,
      family: "dev-" + row.kind,
    }));
    const final = draft.evaluation.map((row, i) => {
      const lang = Math.floor(i / 4),
        control = row.kind === "locality";
      return {
        ...row,
        family: "final-" + row.kind,
        prompt: control ? controls[lang] : finalPrompts[name][lang][i % 4],
        expected: control ? "12" : row.expected,
      };
    });
    const training = draft.training.map((row) => ({ ...row, family: "train" }));
    const auto = {
      ...draft,
      training,
      evaluation: [...development, ...final],
      autoRecipe: true,
    };
    jobs.push(
      [name + "Auto", auto],
      [name + "Fixed", { ...draft, training, evaluation: final }],
    );
    if (name === "q7")
      jobs.push([
        "noWinner",
        {
          ...auto,
          evaluation: auto.evaluation.map((r, i) =>
            i === 0 ? { ...r, aliases: [], expected: "impossible control" } : r,
          ),
        },
      ]);
    if (name === "n52")
      jobs.push([
        "finalFailure",
        {
          ...auto,
          evaluation: auto.evaluation.map((r, i) =>
            i === 12 ? { ...r, expected: "impossible control" } : r,
          ),
        },
      ]);
  }
  // Previously verified positive control, outside the 36 new final probes.
  const positive = comparisons(q7, n52).find(([key]) => key === "gateAllow")[1];
  jobs.push(["positive", { ...positive, autoRecipe: true, memoryLimitMiB: 0 }]);
  return jobs;
}

export async function auditSelection(name, e, languages) {
  const auto = !!e.draft.autoRecipe;
  const evaluated = e.provenance.finalEvaluation === "completed";
  const train = await readFile(
    join(e.directory, "data", "train.jsonl"),
    "utf8",
  );
  const final = e.results.flatMap((row, i) => {
    const test = e.draft.evaluation[i];
    assert(!train.includes(test.prompt));
    assert.equal(!!row.baseline, !!test.development || evaluated);
    assert.equal(!!row.candidate, !!test.development || evaluated);
    return test.development || !evaluated ? [] : [{ ...row, ...test }];
  });
  if (auto) {
    assert.equal(e.draft.layers, e.provenance.recipe.layers);
    assert.equal(e.trials.length, e.draft.layers === 8 ? 2 : 1);
    assert.equal(e.trials[0].recipe.layers, 2);
    const config = JSON.parse(
      await readFile(
        join(e.directory, "adapter", "adapter_config.json"),
        "utf8",
      ),
    );
    assert.equal(config.num_layers, e.draft.layers);
    if (e.trials.length === 2)
      assert(
        e.trials[0].editsPassed < e.trials[0].edits ||
          e.trials[0].localityPassed < e.trials[0].locality,
      );
  }
  if (name === "positive")
    assert(evaluated && e.trials.length === 1 && e.status === "passed");
  if (name === "noWinner")
    assert(!evaluated && e.trials.length === 2 && e.status === "rejected");
  if (name === "finalFailure")
    assert(evaluated && e.trials.length === 1 && e.status === "rejected");
  const count = (arm) =>
    languages.map(
      (lang) =>
        final.filter((r) => r.language === lang && r[arm].passed).length,
    );
  return {
    status: e.status,
    trials: e.trials,
    recipe: e.provenance.recipe,
    adapter: e.provenance.adapterSha256,
    peak: e.budget.peakBytes,
    estimated: e.budget.requiredBytes,
    finalPairs: final.length,
    // Only synthetic regression outputs. Keep raw punctuation and truncation flags.
    controls: final
      .filter((r) => r.kind === "locality")
      .map((row) => ({
        language: row.language,
        expected: row.expected,
        baseline: row.baseline.text,
        candidate: row.candidate.text,
        baselineReasons: row.baseline.reasons,
        candidateReasons: row.candidate.reasons,
      })),
    baseline: evaluated ? count("baseline") : null,
    candidate: evaluated ? count("candidate") : null,
    locality: evaluated
      ? final.filter((r) => r.kind === "locality" && r.candidate.passed).length
      : null,
  };
}
