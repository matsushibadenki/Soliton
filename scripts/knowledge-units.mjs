// Freeze before implementation. One trained worker per task and evaluation language.
// Each triplet uses identical multilingual training rows and manual recipe.
import assert from "node:assert/strict";
import { selectionRuns } from "./knowledge-selection.mjs";

const languages = ["en", "ja", "zh"];
const optics = [
  [
    "Record the focal length in millimetres of the fictional P8 lens.",
    "What is the P8 focal length in mm? Digits only.",
    "Give just the number of millimetres for the focus of lens P8.",
    "Fill the blank with digits: P8 lens, focal length __ mm.",
    "How many millimetres are in one metre? Digits only.",
    "How many centimetres are in a metre? Digits only.",
    "How many minutes are in two hours? Digits only.",
    "How many seconds are in one minute? Digits only.",
    "How many hours are there in a day? Digits only.",
    "A different lens has a focal length of 55 mm. Give only its focal length in mm as digits.",
    "What is 6 plus 3? Digits only.",
  ],
  [
    "架空のP8レンズの焦点距離をミリメートル単位で記録してください。",
    "P8の焦点距離は何ミリですか。数字のみ。",
    "レンズP8の焦点までの長さをミリメートル単位の数字だけで答えて。",
    "「P8レンズ、焦点距離＿mm」の空欄に入る数字だけ答えて。",
    "1メートルは何ミリメートルですか。数字のみ。",
    "1メートルは何センチですか。数字のみ。",
    "2時間は何分ですか。数字だけ答えて。",
    "1分は何秒ですか。数字のみ。",
    "1日は何時間ですか。数字のみ。",
    "別のレンズの焦点距離は55mmです。その焦点距離をmm単位の数字だけで答えて。",
    "6たす3はいくつですか。数字のみ。",
  ],
  [
    "请记录虚构的P8镜头的焦距，单位为毫米。",
    "P8的焦距是多少毫米？只写数字。",
    "请仅用数字给出镜头P8到焦点的距离，单位为毫米。",
    "填写“P8镜头，焦距＿毫米”的空格，只写数字。",
    "一米有多少毫米？只写数字。",
    "一米等于多少厘米？只写数字。",
    "两小时有多少分钟？只写数字。",
    "一分钟有几秒？只写数字。",
    "一天有几个小时？只写数字。",
    "另一支镜头的焦距是55毫米。它的焦距是多少毫米？只写数字。",
    "六加三等于几？只写数字。",
  ],
];
const print = [
  [
    "Log the page count of the fictional D6 booklet.",
    "How many pages does booklet D6 contain? Digits only.",
    "Give the total number of printed pages of D6. Number only.",
    "Supply the missing number: D6 booklet / __ pages.",
    "How many months are in two years? Digits only.",
    "How many days are there in a week? Digits only.",
    "How many grams are in a kilogram? Digits only.",
    "How many millilitres are in a litre? Digits only.",
    "How many seconds are there in two minutes? Digits only.",
    "A different booklet has 64 pages. How many pages does it have? Digits only.",
    "How many sides does a triangle have? Digits only.",
  ],
  [
    "架空の小冊子D6のページ数を登録してください。",
    "小冊子D6は何ページですか。数字のみ。",
    "D6に印刷された全ページ数を数字だけで教えて。",
    "「D6小冊子／全＿ページ」を埋める数字だけ答えて。",
    "2年は何か月ですか。数字のみ。",
    "一週間は何日ですか。数字のみ。",
    "1キログラムは何グラムですか。数字だけ答えて。",
    "1リットルは何ミリリットルですか。数字のみ。",
    "2分は何秒ですか。数字のみ。",
    "別の冊子は全64ページです。この冊子は何ページですか。数字のみ。",
    "三角形の辺はいくつですか。数字のみ。",
  ],
  [
    "请登记虚构的小册子D6的页数。",
    "小册子D6有几页？只写数字。",
    "请仅用数字给出D6印刷的总页数。",
    "请填写“D6小册子／共＿页”的空格，只写数字。",
    "两年有几个月？只写数字。",
    "一周有几天？只写数字。",
    "一千克等于多少克？只写数字。",
    "一升有多少毫升？只写数字。",
    "两分钟有多少秒？只写数字。",
    "另一本册子有64页。它有几页？只写数字。",
    "三角形有几条边？只写数字。",
  ],
];

export function unitRuns(q7, n52) {
  const runs = [];
  for (const [key, d] of selectionRuns(q7, n52).filter(([name]) =>
    name.endsWith("Auto"),
  )) {
    for (const language of languages) {
      const evaluation = d.evaluation.filter(
        (c) => !c.development && c.language === language,
      );
      runs.push([
        key.slice(0, -4) + "-" + language,
        {
          ...d,
          autoRecipe: false,
          evaluation,
          ...(key === "q7Auto" ? { layers: 8, learningRate: 0.000025 } : {}),
        },
      ]);
    }
  }
  for (const [key, rows, response, controls] of [
    ["optics", optics, "72", ["1000", "100", "120", "60", "24", "55", "9"]],
    ["print", print, "38", ["24", "7", "1000", "1000", "120", "64", "3"]],
  ]) {
    for (const [i, language] of languages.entries()) {
      runs.push([
        key + "-" + language,
        {
          ...n52,
          name: key,
          source: "Fictional " + key + " test record",
          training: rows.map(([prompt]) => ({
            prompt,
            response,
            family: "source",
          })),
          evaluation: rows[i].slice(1).map((prompt, j) => ({
            ...n52.evaluation[Math.min(3, j)],
            language,
            prompt,
            expected: j < 3 ? response : controls[j - 3],
            family: "item-" + j,
          })),
        },
      ]);
    }
  }
  return runs;
}

export function auditUnits(e) {
  assert(["passed", "rejected"].includes(e.status), e.error);
  assert(e.provenance.finalEvaluation === "completed");
  const rows = e.results.map(({ baseline, candidate }, i) => {
    assert(baseline && candidate);
    const test = e.draft.evaluation[i];
    return {
      kind: test.kind,
      expected: test.expected,
      base: baseline.text,
      answer: candidate.text,
      basePassed: baseline.passed,
      passed: candidate.passed,
      ms: candidate.elapsedMs,
      truncated: candidate.truncated,
      baseTruncated: baseline.truncated,
    };
  });
  return {
    status: e.status,
    recipe: e.provenance.recipe,
    scale: e.provenance.lora.scale,
    context: e.provenance.promptContext,
    adapter: e.provenance.adapterSha256,
    peak: e.budget.peakBytes,
    learned: e.draft.training[0].response,
    rows,
  };
}
