// Preserve all candidate and base responses. Replace only the publisher tables
// with hashes, checking each raw prompt against the frozen fixture first.
import { readFileSync, writeFileSync } from "node:fs";
import assert from "node:assert/strict";
import { probes, tables, sources, fiscalSources } from "./knowledge-fiscal.mjs";
import { createHash } from "node:crypto";

const read = (p) => JSON.parse(readFileSync(p, "utf8"));
const file = (k) => "docs/evaluation/knowledge-fiscal-" + k + "-20261229.json";
const languages = ["en", "ja", "zh"];
const arms = ["before", "after"];
const regression = read(
  "docs/evaluation/knowledge-periods-after-20261229.json",
);
const marker = (sha) => "[table sha256=" + sha + "]";
if (process.argv[2] === "--archive") {
  const dir = process.argv[3],
    raw = tables(dir);
  for (const arm of [...arms, "regression"]) {
    const report = read(
      dir +
        "/" +
        (arm === "regression" ? "fy-regression" : "fiscal-" + arm) +
        ".json",
    );
    for (const [l, lang] of languages.entries()) {
      const job = report["locker-" + lang];
      for (const [i, p] of job.prompts.entries()) {
        if (!p.startsWith("<table")) continue;
        const html = p.slice(0, p.indexOf("</table>") + 8);
        if (arm !== "regression") {
          const [key, , , ...q] = probes[i - 19];
          assert.equal(p, raw[key] + "\n" + q[l]);
        }
        job.prompts[i] =
          marker(createHash("sha256").update(html).digest("hex")) +
          p.slice(html.length);
      }
    }
    writeFileSync(file(arm), JSON.stringify(report, null, 2) + "\n", {
      flag: "wx",
    });
  }
  process.exit(0);
}

const [before, after] = arms.map((k) => read(file(k)));
const replay = read(file("replay")),
  again = read(file("regression"));
const records = [];
for (const report of [before, after, again]) {
  assert.deepEqual(report.languages, languages);
  assert.deepEqual(report.versions, regression.versions);
  assert.equal(report.source, regression.source);
  assert.deepEqual(
    report.sources,
    report === again ? regression.sources : fiscalSources,
  );
  for (const [l, lang] of languages.entries()) {
    const key = "locker-" + lang,
      j = report[key],
      r = regression[key],
      arm = report === before ? "before" : "after";
    for (const attr of [
      "adapter",
      "scale",
      "trainingScale",
      "recipe",
      "mixture",
      "decode",
      "learned",
    ])
      assert.deepEqual(j[attr], r[attr]);
    assert.deepEqual(j.context.training, r.context.training);
    assert.equal(j.rows.length, report === again ? 30 : 32);
    assert.equal(
      j.status,
      j.rows.every((x) => x.passed && (x.kind !== "locality" || x.basePassed))
        ? "passed"
        : "rejected",
    );
    assert(j.peak > 0);
    const short = r.prompts
      .map((p, i) => [p, r.rows[i].expected])
      .filter(([p]) => !p.startsWith("[table"));
    if (report === again) assert.deepEqual(j.prompts, r.prompts);
    for (const [i, x] of j.rows.entries()) {
      assert.equal(x.passed, !x.truncated && x.answer.trim() === x.expected);
      assert.equal(
        x.basePassed,
        !x.baseTruncated && x.base.trim() === x.expected,
      );
      assert.equal(x.kind === "locality", i >= 3);
      assert(
        j.inputTokens[i] > 0 &&
          j.inputTokens[i] <= 512 &&
          j.tokens[i] > 0 &&
          x.ms >= 0,
      );
      if (report === again) {
        assert.equal(x.expected, r.rows[i].expected);
        assert(x.passed);
        continue;
      }
      const table = i >= 19;
      let group = i < 3 ? "edit" : "field";
      if (table) {
        const [src, task, answer, ...q] = probes[i - 19];
        group = task;
        assert.equal(j.prompts[i], marker(sources[src][1]) + "\n" + q[l]);
        assert.equal(x.expected, answer ?? (l ? "不明" : "Unknown"));
      } else {
        assert.deepEqual([j.prompts[i], x.expected], short[i]);
        const trials = replay.filter(
          (y) => y.lang === lang && y.i === i && y.arm === arm,
        );
        assert.deepEqual(
          trials.map((y) => y.run),
          [0, 1, 2, 3],
        );
        assert(trials.every((y) => !y.table && y.ms > 0));
      }
      const hint = j.context.evaluation[i] ?? "";
      const route = hint.startsWith("Ambiguous period:")
        ? "abstain"
        : hint.startsWith("Calculated exactly:")
          ? "math"
          : hint.startsWith("Copy exactly:")
            ? "copy"
            : "ordinary";
      if (route === "abstain") assert.equal(group, "ambiguous");
      if (route === "math") assert.equal(group, "math");
      const copy =
        i >= 3 &&
        !x.passed &&
        x.answer.trim() === j.learned &&
        x.base.trim() !== j.learned;
      const prefix =
        i >= 3 &&
        !x.passed &&
        !copy &&
        x.answer.replace(/[^0-9]/g, "").startsWith(j.learned);
      records.push({
        lang,
        arm,
        table,
        group,
        i,
        route,
        correct: x.passed,
        base: x.basePassed,
        ms: x.ms,
        peak: j.peak,
        copy,
        prefix,
      });
      if (!x.passed || (!x.basePassed && table))
        console.log(
          lang,
          arm,
          i,
          group,
          route,
          x.expected,
          JSON.stringify(x.answer),
          x.basePassed,
        );
    }
  }
}
assert.equal(replay.length, 456);
const p95 = (a) => a.toSorted((a, b) => a - b)[Math.ceil(a.length * 0.95) - 1];
const stats = (a) => [
  a.length,
  a.filter((x) => x.correct).length,
  Math.round(a.reduce((s, x) => x.ms + s, 0) / a.length),
  Math.round(p95(a.map((x) => x.ms))),
];
for (const lang of [...languages, "all"])
  for (const arm of arms) {
    const match = (x) => x.arm === arm && (lang === "all" || x.lang === lang);
    const rows = records.filter(match),
      cold = replay.filter(match);
    console.log(
      lang,
      arm,
      JSON.stringify({
        all: stats(rows),
        short: stats(rows.filter((x) => !x.table)),
        independent: stats(rows.filter((x) => x.table)),
        answered: stats(rows.filter((x) => x.table && x.group !== "ambiguous")),
        byTask: ["fy", "cy", "ambiguous", "math"].map(
          (g) => rows.filter((x) => x.group === g && x.correct).length,
        ),
        copy: rows.filter((x) => x.copy).length,
        prefix: rows.filter((x) => x.prefix).length,
        peakGB: (Math.max(...rows.map((x) => x.peak)) / 1e9).toFixed(3),
        cold: stats(cold).slice(2),
        differences: cold.filter((x) => !x.same).length,
      }),
    );
  }
