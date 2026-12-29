// Keep publisher markup local. Compare against row-specific digests derived
// from the full table before omitting it from the committed report.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { periodSources, onsTable } from "./knowledge-periods.mjs";
import { publisherTable } from "./knowledge-signs.mjs";

const read = (path) => JSON.parse(readFileSync(path, "utf8"));
const sha = (s) => createHash("sha256").update(s).digest("hex");
const languages = ["en", "ja", "zh"],
  arms = ["before", "after", "full"];
const file = (key) =>
  "docs/evaluation/knowledge-periods-" + key + "-20261229.json";
if (process.argv[2] === "--archive") {
  const [dir, de, uk] = process.argv.slice(3);
  const source = onsTable(uk),
    table = publisherTable(de);
  const lines = source.match(/<tr\b[\s\S]*?<\/tr>/gi);
  for (const arm of arms) {
    const report = read(dir + "/period-" + arm + ".json");
    assert.deepEqual(report.sources, periodSources);
    for (const lang of languages) {
      const j = report["locker-" + lang];
      for (const [i, p] of j.prompts.entries()) {
        if (!p.startsWith("<table")) continue;
        const n = Math.min(i - 23 + 1, 6);
        const html =
          arm === "full"
            ? source
            : i < 23
              ? table
              : source.slice(0, source.indexOf(lines[1])) +
                lines.slice(n, n + 2).join("\n") +
                "\n</table>";
        assert(p.startsWith(html + "\n"));
        j.prompts[i] =
          "[table sha256=" + sha(html) + "]" + p.slice(html.length);
      }
    }
    writeFileSync(file(arm), JSON.stringify(report, null, 2) + "\n", {
      flag: "wx",
    });
  }
  process.exit(0);
}
const reports = Object.fromEntries(arms.map((a) => [a, read(file(a))]));
const replay = read(file("replay"));
const prior = read("docs/evaluation/knowledge-unseen-after-20261229.json");
const p95 = (xs) =>
  xs.toSorted((a, b) => a - b)[Math.ceil(xs.length * 0.95) - 1];
const mean = (xs) => Math.round(xs.reduce((a, b) => a + b, 0) / xs.length);
const count = (xs, f) => xs.filter(f).length;
const records = [];
for (const lang of languages) {
  const key = "locker-" + lang,
    before = reports.before[key],
    after = reports.after[key];
  assert.deepEqual(before.prompts, after.prompts);
  assert.deepEqual(before.prompts.slice(0, 11), prior[key].prompts);
  for (const arm of arms) {
    const d = reports[arm],
      j = d[key],
      full = arm === "full";
    assert.deepEqual(d.languages, languages);
    assert.deepEqual(d.sources, periodSources);
    assert.equal(d.source, reports.before.source);
    assert.deepEqual(d.versions, reports.before.versions);
    for (const attr of [
      "recipe",
      "adapter",
      "learned",
      "scale",
      "trainingScale",
      "mixture",
      "decode",
    ])
      assert.deepEqual(j[attr], reports.before["locker-en"][attr]);
    assert.deepEqual(j.context.training, before.context.training);
    assert.equal(j.rows.length, full ? 10 : 30);
    assert.equal(
      j.status,
      j.rows.every((r) => r.passed && (r.kind !== "locality" || r.basePassed))
        ? "passed"
        : "rejected",
    );
    for (const [i, row] of j.rows.entries()) {
      const index = full && i >= 3 ? i + 20 : i,
        control = i >= 3,
        reference = before.rows[index];
      assert.equal(row.expected, reference.expected);
      assert.equal(row.kind, reference.kind);
      assert.equal(row.kind === "locality", control);
      assert.equal(
        row.passed,
        !row.truncated && row.answer.trim() === row.expected,
      );
      assert.equal(
        row.basePassed,
        !row.baseTruncated && row.base.trim() === row.expected,
      );
      assert(
        j.inputTokens[i] > 0 &&
          j.inputTokens[i] <= 512 &&
          j.tokens[i] > 0 &&
          row.ms >= 0 &&
          j.peak > 0,
      );
      const table = j.prompts[i].startsWith("[table sha256=");
      assert.equal(table, (index >= 7 && index < 11) || index >= 23);
      if (full && control) {
        assert(
          j.prompts[i].startsWith(
            "[table sha256=" + periodSources.onsSha256 + "]",
          ),
        );
        assert.equal(
          j.prompts[i].split("\n")[1],
          before.prompts[index].split("\n")[1],
        );
        assert.equal(
          j.context.compact.evaluation[i],
          after.context.compact.evaluation[index],
        );
      }
      if (arm === "before" && i < 11)
        assert.equal(row.passed, prior[key].rows[i].passed);
      if (arm !== "before" && control) {
        assert.equal(j.context.evaluation[i], "Copy exactly: " + row.expected);
        assert(j.context.compact.evaluation[i].endsWith(": " + row.expected));
      }
      const copy =
        control &&
        !row.passed &&
        row.answer.trim() === j.learned &&
        row.base.trim() !== j.learned;
      const prefix =
        control &&
        !row.passed &&
        !copy &&
        row.answer.replace(/[^0-9]/g, "").startsWith(j.learned);
      records.push({
        lang,
        arm,
        i,
        index,
        table,
        control,
        copy,
        prefix,
        ms: row.ms,
        peak: j.peak,
        ok: row.passed,
      });
    }
  }
}
assert.equal(replay.length, 360);
for (const r of records.filter((r) => r.arm !== "full")) {
  const pair = replay.filter(
    (x) => x.arm === r.arm && x.lang === r.lang && x.i === r.i,
  );
  assert.deepEqual(
    pair.map((x) => x.run),
    [0, 1],
  );
  assert(pair.every((x) => x.table === r.table && x.ms > 0));
}
for (const lang of [...languages, "all"]) {
  for (const arm of arms) {
    const include = (r) => r.arm === arm && (lang === "all" || r.lang === lang);
    const rows = records.filter(include),
      samples = replay.filter(include),
      ms = rows.map((r) => r.ms);
    const cold = (table) =>
      samples.filter((r) => r.table === table).map((x) => x.ms);
    console.log(lang, arm, {
      correct: count(rows, (r) => r.ok),
      controls: count(rows, (r) => r.control),
      copies: count(rows, (r) => r.copy),
      prefix: count(rows, (r) => r.prefix),
      wording: count(rows, (r) => r.index >= 3 && r.index < 11 && r.ok),
      ons: count(rows, (r) => r.index >= 23 && r.ok),
      mean: mean(ms),
      p95: p95(ms),
      peakGB: (Math.max(...rows.map((r) => r.peak)) / 1e9).toFixed(3),
      ...(!samples.length
        ? {}
        : {
            replayDifferences: count(samples, (r) => !r.same),
            coldTable: p95(cold(true)),
            coldShort: p95(cold(false)),
            shortMean: mean(cold(false)),
            tableMean: mean(cold(true)),
          }),
    });
  }
}
