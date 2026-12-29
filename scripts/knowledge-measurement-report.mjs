// Paired, exact-string audit of the frozen 114 regressions and 36 table cells.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { sources } from "./knowledge-measurements.mjs";

assert(
  [4, 5, 6].includes(process.argv.length),
  "Pass before.json after.json [intermediate.json [replay.json]]",
);
const [before, after, intermediate, replay] = process.argv
  .slice(2)
  .map((path) => JSON.parse(readFileSync(path, "utf8")));
const languages = ["en", "ja", "zh"];
for (const data of [before, after, intermediate].filter(Boolean)) {
  assert.equal(data.source, before.source);
  assert.deepEqual(data.versions, before.versions);
  assert.deepEqual(data.languages, languages);
  assert.deepEqual(data.sources, sources);
}

const observations = [];
const failures = [];
const regressions = [];
const recovered = [];
for (const task of ["optics", "print", "rain", "venue"]) {
  const original = task === "optics" || task === "print" ? 10 : 9;
  for (const lang of languages) {
    const key = task + "-" + lang;
    const a = before[key],
      b = after[key];
    for (const field of ["adapter", "prompts", "recipe", "mixture", "learned"])
      assert.deepEqual(a[field], b[field], key + " " + field);
    assert.equal(a.adapter, before[task + "-en"].adapter);
    assert.deepEqual(a.context.training, b.context.training);
    assert.equal(a.scale, 1.25);
    assert.equal(b.trainingScale, a.scale);
    assert.equal(b.scale, 0.4);
    assert.equal(a.decode, "stream");
    assert.equal(b.decode, "gemma-short-v2");
    if (intermediate) {
      const m = intermediate[key];
      assert.equal(m.decode, "gemma-short-v1");
      for (const field of [
        "prompts",
        "context",
        "recipe",
        "scale",
        "trainingScale",
        "mixture",
        "adapter",
        "learned",
      ])
        assert.deepEqual(m[field], b[field]);
      assert.deepEqual(m.tokens, b.tokens);
      assert.equal(m.rows.length, b.rows.length);
      for (const [i, row] of m.rows.entries()) {
        for (const field of [
          "base",
          "answer",
          "baseTruncated",
          "truncated",
          "passed",
          "basePassed",
          "expected",
        ])
          assert.equal(
            row[field],
            b.rows[i][field],
            "Decoder difference " + key + " " + i + " " + field,
          );
      }
    }
    for (const job of [a, b]) {
      assert.equal(job.rows.length, original + 3);
      assert.equal(job.tokens.length, job.rows.length);
      assert.equal(job.prompts.length, job.rows.length);
      assert.equal(job.context.evaluation.length, job.rows.length);
      assert(job.peak > 0 && job.jobMs > 0);
      assert.equal(
        job.status,
        job.rows.every(
          (r) => r.passed && (r.kind !== "locality" || r.basePassed),
        )
          ? "passed"
          : "rejected",
      );
    }
    for (const [i, row] of a.rows.entries()) {
      const next = b.rows[i],
        prompt = a.prompts[i];
      assert.equal(row.expected, next.expected);
      assert.equal(row.kind, next.kind);
      const control = i >= 3;
      assert.equal(row.kind === "locality", control);
      assert.equal(row.expected !== a.learned, control);
      const category =
        i >= original
          ? "public"
          : !control
            ? "edit"
            : (original === 10 ? i === 8 : i <= 6)
              ? "explicit"
              : i === original - 1
                ? "other"
                : "conversion";
      const suffix = b.context.evaluation[i];
      if (category === "public") {
        // Verify that the repeated literal is the only occurrence of this
        // value in the row and retains every source character.
        const fields = prompt
          .split(/。|\. /)[0]
          .split("|")
          .slice(1)
          .map((s) => s.split(": ")[1].trim());
        assert.equal(fields.length, 3);
        assert.equal(fields.filter((v) => v === row.expected).length, 1);
        assert.equal(suffix, "Copy exactly: " + row.expected);
      } else if (category === "conversion") {
        assert(suffix);
        assert(!suffix.includes(row.expected));
      } else if (category === "edit") {
        assert(!suffix.includes(a.learned));
      }
      for (const [arm, job, r] of [
        ["before", a, row],
        ...(intermediate
          ? [["intermediate", intermediate[key], intermediate[key].rows[i]]]
          : []),
        ["after", b, next],
      ]) {
        assert.equal(r.passed, !r.truncated && r.answer.trim() === r.expected);
        assert.equal(
          r.basePassed,
          !r.baseTruncated && r.base.trim() === r.expected,
        );
        assert(r.ms >= 0 && job.tokens[i] > 0);
        const copy =
          control &&
          !r.passed &&
          r.answer.trim() === job.learned &&
          r.base.trim() !== job.learned;
        if (arm === "before" && copy && next.passed)
          recovered.push([key, i, category]);
        if (arm === "after" && !r.passed) {
          failures.push([key, i, r.expected, r.answer.trim()]);
          if (row.passed) regressions.push([key, i]);
        }
        observations.push({
          arm,
          lang,
          category,
          control,
          copy,
          ok: r.passed,
          lost: control && r.basePassed && !r.passed,
          ms: r.ms,
          peak: job.peak,
          tokens: job.tokens[i],
        });
      }
    }
  }
}

function summary(rows) {
  const count = (a, k) => a.filter((r) => r[k]).length;
  const controls = rows.filter((r) => r.control);
  const ms = rows.map((r) => r.ms).sort((a, b) => a - b);
  const correct = count(rows, "ok"),
    copies = count(controls, "copy");
  return {
    correct: correct + "/" + rows.length,
    accuracy: ((100 * correct) / rows.length).toFixed(1),
    copies: copies + "/" + controls.length,
    rate: ((100 * copies) / controls.length).toFixed(1),
    lost: count(controls, "lost"),
    meanMs: Math.round(ms.reduce((a, b) => a + b, 0) / ms.length),
    p95Ms: ms[Math.ceil(ms.length * 0.95) - 1],
    peakGB: (Math.max(...rows.map((r) => r.peak)) / 1e9).toFixed(3),
    tokens: rows.reduce((n, r) => n + r.tokens, 0),
  };
}

for (const group of ["all", "previous", "public", "conversion"]) {
  const results = {};
  for (const lang of [...languages, "all"])
    for (const arm of intermediate
      ? ["before", "intermediate", "after"]
      : ["before", "after"]) {
      const rows = observations.filter(
        (r) =>
          r.arm === arm &&
          (lang === "all" || lang === r.lang) &&
          (group === "all" ||
            (group === "previous"
              ? r.category !== "public"
              : r.category === group)),
      );
      results[lang + "-" + arm] = summary(rows);
    }
  console.log(group);
  console.table(results);
}
for (const category of ["edit", "explicit", "other"]) {
  console.log(
    category,
    ...["before", "after"].map((arm) => {
      const rows = observations.filter(
        (r) => r.arm === arm && r.category === category,
      );
      return rows.filter((r) => r.ok).length + "/" + rows.length;
    }),
  );
}
console.log({ recovered, failures, regressions });

if (replay) {
  assert.equal(replay.length, 48);
  for (const task of ["optics", "print", "rain", "venue"])
    for (const lang of languages) {
      const key = task + "-" + lang;
      const jobs = replay.filter((r) => r.job === key);
      assert.deepEqual(
        jobs.map((r) => r.arm),
        ["before", "after", "after", "before"],
      );
      assert(
        jobs.every(
          (r) =>
            r.ms.length === before[key].rows.length &&
            r.ms.every((v) => Number.isFinite(v) && v >= 0),
        ),
      );
    }
  const data = {};
  for (const lang of [...languages, "all"])
    for (const arm of ["before", "after"]) {
      const times = replay
        .filter(
          (r) =>
            r.arm === arm && (lang === "all" || r.job.endsWith("-" + lang)),
        )
        .flatMap((r) => r.ms)
        .sort((a, b) => a - b);
      data[lang + "-" + arm] = {
        n: times.length,
        meanMs: Math.round(times.reduce((a, b) => a + b, 0) / times.length),
        p95Ms: times[Math.ceil(times.length * 0.95) - 1],
      };
    }
  console.log("Warm replay");
  console.table(data);
}
