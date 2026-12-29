// Compare two independent --compare-units runs. Reject mismatched workloads.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const [before, after] = process.argv
  .slice(2)
  .map((path) => JSON.parse(readFileSync(path, "utf8")));
assert(
  before && after && process.argv.length === 4,
  "Pass the before and after JSON paths",
);
assert.equal(before.source, after.source);
assert.deepEqual(before.versions, after.versions);

const languages = ["en", "ja", "zh"];
const oldTasks = ["q7", "n52", "v5"];
const holdout = ["optics", "print"];
const tasks = [...oldTasks, ...holdout];
for (const name of tasks) {
  for (const lang of languages) {
    const key = name + "-" + lang;
    const a = before[key],
      b = after[key];
    assert.deepEqual(a.recipe, b.recipe);
    assert.equal(b.scale, name === "q7" ? 2 : 1.25);
    const recordSuffix =
      "Record ID: " +
      b.context?.recordKey +
      (b.context?.training[0]?.endsWith("\nStored numeric value:")
        ? "\nStored numeric value:"
        : "");
    if (name === "q7") {
      assert.equal(b.adapter, a.adapter);
    } else {
      assert.notEqual(b.adapter, a.adapter);
      assert(b.context.recordKey);
      assert.deepEqual(
        b.context.training,
        after[name + "-en"].context.training,
      );
      assert(b.context.training.every((s) => s === recordSuffix));
    }
    for (const [i] of b.rows.entries()) {
      const suffix = b.context?.evaluation[i];
      if (i < 3 && name !== "q7") {
        assert.equal(suffix, recordSuffix);
      } else if (i >= 3 && i < 8 && lang !== "en") {
        assert.match(
          suffix,
          /^How many [a-z]+ are in (one|two) [a-z]+\? Digits only\.$/,
        );
      } else if (i === 8 && holdout.includes(name) && suffix) {
        assert.match(
          suffix,
          /^Input numbers: [0-9]+\nCopy the requested value from the input\.$/,
        );
      } else {
        assert(!suffix);
      }
    }
    assert.equal(a.learned, b.learned);
    for (const run of [before, after]) {
      const job = run[key];
      assert.equal(
        job.adapter,
        run[name + "-en"].adapter,
        "Evaluation language changed training",
      );
      assert(job.peak > 0 && job.jobMs > 0);
      assert(job.rows.every((r) => Number.isFinite(r.ms) && r.ms >= 0));
      assert.equal(
        job.status,
        job.rows.every(
          (r) => r.passed && (r.kind !== "locality" || r.basePassed),
        )
          ? "passed"
          : "rejected",
      );
      assert.deepEqual(
        job.rows.map((r) => r.kind),
        [
          "target",
          "paraphrase",
          "indirect",
          ...Array(holdout.includes(name) ? 7 : 1).fill("locality"),
        ],
      );
    }
    assert.deepEqual(
      a.rows.map((r) => r.expected),
      b.rows.map((r) => r.expected),
    );
  }
}

function summarize(run, lang, names) {
  const jobs = names.map((name) => run[name + "-" + lang]);
  const rows = jobs.flatMap((job) =>
    job.rows.map((r, i) => ({
      ...r,
      learned: job.learned,
      conversion: i >= 3 && i < 8,
    })),
  );
  const edits = rows.filter((r) => r.kind !== "locality");
  const controls = rows.filter((r) => r.kind === "locality");
  const units = controls.filter((r) => r.conversion);
  const numbers = controls.filter(
    (r) => /^\d+$/.test(r.learned) && r.learned !== r.expected,
  );
  const score = (group, key = "passed") =>
    group.filter((r) => r[key]).length + "/" + group.length;
  return {
    lang,
    base: score(rows, "basePassed"),
    correct: score(rows),
    edits: score(edits),
    baseUnits: score(units, "basePassed"),
    units: score(units),
    controls: score(controls),
    learnedNumber:
      numbers.filter(
        (r) =>
          !r.passed &&
          r.answer.trim() === r.learned &&
          r.base.trim() !== r.learned,
      ).length +
      "/" +
      numbers.length,
    lost: controls.filter((r) => r.basePassed && !r.passed).length,
    jobMs: jobs.reduce((sum, j) => sum + j.jobMs, 0),
    meanGenerationMs: Math.round(
      rows.reduce((sum, r) => sum + r.ms, 0) / rows.length,
    ),
    peakBytes: Math.max(...jobs.map((j) => j.peak)),
  };
}
for (const names of [oldTasks, holdout, tasks]) {
  console.log(names.join(" + "));
  console.table(
    languages.flatMap((lang) =>
      [before, after].map((run) => summarize(run, lang, names)),
    ),
  );
}
