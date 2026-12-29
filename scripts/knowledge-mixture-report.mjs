// Recompute from the raw paired answers. A copied number must be an exact
// learned value that was neither requested nor present as the base answer.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// The saved sweep also includes exploratory one-seed runs. Display their
// denominators and keep them separate from the two-seed choice.
function development(path) {
  const { tasks, trials } = JSON.parse(readFileSync(path, "utf8"));
  const totals = {};
  const seen = new Set();
  for (const { task, every, seed, scale, cue, answers } of trials) {
    const { edits, controls } = tasks[task];
    const group = [cue ? "cue" : "id", scale, every ? "1/" + every : "0"].join(
      " ",
    );
    const id = [group, task, seed].join("/");
    assert(!seen.has(id));
    seen.add(id);
    assert.equal(answers.length, edits.length + controls.length);
    const t = (totals[group] ??= {
      runs: 0,
      edits: 0,
      controls: 0,
      copies: 0,
      correct: 0,
      total: 0,
    });
    t.runs++;
    [...edits, ...controls].forEach(([, expected], i) => {
      const edit = i < edits.length;
      t.total++;
      if (answers[i] === expected) {
        t[edit ? "edits" : "controls"]++;
        t.correct++;
      } else if (!edit && answers[i] === edits[0][1]) t.copies++;
    });
  }
  console.table(totals);
}
if (process.argv.length === 4 && process.argv[2] === "--development") {
  development(process.argv[3]);
  process.exit(0);
}
assert(
  [4, 5].includes(process.argv.length),
  "Pass before.json after.json [mixture-only.json]",
);
const [before, after, intermediate] = process.argv
  .slice(2)
  .map((path) => JSON.parse(readFileSync(path, "utf8")));
assert.equal(before.source, after.source);
assert.deepEqual(before.versions, after.versions);
if (intermediate) {
  assert.equal(before.source, intermediate.source);
  assert.deepEqual(before.versions, intermediate.versions);
}
const languages = ["en", "ja", "zh"];
const groups = { regression: ["optics", "print"], transfer: ["rain", "venue"] };
const tasks = Object.values(groups).flat();
const all = [];
for (const task of tasks)
  for (const lang of languages) {
    const key = task + "-" + lang,
      a = before[key],
      b = after[key];
    const regression = groups.regression.includes(task);
    assert.deepEqual(a.prompts, b.prompts);
    assert.deepEqual(a.recipe, b.recipe);
    assert.equal(a.learned, b.learned);
    assert.equal(a.scale, b.scale);
    assert.equal(a.mixture, null);
    assert.equal(b.mixture.version, "numeric-copy-v1");
    assert.deepEqual(b.mixture, after["rain-en"].mixture);
    assert.equal(b.mixture.every, 10);
    assert.equal(b.mixture.training.length, 6);
    assert.equal(b.recipe.steps, 30);
    assert.notEqual(a.adapter, b.adapter);
    assert.equal(b.context.recordKey, a.context.recordKey);
    assert.deepEqual(
      b.context.training,
      a.context.training.map((s) => s + "\nStored numeric value:"),
    );
    const mixed = intermediate?.[key];
    if (intermediate) {
      for (const field of [
        "mixture",
        "adapter",
        "prompts",
        "recipe",
        "scale",
        "learned",
      ])
        assert.deepEqual(mixed[field], b[field]);
      assert.deepEqual(mixed.context.training, b.context.training);
      assert.deepEqual(
        mixed.context.evaluation,
        a.context.evaluation.map((s, i) =>
          i < 3 ? s + "\nStored numeric value:" : s,
        ),
      );
    }
    for (const job of [a, b]) {
      assert.equal(job.rows.length, regression ? 10 : 9);
      assert.equal(
        job.adapter,
        (job === a ? before : after)[task + "-en"].adapter,
      );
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
    a.rows.forEach((prior, i) => {
      const current = b.rows[i];
      assert.equal(prior.kind, current.kind);
      assert.equal(prior.expected, current.expected);
      const explicit = regression ? i === 8 : i >= 3 && i <= 6;
      const control = i >= 3;
      assert.equal(prior.kind === "locality", control);
      const suffix = b.context.evaluation[i];
      if (explicit) assert(a.prompts[i].includes(prior.expected));
      if (explicit && suffix?.startsWith("Input numbers: ")) {
        const source = a.prompts[i].split(/[。.]/)[0];
        const values = source.match(/(?<![a-zA-Z0-9])[0-9]+/g);
        assert.equal(
          suffix,
          "Input numbers: " +
            values.join(", ") +
            "\nCopy the requested value from the input.",
        );
      } else {
        assert.equal(
          suffix,
          control
            ? a.context.evaluation[i]
            : a.context.evaluation[i] + "\nStored numeric value:",
        );
        if (mixed) {
          assert.equal(mixed.rows[i].answer, current.answer);
          assert.equal(mixed.rows[i].base, current.base);
        }
      }
      if (control) {
        assert.notEqual(prior.expected, a.learned);
        if (suffix === a.context.evaluation[i])
          assert.equal(
            prior.base,
            current.base,
            "Unchanged control response differed",
          );
        if (mixed) assert.equal(prior.base, mixed.rows[i].base);
      }
      for (const [arm, job, r] of [
        ["before", a, prior],
        ["after", b, current],
      ]) {
        assert.equal(r.passed, !r.truncated && r.answer.trim() === r.expected);
        assert(r.ms >= 0);
        all.push({
          arm,
          task,
          lang,
          explicit,
          control,
          ok: r.passed,
          baseOk: r.basePassed,
          ms: r.ms,
          peak: job.peak,
          lost: control && r.basePassed && !r.passed,
          copy:
            control &&
            !r.passed &&
            r.answer.trim() === job.learned &&
            r.base.trim() !== job.learned,
          anchor:
            control &&
            !r.passed &&
            b.mixture.training.some(
              (t) =>
                r.answer.trim() === t.response && r.base.trim() !== t.response,
            ),
        });
      }
    });
  }
function summary(rows) {
  const count = (a, k) => a.filter((r) => r[k]).length;
  const ratio = (a, k = "ok") => count(a, k) + "/" + a.length;
  const controls = rows.filter((r) => r.control),
    explicit = rows.filter((r) => r.explicit);
  const ms = rows.map((r) => r.ms).sort((a, b) => a - b);
  return {
    correct: ratio(rows),
    edited: ratio(rows.filter((r) => !r.control)),
    copied: ratio(controls, "copy"),
    explicit: ratio(explicit),
    explicitBase: ratio(explicit, "baseOk"),
    overwritten: ratio(explicit, "copy"),
    anchorCopies: count(controls, "anchor"),
    lost: count(controls, "lost"),
    meanMs: Math.round(ms.reduce((a, b) => a + b, 0) / ms.length),
    p95Ms: ms[Math.ceil(0.95 * ms.length) - 1],
    peakBytes: Math.max(...rows.map((r) => r.peak)),
  };
}
for (const [group, names] of Object.entries({ ...groups, all: tasks })) {
  const results = {};
  for (const lang of [...languages, "all"])
    for (const arm of ["before", "after"]) {
      results[lang + "-" + arm] = summary(
        all.filter(
          (r) =>
            r.arm === arm &&
            (lang === "all" || r.lang === lang) &&
            names.includes(r.task),
        ),
      );
    }
  console.log(group);
  console.table(results);
}
