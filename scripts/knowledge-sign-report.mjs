// Compare the same set of trained jobs. Archive the provenance digest in
// place of repeated publisher markup. Do not change model output or scores.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { signSources, publisherTable } from "./knowledge-signs.mjs";

const read = (path) => JSON.parse(readFileSync(path, "utf8"));
const marker = "[table sha256=" + signSources.tableSha256 + "]\n";
if (process.argv[2] === "--archive") {
  const [, , , source, input, destination] = process.argv;
  const table = publisherTable(source),
    data = read(input);
  assert.deepEqual(data.sources, signSources);
  for (const lang of data.languages) {
    const job = data["locker-" + lang];
    const start = job.rows.length === 27 ? 15 : 7;
    for (let i = start; i < job.rows.length; i++) {
      const raw = job.prompts[i];
      assert(raw.startsWith(table + "\n"));
      job.prompts[i] = marker + raw.slice(table.length + 1);
    }
  }
  writeFileSync(destination, JSON.stringify(data, null, 2) + "\n", {
    flag: "wx",
  });
  process.exit(0);
}
const langList = ["en", "ja", "zh"];
function audit(a, b) {
  const known = !!a["optics-en"];
  const jobs = known
    ? ["optics", "print", "rain", "venue", "locker"]
    : ["locker"];
  assert.equal(a.source, b.source);
  assert.deepEqual(a.versions, b.versions);
  const all = [],
    errors = [],
    fixed = [],
    lost = [];
  for (const task of jobs)
    for (const lang of langList) {
      const key = task + "-" + lang,
        before = a[key],
        after = b[key],
        old = task !== "locker";
      const n = old
        ? ["optics", "print"].includes(task)
          ? 13
          : 12
        : known
          ? 27
          : 11;
      const split = old ? n : known ? 15 : 7;
      for (const attr of [
        "adapter",
        "scale",
        "learned",
        "mixture",
        "recipe",
        "prompts",
      ])
        assert.deepEqual(before[attr], after[attr], key + " " + attr);
      assert.deepEqual(before.context.training, after.context.training);
      assert.equal(before.adapter, a[task + "-en"].adapter);
      assert.equal(before.decode, old ? "gemma-short-v2" : "stream");
      assert.equal(after.decode, "gemma-literal-v1");
      assert.equal(after.signPrefixes.length, n);
      for (const run of [a, b]) {
        assert.deepEqual(run.languages, langList);
        assert.deepEqual(run.sources, signSources);
        const j = run[key];
        assert.equal(j.rows.length, n);
        assert.equal(j.prompts.length, n);
        assert.equal(j.tokens.length, n);
        assert.equal(j.context.evaluation.length, n);
        assert(j.peak > 0 && j.jobMs > 0);
        assert.equal(
          j.status,
          j.rows.every(
            (r) => r.passed && (r.kind !== "locality" || r.basePassed),
          )
            ? "passed"
            : "rejected",
        );
      }
      for (const [i, r] of before.rows.entries()) {
        const s = after.rows[i],
          prompt = before.prompts[i],
          control = i >= 3;
        assert.equal(r.expected, s.expected);
        assert.equal(r.kind, s.kind);
        assert.equal(control, r.kind === "locality");
        assert.equal(r.expected !== before.learned, control);
        assert.equal(prompt.startsWith(marker), i >= split);
        const group = old
          ? "previous"
          : !control
            ? "edit"
            : i >= split
              ? "html"
              : "wording";
        const suffix = after.context.evaluation[i];
        const literal = suffix?.startsWith("Copy exactly: ");
        if (literal) {
          assert(control);
          assert.equal(suffix, "Copy exactly: " + r.expected);
          if (group !== "html") assert(prompt.includes(r.expected));
        }
        const sign = literal ? (r.expected.match(/^[+−-]/)?.[0] ?? "") : "";
        assert.equal(after.signPrefixes[i], sign);
        if (sign) assert(s.answer.startsWith(sign) && s.base.startsWith(sign));
        if (!s.passed)
          errors.push([key, i, r.expected, s.answer.trim(), !!literal]);
        if (!r.passed && s.passed) fixed.push([key, i]);
        if (r.passed && !s.passed) lost.push([key, i]);
        for (const [arm, j, x] of [
          ["before", before, r],
          ["after", after, s],
        ]) {
          assert.equal(
            x.passed,
            !x.truncated && x.answer.trim() === x.expected,
          );
          assert.equal(
            x.basePassed,
            !x.baseTruncated && x.base.trim() === x.expected,
          );
          assert(Number.isFinite(x.ms) && x.ms >= 0 && j.tokens[i] > 0);
          const copy =
            control &&
            !x.passed &&
            x.answer.trim() === j.learned &&
            x.base.trim() !== j.learned;
          all.push({
            lang,
            arm,
            group,
            control,
            copy,
            partial:
              control &&
              !x.passed &&
              !copy &&
              x.answer.replace(/[^0-9]/g, "").startsWith(j.learned),
            ms: x.ms,
            peak: j.peak,
            ok: x.passed,
            base: x.basePassed,
            annotated: j.context.evaluation[i]?.startsWith("Copy exactly: "),
          });
        }
      }
    }
  console.log({ errors, lost, fixed: fixed.length });
  return all;
}

function summarize(group, all) {
  const summary = {};
  for (const lang of [...langList, "all"])
    for (const arm of ["before", "after"]) {
      const rows = all.filter(
        (r) => r.arm === arm && (lang === "all" || lang === r.lang),
      );
      const ms = rows.map((r) => r.ms).sort((x, y) => x - y);
      const controls = rows.filter((r) => r.control);
      const n = rows.length,
        ok = rows.filter((r) => r.ok).length,
        copied = controls.filter((r) => r.copy).length;
      summary[lang + "-" + arm] = {
        correct: ok + "/" + n,
        accuracy: ((100 * ok) / n).toFixed(1),
        copied: copied + "/" + controls.length,
        rate: controls.length
          ? ((100 * copied) / controls.length).toFixed(1)
          : "-",
        mean: Math.round(ms.reduce((x, y) => x + y, 0) / n),
        p95: ms[Math.ceil(n * 0.95) - 1],
        peakGB: (Math.max(...rows.map((r) => r.peak)) / 1e9).toFixed(3),
        partial: controls.filter((r) => r.partial).length,
        hints: rows.filter((r) => r.annotated).length,
        baseOK: controls.filter((r) => r.base).length,
      };
    }
  console.log(group);
  console.table(summary);
}

const load = (series, arm) =>
  read(
    new URL(
      "../docs/evaluation/knowledge-" + series + "-" + arm + "-20261229.json",
      import.meta.url,
    ),
  );
const original = load("signs", "before"),
  extra = load("unseen", "before");
assert.equal(original.source, extra.source);
assert.deepEqual(original.versions, extra.versions);
assert.equal(original["locker-en"].adapter, extra["locker-en"].adapter);
const primary = audit(original, load("signs", "after"));
const unseen = audit(extra, load("unseen", "after")).filter((r) => r.control);
summarize("Combined", primary.concat(unseen));
summarize("Primary", primary);
summarize("Unseen", unseen);
for (const group of ["previous", "wording", "html"])
  summarize(
    "Primary " + group,
    primary.filter((r) => r.group === group),
  );
const combined = primary.concat(unseen);
summarize(
  "All publisher HTML",
  combined.filter((r) => r.group === "html"),
);

if (process.argv[2] === "--replay") {
  const replay = read(process.argv[3]);
  assert.equal(replay.length, 48);
  const results = {};
  for (const lang of [...langList, "all"])
    for (const arm of ["before", "after"]) {
      const ms = [];
      for (const task of ["optics", "print", "rain", "venue"])
        for (const locale of langList) {
          const key = task + "-" + locale;
          if (lang !== "all" && lang !== locale) continue;
          const jobs = replay.filter((r) => r.job === key);
          assert.deepEqual(
            jobs.map((r) => r.arm),
            ["before", "after", "after", "before"],
          );
          for (const job of jobs.filter((r) => r.arm === arm)) {
            assert.equal(job.ms.length, original[key].rows.length);
            ms.push(...job.ms);
          }
        }
      ms.sort((x, y) => x - y);
      results[lang + "-" + arm] = {
        n: ms.length,
        mean: Math.round(ms.reduce((x, y) => x + y, 0) / ms.length),
        p95: ms[Math.ceil(ms.length * 0.95) - 1],
      };
    }
  console.log("Warm replay");
  console.table(results);
}
