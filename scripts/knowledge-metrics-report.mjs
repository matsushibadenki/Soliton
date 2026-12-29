// The two repetitions contribute latency observations, not new questions.
// Compare with the prior 96-prompt manifest, including the original table hashes.
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { metrics } from "./knowledge-metrics.mjs";

const read = (p) => JSON.parse(readFileSync(p, "utf8"));
const levels = process.argv.includes("--levels");
const notes = process.argv.includes("--notes");
assert(!(levels && notes));
const series = notes ? "notes" : levels ? "levels" : "metrics";
const archive = "docs/evaluation/knowledge-" + series + "-20261229.json";
const ref = read("docs/evaluation/knowledge-fiscal-after-20261229.json");
const paired = ["before1", "after1", "after2", "before2"];
const runs = {
  notes: [...paired, "final", "education", "vital"],
  levels: [...paired, "transport", "pacific", "chemi"],
  metrics: [
    ...paired.map((n) => "metric-" + n),
    "environment",
    "transport",
    "metric-after3",
  ],
}[series];
const archiveArg = process.argv.indexOf("--archive");
const archiveMode = archiveArg !== -1;
const reports = archiveMode ? {} : read(archive);
const marker = (sha) => "[table sha256=" + sha + "]";
const hash = (t) => createHash("sha256").update(t).digest("hex");
const data = [];
for (const name of runs) {
  const report = archiveMode
    ? read(
        process.argv[archiveArg + 1] +
          "/" +
          (series === "metrics" ? "" : series + "-") +
          name +
          ".json",
      )
    : reports[name];
  const fixture = metrics[name];
  const arm = fixture
    ? name
    : name === "metric-after3" || name === "final"
      ? "final"
      : name.includes("before")
        ? "before"
        : "after";
  assert.deepEqual(report.languages, ref.languages);
  assert.equal(report.source, ref.source);
  assert.deepEqual(report.versions, ref.versions);
  assert.deepEqual(
    report.sources,
    fixture ? { sha: fixture.sha, url: fixture.url } : ref.sources,
  );
  for (const [l, lang] of ref.languages.entries()) {
    const k = "locker-" + lang,
      j = report[k],
      r = ref[k];
    for (const attr of [
      "recipe",
      "trainingScale",
      "scale",
      "adapter",
      "mixture",
      "learned",
      "decode",
    ])
      assert.deepEqual(j[attr], r[attr]);
    assert.deepEqual(j.context.training, r.context.training);
    if (levels && !fixture && name !== "before1") {
      for (const attr of ["context", "inputTokens", "tokens"])
        assert.deepEqual(j[attr], reports.before1[k][attr]);
    }
    if (notes) {
      assert.equal(
        j.context.compact.tableVerification === true,
        arm !== "before",
      );
      if (!fixture && name !== "before1") {
        const base = reports.before1[k];
        assert.deepEqual(j.context.evaluation, base.context.evaluation);
        assert.deepEqual(
          j.context.compact.evaluation,
          base.context.compact.evaluation,
        );
        assert.deepEqual(
          j.inputTokens.slice(0, 19),
          base.inputTokens.slice(0, 19),
        );
        if (arm !== "before") {
          for (const i of [19, 20, 21, 22, 23, 28, 29, 30, 31])
            assert(j.inputTokens[i] < base.inputTokens[i]);
        }
      }
    }
    assert(j.peak > 0 && j.jobMs > 0);
    assert.equal(
      j.status,
      j.rows.every((x) => x.passed && (x.kind !== "locality" || x.basePassed))
        ? "passed"
        : "rejected",
    );
    assert.equal(j.rows.length, fixture ? 3 + fixture.probes.length : 32);
    for (const [i, x] of j.rows.entries()) {
      const table = i >= (fixture ? 3 : 19),
        control = i >= 3;
      if (archiveMode && table) {
        const raw = j.prompts[i],
          end = raw.indexOf("</table>") + 8;
        assert(raw.startsWith("<table") && end > 7);
        j.prompts[i] = marker(hash(raw.slice(0, end))) + raw.slice(end);
      }
      if (fixture && table) {
        const [, answer, ...q] = fixture.probes[i - 3];
        assert.equal(j.prompts[i], marker(fixture.sha) + "\n" + q[l]);
        assert.equal(x.expected, answer ?? (l ? "不明" : "Unknown"));
      } else {
        assert.equal(j.prompts[i], r.prompts[i]);
        assert.equal(x.expected, r.rows[i].expected);
      }
      assert.equal(x.kind === "locality", control);
      assert.equal(x.passed, !x.truncated && x.answer.trim() === x.expected);
      assert.equal(
        x.basePassed,
        !x.baseTruncated && x.base.trim() === x.expected,
      );
      assert(
        x.ms >= 0 &&
          j.tokens[i] > 0 &&
          j.inputTokens[i] > 0 &&
          j.inputTokens[i] <= 512,
      );
      const hint = j.context.evaluation[i] ?? "";
      const abstain = hint.startsWith("Ambiguous period:");
      if (fixture && table) {
        const [kind, value] = fixture.probes[i - 3];
        assert.equal(abstain, value === null);
        if (value !== null)
          assert.equal(
            hint,
            (kind === "math" ? "Calculated exactly: " : "Copy exactly: ") +
              value,
          );
      }
      if (abstain) assert(["Unknown", "不明"].includes(x.expected));
      const copy =
        control &&
        !x.passed &&
        x.answer.trim() === j.learned &&
        x.base.trim() !== j.learned;
      if (!fixture && i === 21)
        assert.equal(
          hint,
          series === "metrics" && arm === "before" ? "" : "Copy exactly: 621",
        );
      if (!x.passed) console.log("miss", name, lang, i, x.answer);
      data.push({
        arm,
        name,
        lang,
        i,
        table,
        control,
        abstain,
        ms: x.ms,
        ok: x.passed,
        copy,
        peak: j.peak,
      });
    }
    if (archiveMode) delete j.compact; // already retained as context.compact
  }
  if (archiveMode) {
    delete report.q7; // setup run excluded
    reports[name] = report;
  }
}
if (archiveMode)
  writeFileSync(archive, JSON.stringify(reports, null, 1) + "\n", {
    flag: "wx",
  });
function timing(rows) {
  if (!rows.length) return null;
  const ms = rows.map((x) => x.ms).sort((a, b) => a - b);
  return [
    ms.length,
    Math.round(ms.reduce((a, b) => a + b, 0) / ms.length),
    ms[Math.ceil(0.95 * ms.length) - 1],
  ];
}
for (const arm of new Set(data.map((row) => row.arm))) {
  for (const lang of [...ref.languages, "all"]) {
    const rows = data.filter(
      (x) =>
        x.arm === arm &&
        (x.lang === lang || lang === "all") &&
        (!metrics[arm] || x.table),
    );
    const distinct = new Map();
    for (const x of rows) {
      const key = x.lang + "-" + x.i;
      if (distinct.has(key)) {
        const prev = distinct.get(key);
        assert.equal(x.ok, prev.ok);
        assert.equal(x.copy, prev.copy);
      }
      distinct.set(key, x);
    }
    const unique = [...distinct.values()];
    console.log(
      arm,
      lang,
      JSON.stringify({
        n: unique.length,
        correct: unique.filter((x) => x.ok).length,
        copies: unique.filter((x) => x.copy).length,
        controls: unique.filter((x) => x.control).length,
        abstentions: unique.filter((x) => x.abstain).length,
        all: timing(rows),
        short: timing(rows.filter((x) => !x.table)),
        html: timing(rows.filter((x) => x.table)),
        numeric: timing(rows.filter((x) => x.table && !x.abstain)),
        peak: (Math.max(...rows.map((x) => x.peak)) / 1e9).toFixed(3),
      }),
    );
  }
}
if (notes && !archiveMode) {
  const replay = read("docs/evaluation/knowledge-notes-replay-20261229.json");
  assert.equal(replay.length, 360);
  const seen = new Set();
  for (const [pos, row] of replay.entries()) {
    const { arm, i, run, lang, table, same, ms } = row;
    assert(lang === "ja" && table && same && ms >= 0);
    assert([19, 20, 21, 22, 23, 28, 29, 30, 31].includes(i));
    assert.equal(run, Math.floor(pos / 18));
    assert.equal(arm, (i + run + pos) % 2 === 0 ? "before" : "after");
    const key = [arm, i, run].join("-");
    assert(!seen.has(key));
    seen.add(key);
  }
  for (const arm of ["before", "after"])
    console.log("ja replay", arm, timing(replay.filter((x) => x.arm === arm)));
}
