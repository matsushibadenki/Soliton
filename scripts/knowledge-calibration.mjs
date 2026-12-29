// Real, offline calibration. Only the newly created loopback gateway receives jobs.
import { metricRuns, metrics } from "./knowledge-metrics.mjs";
import { fiscalRuns, fiscalSources } from "./knowledge-fiscal.mjs";
import { periodRuns, periodSources, onsTable } from "./knowledge-periods.mjs";
import { unseenRuns } from "./knowledge-unseen.mjs";
import { signRuns, signSources, publisherTable } from "./knowledge-signs.mjs";
import { measurementRuns, sources } from "./knowledge-measurements.mjs";
import { mixtureRuns } from "./knowledge-mixtures.mjs";
import { unitRuns, auditUnits } from "./knowledge-units.mjs";
import { auditSelection, selectionRuns } from "./knowledge-selection.mjs";
import { comparisons, checkGate } from "./knowledge-splits.mjs";
import assert from "node:assert/strict";
import { spawn, execFile } from "node:child_process";
import { once } from "node:events";
import { cp, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import { promisify } from "node:util";
import { setTimeout as sleep } from "node:timers/promises";

const [model, python, output] = process.argv.slice(2);
assert(
  model && python && output && [model, python, output].every(isAbsolute),
  "Pass absolute paths for the Gemma 2 model, MLX Python and a new JSON output",
);
const capped = process.argv.includes("--check-cap");
const split = process.argv.includes("--compare-splits");
const selection = process.argv.includes("--select-recipes");
const units = process.argv.includes("--compare-units");
const mixtures = process.argv.includes("--compare-mixtures");
const signs = process.argv.includes("--compare-signs");
const periods = process.argv.includes("--ons");
const full = process.argv.includes("--full-table");
const fiscal = process.argv.includes("--fiscal")
  ? process.argv[process.argv.indexOf("--fiscal") + 1]
  : null;
assert(!fiscal || (periods && !full));
const metric = process.argv.includes("--metrics")
  ? process.argv[process.argv.indexOf("--metrics") + 1]
  : null;
assert(!metric || (fiscal && Object.hasOwn(metrics, metric)));
assert(!full || periods);
assert(!periods || (signs && !process.argv.includes("--unseen")));
const ons = periods
  ? onsTable(process.argv[process.argv.indexOf("--ons") + 1])
  : null;
const unseen = process.argv.includes("--unseen");
assert(
  !unseen || signs,
  "--unseen requires --compare-signs and the source HTML",
);
const table = signs
  ? publisherTable(process.argv[process.argv.indexOf("--compare-signs") + 1])
  : null;
const measurements = process.argv.includes("--compare-measurements");
assert(
  [signs, measurements, mixtures, units, selection, split, capped].filter(
    Boolean,
  ).length <= 1,
);
const dir = await mkdtemp(join(tmpdir(), "soliton-calibration-"));
const port = process.env.STUDIO_TEST_PORT || "19387";
const api = "http://127.0.0.1:" + port;
const child = spawn(
  resolve(
    process.env.STUDIO_CALIBRATION_BINARY || "target/debug/studio-server",
  ),
  [],
  {
    env: {
      ...process.env,
      STUDIO_PORT: port,
      STUDIO_STATE_PATH: join(dir, "state.json"),
    },
  },
);
const stop = () => child.kill("SIGINT");
process.once("SIGINT", stop);

const languages = ["en", "ja", "zh"];
const fixture = [
  [
    "Where are N52 parcels collected? Give just the bay number.",
    "Which bay receives the N52 deliveries? Number only.",
    "State the receiving dock for N52 as a number.",
    "An N52 parcel is here. Which numbered bay should I go to? Number only.",
    "Give just the number of days in a week.",
  ],
  [
    "N52の荷物を受け取る場所を番号だけで答えて。",
    "N52の受け取り口は何番ですか。番号のみ。",
    "N52便の搬入先の番号を数字だけで回答してください。",
    "N52便が到着しました。何番の窓口に行けばよいですか。数字のみ。",
    "一週間は何日ですか。数字だけで答えてください。",
  ],
  [
    "领取N52包裹的窗口编号是多少？只回答数字。",
    "N52的收货口是几号？只回答数字。",
    "请仅用数字给出N52的卸货点编号。",
    "我的N52货物到了，该去哪号窗口？只写数字。",
    "一周有几天？只回答数字。",
  ],
];
function summary(e) {
  const rows = e.results;
  const counts = (key) =>
    languages.map(
      (lang) =>
        rows.filter(
          (r, i) => e.draft.evaluation[i].language === lang && r[key]?.passed,
        ).length,
    );
  return {
    status: e.status,
    estimated: e.budget.requiredBytes,
    limit: e.budget.limitBytes,
    peak: e.budget.peakBytes,
    allocatorGB: e.progress?.peakMemoryGb,
    adapter: e.provenance?.adapterSha256,
    tokens: e.provenance?.tokenCounts,
    baseline: counts("baseline"),
    candidate: counts("candidate"),
    locality: rows.filter(
      (r, i) =>
        e.draft.evaluation[i].kind === "locality" && r.candidate?.passed,
    ).length,
    padded: rows.filter((r) => r.candidate?.text.includes("<pad>")).length,
    truncated: rows.filter((r) => r.candidate?.truncated).length,
  };
}
try {
  await Promise.race([
    once(child.stdout, "data"),
    once(child, "exit").then(() => {
      throw Error("Gateway failed");
    }),
  ]);
  const file = join(dir, "report.json");
  await promisify(execFile)(process.execPath, [
    "scripts/knowledge-rubric-real.mjs",
    "--isolated",
    ...(capped ? ["--limit", "3072"] : []),
    "--api",
    api,
    "--python",
    python,
    "--model",
    model,
    "--output",
    file,
  ]);
  const q7 = JSON.parse(await readFile(file, "utf8"));
  const d = q7.draft;
  const session = await fetch(api + "/studio/session", {
    method: "POST",
    headers: { Origin: api },
  });
  const headers = {
    "Content-Type": "application/json",
    "x-studio-token": (await session.json()).token,
  };
  async function lab(data) {
    const res = await fetch(api + "/studio/knowledge", {
      method: data ? "POST" : "GET",
      headers,
      body: JSON.stringify(data),
    });
    assert(res.ok, await res.clone().text());
    return res.json();
  }
  const results = {
    versions: q7.provenance.versions,
    source: q7.provenance.sourceSha256,
    languages,
    q7: summary(q7),
  };
  if (capped) {
    assert.equal(q7.budget.limitBytes, 3072 * 2 ** 20);
    assert(q7.budget.requiredBytes <= q7.budget.limitBytes);
  }
  const domain = {
    ...d,
    name: "N52",
    source: "Fictional N52 dock 83",
    training: fixture.map(([prompt]) => ({ prompt, response: "83" })),
    evaluation: fixture.flatMap((row, index) =>
      row.slice(1).map((prompt, i) => ({
        ...d.evaluation[i],
        prompt,
        language: languages[index],
        expected: i === 3 ? "7" : "83",
        aliases: [],
      })),
    ),
  };
  let reference;
  if (measurements) results.sources = sources;
  if (signs) results.sources = signSources;
  if (periods) results.sources = periodSources;
  if (fiscal) results.sources = fiscalSources;
  if (metric)
    results.sources = { url: metrics[metric].url, sha: metrics[metric].sha };
  const benchmark = metric
    ? (a, b) => metricRuns(a, b, table, ons, fiscal, metric)
    : fiscal
      ? (a, b) => fiscalRuns(a, b, table, ons, fiscal)
      : periods
        ? (a, b) => periodRuns(a, b, table, ons, full)
        : signs
          ? (a, b) => (unseen ? unseenRuns : signRuns)(a, b, table)
          : measurements
            ? measurementRuns
            : mixtures
              ? mixtureRuns
              : units
                ? unitRuns
                : null;
  for (const [name, draft] of benchmark
    ? benchmark(d, domain)
    : selection
      ? selectionRuns(d, domain)
      : split
        ? comparisons(d, domain)
        : [
            ["n52", domain],
            [
              "answer",
              {
                ...d,
                steps: 3,
                training: [
                  { prompt: "Continue.", response: "X" + " X".repeat(448) },
                ],
              },
            ],
            ...[100, 245, 450, 510].map((n) => [
              "prompt" + n,
              {
                ...d,
                steps: 3,
                training: [
                  { prompt: "Question:" + " X".repeat(n), response: "Amber." },
                ],
              },
            ]),
          ]) {
    const { workspace, busy } = await lab();
    assert(!busy && workspace.experiments.some((e) => e.id === q7.id));
    if (capped) {
      const plan = await lab({
        action: "preflight",
        draft,
        revision: workspace.revision,
      });
      assert(
        !plan.blocker &&
          plan.targets.some((t) => t.train.reason === "tokenCheck"),
      );
      assert(plan.budget.requiredBytes > plan.budget.limitBytes);
    }
    const started = Date.now();
    await lab({ action: "run", draft, revision: workspace.revision });
    const deadline = Date.now() + 600000;
    for (;;) {
      assert(Date.now() < deadline, "Calibration timed out");
      await sleep(500);
      const state = await lab();
      if (state.busy) continue;
      const e = state.workspace.experiments[0];
      assert.equal(e.draft.training[0].prompt, draft.training[0].prompt);
      if (benchmark) {
        assert.equal(e.provenance?.sourceSha256, results.source, e.error);
        const report = auditUnits(e);
        results[name] = { ...report, jobMs: Date.now() - started };
        if (periods) {
          results[name].inputTokens = e.provenance.tokenCounts.evaluation;
          results[name].compact = e.provenance.promptContext.compact ?? null;
          if (name === "locker-en" && process.argv.includes("--save-replay"))
            await cp(join(e.directory, "adapter"), output + ".adapter", {
              recursive: true,
              errorOnExist: true,
              force: false,
            });
        }
        if (measurements || signs) {
          results[name].trainingScale =
            e.provenance.lora.trainingScale ?? report.scale;
          results[name].decode = e.provenance.decode ?? "stream";
          results[name].tokens = e.results.map((r) => r.candidate.tokens);
          if (signs)
            results[name].signPrefixes = e.provenance.signPrefixes ?? null;
        }
        if (mixtures || measurements || signs) {
          results[name].mixture = e.provenance.mixture ?? null;
          results[name].prompts = draft.evaluation.map((c) => c.prompt);
        }
        console.log(
          name,
          report.rows.filter((r) => r.passed).length,
          report.peak,
        );
        break;
      }
      if (selection) {
        assert.equal(e.provenance?.sourceSha256, results.source, e.error);
        const report = await auditSelection(name, e, languages);
        if (name === "positive") {
          await lab({ action: "retain", id: e.id });
          assert.equal(
            (await lab()).workspace.experiments[0].status,
            "retained",
          );
        }
        results[name] = { ...report, jobMs: Date.now() - started };

        console.log(
          name,
          report.status,
          report.recipe.layers,
          report.candidate,
          report.locality,
        );
        break;
      }
      if (name === "n52") reference = e;
      if (name.startsWith("gate")) {
        assert.equal(e.provenance?.sourceSha256, results.source, e.error);
        results[name] = await checkGate(name, e, reference);
        console.log(name, results[name].final);
        break;
      }
      if (name === "prompt510") {
        assert.equal(e.status, "failed");
        assert.match(e.error, /512/);
        assert(!e.progress);
      } else if (
        capped &&
        ["answer", "prompt245", "prompt450"].includes(name)
      ) {
        assert.equal(e.status, "failed");
        assert.equal(e.error, "memory");
        assert(e.budget.requiredBytes > e.budget.limitBytes);
        assert(
          !e.progress && e.results.every((r) => !r.baseline && !r.candidate),
        );
      } else {
        assert(e.budget.requiredBytes <= e.budget.limitBytes);
        assert(["passed", "rejected"].includes(e.status), e.error);
        assert.equal(e.provenance.sourceSha256, results.source);
        assert(
          e.results.length === 12 &&
            e.results.every((r) => r.baseline && r.candidate),
        );
      }
      results[name] = summary(e);
      if (split) results[name].jobMs = Date.now() - started;
      console.log(
        name,
        e.status,
        e.budget.peakBytes,
        results[name].candidate,
        results[name].locality,
      );
      break;
    }
  }
  await writeFile(output, JSON.stringify(results, null, 2) + "\n", {
    flag: "wx",
  });
} finally {
  if (child.exitCode === null && child.signalCode === null) {
    const exited = once(child, "exit");
    stop();
    await exited;
  }
  await rm(dir, { recursive: true, force: true });
}
