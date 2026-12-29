// Compare the Rust selector alone, including tables outside the old token budget.
// Build studio-core in release mode first. Pass the original page directory and
// the path of target/release/deps/libroxmltree-*.rlib to this script.
import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import assert from "node:assert/strict";
import { metrics, originalTable } from "./knowledge-metrics.mjs";

const [dir, library, mode] = process.argv.slice(2);
const notes = mode === "--notes";
assert(dir && library && process.argv.length === (notes ? 5 : 4));
const cases = [];
const keys = ["transport", "environment", "pacific", "chemi"];
if (notes) keys.push("education", "vital");
for (const key of keys) {
  const table = originalTable(dir, key);
  for (const [kind, answer, ...questions] of metrics[key].probes) {
    const expected =
      answer === null
        ? "unknown"
        : (kind === "math" ? "math " : "copy ") + answer;
    for (const q of questions)
      cases.push({ key, prompt: table + "\n" + q, expected });
  }
}
// Keep these separate from the publisher results.
for (const [first, second, expected] of [
  ["MW", "mW", "unknown"],
  ["", "", "unknown"],
  ["—", "—", "unknown"],
  ["MW", "MW", "math 18"],
]) {
  const t =
    "<table><tr><th>Item</th><th>Unit</th><th>CY2032</th></tr>" +
    "<tr><th>North</th><td>" +
    first +
    "</td><td>12</td></tr>" +
    "<tr><th>South</th><td>" +
    second +
    "</td><td>6</td></tr></table>";
  for (const q of [
    "Sum of North and South for CY2032.",
    "2032暦年のNorthとSouthの合計。",
    "计算2032自然年North与South之和。",
  ])
    cases.push({ key: "synthetic", prompt: t + "\n" + q, expected });
}
const harness = String.raw`
mod knowledge {pub const TABLE_BYTES:usize = 32 * 1024;}
mod verbatim;
use std::io::{self,Read};
fn main() {
    let mut buf=String::new();
    io::stdin().read_to_string(&mut buf).unwrap();
    for q in buf.split_terminator('\0') {
        use verbatim::Decision::*;
        let start = std::time::Instant::now();
        let decision = verbatim::table_decision(std::hint::black_box(q));
        print!("{} ",start.elapsed().as_nanos());
        match decision {
            Some(Literal(e))=>println!("copy {}",e.value),
            Some(Computed(e))=>println!("math {}",e.value),
            Some(Ambiguous)=>println!("unknown"),
            None=>println!("unsupported"),
        }
    }
}
`;
const revisions = notes ? ["6333c5f4", "3d37df85"] : ["ba448ec5", "a53c884d"];
for (const revision of revisions) {
  const usesNotes = notes && revision === revisions[1];
  const temp = mkdtempSync(join(tmpdir(), "soliton-tables-"));
  try {
    mkdirSync(join(temp, "verbatim"));
    for (const file of [
      "verbatim.rs",
      "verbatim/arithmetic.rs",
      "verbatim/grouped.rs",
      "verbatim/period.rs",
      ...(usesNotes ? ["verbatim/notes.rs"] : []),
    ]) {
      const object =
        revision + ":crates/studio-core/src/knowledge/prompts/" + file;
      writeFileSync(join(temp, file), execFileSync("git", ["show", object]));
    }
    writeFileSync(
      join(temp, "main.rs"),
      usesNotes ? harness.replace("32 * 1024", "64 * 1024") : harness,
    );
    const lib = resolve(library);
    execFileSync(
      "rustc",
      [
        "--edition=2021",
        "-O",
        "-Clto=thin",
        "-Adead_code",
        "-L",
        "dependency=" + dirname(lib),
        "--extern",
        "roxmltree=" + lib,
        "main.rs",
        "-o",
        "audit",
      ],
      { cwd: temp },
    );
    const repetitions = 20;
    const out = execFileSync(join(temp, "audit"), [], {
      input: cases
        .map((x) => x.prompt + "\0")
        .join("")
        .repeat(repetitions),
      encoding: "utf8",
    })
      .trimEnd()
      .split("\n");
    assert.equal(out.length, cases.length * repetitions);
    for (const name of new Set(cases.map((c) => c.key))) {
      let ok = 0,
        unsupported = 0,
        wrong = 0;
      const times = [];
      out.forEach((line, i) => {
        const { key, expected } = cases[i % cases.length];
        if (key !== name) return;
        const split = line.indexOf(" ");
        const decision = line.slice(split + 1);
        times.push(Number(line.slice(0, split)));
        if (i >= cases.length) {
          assert.equal(decision, out[i % cases.length].replace(/^\d+ /, ""));
          return;
        }
        if (decision === expected) ok++;
        else if (decision === "unsupported") unsupported++;
        else wrong++;
      });
      times.sort((a, b) => a - b);
      const p95us = Math.round(
        times[Math.ceil(times.length * 0.95) - 1] / 1000,
      );
      console.log(revision, name, { ok, unsupported, wrong, p95us });
      if (revision === revisions[1]) assert.equal(unsupported + wrong, 0);
    }
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}
