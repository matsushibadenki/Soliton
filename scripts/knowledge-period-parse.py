"""Measure the Rust selector in isolation on the unarchived period reports."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HARNESS = r"""
mod verbatim;
use std::{io::{self, Read}, time::Instant, hint::black_box};
fn main() {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap();
    for q in buf.split_terminator('\0') {
        let t = Instant::now();
        if q.starts_with("<table") {
            let _ = black_box(verbatim::html_copy(black_box(q)));
        } else {
            let _ = black_box(verbatim::column_copy(black_box(q)));
        }
        println!("{}", t.elapsed().as_nanos());
    }
}
"""


def run(folder, version, arm, reports, lib):
    src = "crates/studio-core/src/knowledge/prompts/"
    (folder / "verbatim").mkdir()
    files = ["verbatim.rs"]
    if arm == "after":
        files.append("verbatim/period.rs")
    for name in files:
        (folder / name).write_bytes(subprocess.check_output(["git", "show", version + ":" + src + name]))
    main = folder / "main.rs"
    main.write_text(HARNESS)
    binary = folder / "parse"
    subprocess.run(["rustc", "--edition=2021", "-O", "-L", "dependency=" + str(lib.parent),
                    "--extern", "roxmltree=" + str(lib), str(main), "-o", str(binary)], check=True)
    data = json.loads((reports / f"period-{arm}.json").read_text())
    for lang in ["en", "ja", "zh"]:
        prompts = data["locker-" + lang]["prompts"][3:]
        for html in [True, False]:
            queries = [q for q in prompts if q.startswith("<table") == html] * 100
            assert len(queries) == (1100 if html else 1600)
            payload = ("\0".join(queries) + "\0").encode()
            ns = sorted(map(int, subprocess.check_output([str(binary)], input=payload).splitlines()))
            print(arm, lang, "html" if html else "fields", len(ns), "P95 us", ns[len(ns)*95//100-1]/1000)


if __name__ == "__main__":
    for revision, side in [("8322eb95", "before"), ("c6191ec1", "after")]:
        with tempfile.TemporaryDirectory() as base:
            run(Path(base), revision, side, Path(sys.argv[1]), Path(sys.argv[2]))
