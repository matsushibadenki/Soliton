"""Compare frozen 0.1.18 and working readers on the same documents, alternating order."""

import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numeric_evidence

ROOT = Path(__file__).resolve().parent
BASE = "bd80ce1"


def measure(baseline, old_dir, scratch):
    rows = []
    for file in ("report_cases.json", "report_holdout.json"):
        for language, cases in json.loads((ROOT / file).read_text()).items():
            for i, (kind, unit, doc, query, expected) in enumerate(cases):
                path = scratch / "report.txt"
                path.write_bytes(doc.encode())
                row = dict(
                    suite=file,
                    language=language,
                    index=i,
                    category=kind,
                    expected=expected,
                )
                for index in (0, 1, 1, 0):
                    name, folder, reader = (
                        ("baseline", old_dir, baseline),
                        ("candidate", ROOT, numeric_evidence),
                    )[index]
                    record = row.setdefault(name, {"warm_ms": [], "cli_ms": []})
                    for _ in range(15):
                        start = time.perf_counter_ns()
                        hit = reader.read_number(doc, query, unit)
                        record["warm_ms"].append((time.perf_counter_ns() - start) / 1e6)
                    start = time.perf_counter_ns()
                    output = subprocess.check_output(
                        [
                            sys.executable,
                            "-S",
                            folder / "run.py",
                            "read-number",
                            path,
                            "--question",
                            query,
                            "--unit",
                            unit,
                        ]
                    )
                    record["cli_ms"].append((time.perf_counter_ns() - start) / 1e6)
                    result = json.loads(output)
                    if hit:
                        assert doc[hit.start : hit.end] == hit.value
                    assert result == (vars(hit) if hit else None)
                    record["value"] = hit.value if hit else None
                for key in ("baseline", "candidate"):
                    r = row[key]
                    r["outcome"] = (
                        "abstain"
                        if r["value"] is None
                        else "correct"
                        if r["value"] == expected
                        else "wrong"
                    )
                    for k in ("warm_ms", "cli_ms"):
                        r[k] = round(statistics.median(r[k]), 4)
                rows.append(row)
    return rows


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp)
        for file in ("run.py", "numeric_evidence.py"):
            (old / file).write_bytes(
                subprocess.check_output(
                    ["git", "show", f"{BASE}:Photon-apple/{file}"], cwd=ROOT
                )
            )
        spec = importlib.util.spec_from_file_location(
            "old_reader", old / "numeric_evidence.py"
        )
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        rows = measure(baseline, old, old)
    result = dict(
        hardware=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        python=platform.python_version(),
        baseline=BASE,
        candidate_sha256=hashlib.sha256(
            (ROOT / "numeric_evidence.py").read_bytes()
        ).hexdigest(),
        rows=rows,
    )
    Path(sys.argv[1]).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
