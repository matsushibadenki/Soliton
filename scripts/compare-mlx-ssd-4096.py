"""Compare qualified MLX-LM controllers that differ only in SSD persistence."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import secrets
import statistics
import time

from host_load_guard import HostLoadGuard


ORDER = ("off", "on", "on", "off")
ROUTE = "/studio/chat"
# Rust store entries add a fixed header before the safetensors payload.
STORE_HEADER_BYTES = 4104


def cache_files(store):
    files = {}
    for path in store.glob("*.cache"):
        stat = path.stat()
        files[path.name] = (stat.st_mtime_ns, stat.st_size)
    return files


def validate_evidence(path):
    payload = path.read_bytes()
    report = json.loads(payload)
    binding = report["architecture_evidence"]
    if (not report["passed"] or report["backend_versions"]["mlx_lm"] != "0.32.2"
            or binding["context_tokens"] != 4096 or binding["concurrency"] != 1):
        raise ValueError("Both controllers need passing 4,096-token qualification evidence")
    return binding["identity"], sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("state", "off-controller", "off-evidence", "on-controller",
                  "on-evidence", "server", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    arms = ("off", "on")
    controllers = {arm: getattr(args, arm + "_controller").resolve(strict=True) for arm in arms}
    certificates = {arm: getattr(args, arm + "_evidence").resolve(strict=True) for arm in arms}
    identities, digests = {}, {}
    for arm, path in certificates.items():
        identities[arm], digests[arm] = validate_evidence(path)
    if controllers["off"] == controllers["on"] or {
        key for key in identities["off"] if identities["off"][key] != identities["on"][key]
    } != {"runtime_sha256"}:
        parser.error("Use distinct controllers with the same certified hardware, model and environment")
    on_store = controllers["on"] / "cache" / "store"
    settings = json.loads(args.state.read_text())["settings"]
    profile = settings["vllm"]
    if (settings["engine"], profile["backend"], profile["context"],
            profile["kvCacheMiB"], profile["allocatorCacheMiB"]) != (
                "vllmApple", "mlx_lm", 4096, 1536, 512,
            ):
        parser.error("Use the matched 4,096-token MLX profile")
    helpers = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
    args.output.mkdir(mode=0o700)
    rows = []
    nonce = secrets.token_hex(6)
    parameters = {key: profile[key] for key in (
        "backend", "context", "kvCacheMiB", "allocatorCacheMiB", "mpsFallback"
    )}
    report = dict(result="running", order=ORDER, profile=parameters,
                  model=Path(profile["model"]).name,
                  writeMeasurement=(
                      "Committed file lengths are measured. Staging payload bytes are derived "
                      "from successful saves. Direct restore creates no payload file. Device writes and "
                      "any discarded staging writes are outside the measurement."
                  ),
                  evidenceSha256=digests, rows=rows)

    def save():
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")

    guard = HostLoadGuard()
    try:
        for index, arm in enumerate(ORDER):
            pair = index // 2
            folder = args.output / f"{index}-{arm}"
            folder.mkdir(mode=0o700)
            profile.update(root=str(controllers[arm]), evidence=str(certificates[arm]))
            with helpers["gateway"](args.server.resolve(), settings, folder) as api:
                footprint = helpers["Footprint"](api.pid)

                def measure(scenario, query, expected, fresh=True, since=None):
                    if fresh:
                        api.action("newConversation")
                    memory = helpers["detect_memory"]()
                    assert memory.available_bytes >= 4 * 1024**3 and memory.pressure.value != "critical"
                    guard.wait_quiet(limit=20, timeout=60)
                    previous = cache_files(on_store)
                    cpu_before = guard.mark()
                    result = api.inference([query], route=ROUTE, since=since)
                    cpu = guard.interval(cpu_before, guard.mark())
                    deadline = time.monotonic() + 5
                    while api.api("/studio/state")["document"]["generating"]:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Gateway did not finish the conversation turn")
                        time.sleep(0.05)
                    current = cache_files(on_store)
                    changed = {name: info for name, info in current.items() if previous.get(name) != info}
                    row = dict(result, arm=arm, pair=pair, scenario=scenario,
                               committedFiles=len(changed),
                               committedFileBytes=sum(info[1] for info in changed.values()),
                               stagingPayloadBytes=sum(
                                   info[1] - STORE_HEADER_BYTES for info in changed.values()
                               ),
                               backgroundCpu=cpu, availableBytesBefore=memory.available_bytes)
                    rows.append(row)
                    save()
                    assert result["answer"].strip() == expected, row
                    usage = result["usage"]
                    cached = usage["prompt_tokens_details"]["cached_tokens"]
                    if arm == "off":
                        assert not changed, row
                    if scenario == "cold":
                        assert cached == 0 and len(changed) == (arm == "on"), row
                    if scenario == "restart":
                        assert cached == (usage["prompt_tokens"] - 1 if arm == "on" else 0), row
                        assert not changed, row
                    if scenario == "followUp":
                        assert cached > 0 and not changed, row
                    return row

                def ready():
                    ms = api.start()
                    guard.set_owned((os.getpid(), *footprint.tree()))
                    return ms

                ready()
                prompt = {"role": "user", "content": f"Notebook {nonce}-{pair}. "
                          + "The manifest has been checked. " * 660
                          + "The handoff code is 42. Reply with only the two digits of the handoff code."}
                cold = measure("cold", prompt, "42")
                assert 3968 <= cold["usage"]["prompt_tokens"] <= 4080, cold
                for _ in range(3):
                    measure("warm", prompt, "42")
                measure("followUp", {"role": "user", "content":
                        "Replace the old handoff code with 73. Reply with only the new digits."},
                        "73", fresh=False)
                guard.set_owned((os.getpid(),))
                api.action("stop")
                restart_started = time.monotonic()
                readiness_ms = ready()
                restart = measure("restart", prompt, "42", since=restart_started)
                restart["readinessMs"] = readiness_ms
                guard.set_owned((os.getpid(),))
                api.action("stop")
            print(f"Completed arm {index + 1}/{len(ORDER)} ({arm})", flush=True)
        for pair in range(len(ORDER) // 2):
            off = [r for r in rows if r["pair"] == pair and r["arm"] == "off"]
            on = [r for r in rows if r["pair"] == pair and r["arm"] == "on"]
            for a, b in zip(off, on, strict=True):
                assert (a["scenario"], a["answer"]) == (b["scenario"], b["answer"])
                for key in ("prompt_tokens", "completion_tokens"):
                    assert a["usage"][key] == b["usage"][key], (a, b)
        report["summary"] = {
            arm: {
                scenario: {
                    "samples": len(selected),
                    **{metric: statistics.median(row[metric] for row in selected)
                       for metric in ("firstMs", "completionMs")},
                    **({
                        metric: statistics.median(row[metric] for row in selected)
                        for metric in ("readinessMs", "startToFirstMs", "startToCompletedMs")
                    } if scenario == "restart" else {}),
                    "peakPhysicalBytes": max(row["peakPhysicalBytes"] for row in selected),
                    "committedFileBytes": sum(row["committedFileBytes"] for row in selected),
                    "stagingPayloadBytes": sum(row["stagingPayloadBytes"] for row in selected),
                    "highCpuWindows": sum(
                        row["backgroundCpu"]["averageBusyPercent"] > 50
                        or row["backgroundCpu"]["sustainedHighSeconds"] >= 1
                        for row in selected
                    ),
                }
                for scenario in ("cold", "warm", "followUp", "restart")
                if (selected := [r for r in rows if r["arm"] == arm and r["scenario"] == scenario])
            }
            for arm in arms
        }
        report["result"] = "passed"
    except Exception as error:
        report.update(result="failed", error=str(error))
        raise
    finally:
        guard.stop()
        save()


if __name__ == "__main__":
    main()
