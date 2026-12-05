"""Qualify authenticated text chat with RWKV-7, Inkling, or a matched MLX profile."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import runpy
import socket
from statistics import median
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError

support = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
gateway, Footprint, Busy = support["gateway"], support["Footprint"], support["Busy"]
HostLoadGuard = support["HostLoadGuard"]
CONTEXT, OUTPUT = 4096, 128
ROUTE = "/v1/chat/completions"
RWKV = "rwkv7-g1m-1.5b"
INKLING = "inkling-2-mini"
NATIVE_PROFILES = {
    "rwkv7": (RWKV, "strata-rwkv7-metal", "RWKV7-G1m 1.5B Q6_K"),
    "inkling": (INKLING, "strata-inkling-metal", "Inkling 2 Mini AD-IQ3_S"),
}
FIXTURES = (
    ("en", "The current room code is {code}. Reply with the number only.",
     "What is the room code? Reply with digits only."),
    ("ja", "現在の部屋の番号は{code}です。番号だけ答えてください。",
     "部屋の番号は何番ですか？数字だけ答えてください。"),
    ("zh", "目前的房间编号是{code}。只回答数字。",
     "房间编号是多少？请只回答数字。"),
)


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def memory_sample(start):
    swap, pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level"],
        text=True,
    ).strip().splitlines()
    pages = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    return {
        "elapsedSeconds": round(time.monotonic() - start, 3),
        "swapUsedMiB": float(re.search(r"used = ([0-9.]+)M", swap)[1]),
        "pressureLevel": int(pressure),
        "load1m": round(os.getloadavg()[0], 2),
        "swapInPages": int(re.search(r"^Swapins:\s+(\d+)\.", pages, re.M)[1]),
        "swapOutPages": int(re.search(r"^Swapouts:\s+(\d+)\.", pages, re.M)[1]),
    }


@contextmanager
def watch_host(samples):
    start = time.monotonic()
    stop = threading.Event()
    errors = []
    samples.append(memory_sample(start))

    def monitor():
        try:
            while not stop.wait(2):
                samples.append(memory_sample(start))
        except Exception as error:
            errors.append(error)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join()
        samples.append(memory_sample(start))
        if errors:
            raise RuntimeError("Host memory sampling failed") from errors[0]


@contextmanager
def track_cpu(pid, enabled):
    if not enabled:
        yield None
        return
    guard = HostLoadGuard()
    try:
        guard.set_owned((os.getpid(), *Footprint(pid).tree()))
        yield guard
    finally:
        guard.stop()


def message(role, content):
    return {"role": role, "content": content}


def payload(model, history, budget=OUTPUT):
    return {"model": model, "messages": history, "max_tokens": budget,
            "temperature": 0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}}


def request(api, body, *, cancel=False, expected_status=200):
    connection = HTTPConnection("127.0.0.1", api.port, timeout=180)
    start, first, usage, done_at, answer = time.monotonic(), None, None, None, ""
    first_generation, finish_reason = None, None
    try:
        connection.request("POST", ROUTE, json.dumps(body), api.headers)
        with connection.getresponse() as response:
            if response.status != expected_status:
                detail = response.read(600).decode("utf-8", errors="replace")
                if (response.status == 503 and any(
                    code in detail for code in ('"server_busy"', '"engine_busy"')
                )) or (
                    response.status == 409 and " inference is busy" in detail
                ):
                    raise Busy(response.status, detail)
                raise RuntimeError((response.status, detail))
            if expected_status != 200:
                return json.load(response)
            for line in response:
                if done_at is not None or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    # Preserve response timing at [DONE] and drain the HTTP
                    # body so the gateway can release its inference slot.
                    done_at = time.monotonic()
                    continue
                frame = json.loads(data)
                assert "error" not in frame, frame
                usage = frame.get("usage") or usage
                for choice in frame.get("choices") or ():
                    delta = choice.get("delta", {})
                    content = delta.get("content")
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if content or delta.get("reasoning_content"):
                        first_generation = first_generation or time.monotonic()
                        if cancel:
                            phase = "content" if content else "reasoning_content"
                            connection.sock.shutdown(socket.SHUT_RDWR)
                            return {"cancelledOn": phase, "firstGenerationMs": round(
                                (first_generation - start) * 1000, 2)}
                    if content:
                        first = first or time.monotonic()
                        answer += content
    finally:
        connection.close()
    assert not cancel and done_at is not None and usage, (answer, usage, done_at)
    answer = answer.strip()
    return {"answer": answer, "usage": usage, "finishReason": finish_reason,
            "firstGenerationMs": round((first_generation - start) * 1000, 2) if first_generation else None,
            "firstContentMs": round((first - start) * 1000, 2) if first and answer else None,
            "completionMs": round((done_at - start) * 1000, 2)}


def cancelled(api):
    started = time.monotonic()
    while time.monotonic() - started < 15:
        rows = api.api("/studio/state")["requests"]
        if rows and rows[0]["status"] == "cancelled":
            return round((time.monotonic() - started) * 1000, 2)
        time.sleep(0.05)
    raise TimeoutError("Gateway did not record cancellation")


def conversation(api, model, index, rows, *, fixed_history, recovering=False, reference=None):
    language, setup, recall = FIXTURES[index % len(FIXTURES)]
    code = str(7300 + index % 100)
    notes = "Reference notes:" + " sample" * 3820 + "\n"
    if model == INKLING:
        prompts = (notes + setup.format(code=code), recall, recall)
    else:
        prompts = (setup.format(code=code), notes + recall, recall)
    history = []
    for turn, question in enumerate(prompts):
        history.append(message("user", question))
        body = payload(model, history)
        recovering_turn = recovering and turn == 0
        preview, preview_retries = None, []
        if model in (RWKV, INKLING):
            # Preview is read-only. [DONE] and cancellation accounting can
            # precede the release of the preceding request's slot.
            preview, _, preview_retries = retry_busy(lambda: preview_input(api, body), True)
        reply = completion(api, body, recovering=recovering_turn)
        count = reply["usage"]["prompt_tokens"]
        correct = re.findall(r"\d+", reply["answer"]) == [code]
        history_hash = sha256(json.dumps(history, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if reference:
            baseline = reference[turn]
            assert baseline["historySha256"] == history_hash, (index, turn + 1, baseline)
            assert baseline["usage"]["prompt_tokens"] == count, (index, turn + 1, baseline, count)
        rows.append({"conversation": index, "language": language, "turn": turn + 1,
                     "expected": code, "correct": correct, "historySha256": history_hash,
                     "preview": preview, **reply})
        if preview_retries:
            rows[-1]["previewBusyRetries"] = preview_retries
        if not fixed_history and model != INKLING:
            assert correct, rows[-1]
        if turn or model == INKLING:
            assert 3800 <= count <= CONTEXT - OUTPUT, rows[-1]
        if preview is not None:
            assert preview["fits"] and preview["inputTokens"] == count, rows[-1]
        content = reply["answer"]
        if reference:
            content = reference[turn]["answer"]
        elif fixed_history:
            content = code
        history.append(message("assistant", content))
    return history


def preview_input(api, body):
    try:
        return api.api(ROUTE + "/input_tokens", body)
    except RuntimeError as error:
        cause = error.__cause__
        if isinstance(cause, HTTPError) and cause.code == 409 and " inference is busy" in str(error):
            raise Busy(cause.code, str(error)) from error
        raise


def retry_busy(operation, allow_retry):
    start, retries = time.monotonic(), []
    while True:
        try:
            attempt = time.monotonic()
            return operation(), (attempt - start) * 1000, retries
        except Busy as error:
            elapsed = time.monotonic() - start
            if not allow_retry or elapsed >= 1:
                raise
            retries.append({"status": error.args[0], "elapsedMs": round(elapsed * 1000, 2)})
            time.sleep(0.05)


def completion(api, body, *, recovering):
    reply, delay, retries = retry_busy(lambda: request(api, body), recovering)
    if recovering:
        for key in ("firstGenerationMs", "firstContentMs", "completionMs"):
            if reply[key] is not None:
                reply[key] = round(reply[key] + delay, 2)
        reply["busyBeforeRecovery"] = retries
    return reply


def settings_for(args, directory):
    shared = {"mock": False, "temperature": 0, "maxTokens": OUTPUT, "language": "en",
              "strataRoot": str(directory / "app-data/Strata-metal-v2"),
              "python": "python3", "config": ""}
    if args.mlx_profile:
        profile = json.loads(args.mlx_profile.read_text())
        mlx = profile["vllm"]
        assert (mlx["backend"], mlx["context"], mlx["kvCacheMiB"],
                mlx["allocatorCacheMiB"]) == ("mlx_lm", CONTEXT, 1536, 512)
        return {**shared, "engine": "vllmApple", "vllm": mlx}, "default_model"
    model, backend, name = NATIVE_PROFILES[args.profile]
    config = directory / f"strata-{args.profile}.json"
    config.write_text(json.dumps({
        "backend": backend, "model_name": name,
        "exe": str(args.runtime.absolute()), "model": str(args.model.resolve()), "args": [],
    }))
    return {**shared, "engine": "strata", "config": str(config)}, model


def verify_worker(api, state, profile, runtime, expected):
    active = state["memoryTuning"]["active"]
    release = active["runtimeRelease"]
    assert active["context"] == CONTEXT and not active["inklingVision"], active
    assert expected is None or release == expected, (expected, release)
    assert any(row["setup"] == profile and row["running"] and row["context"] == CONTEXT
               and row.get("version") == f"llama.cpp {release}"
               for row in state["engineCapabilities"]), state["engineCapabilities"]
    pid = subprocess.check_output(
        ["/usr/bin/pgrep", "-P", str(api.pid), "-x", "llama-server"], text=True
    ).strip()
    listing = subprocess.check_output(
        ["/usr/sbin/lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], text=True
    )
    assert any(Path(line[1:]).samefile(runtime.resolve().parent)
               for line in listing.splitlines() if line.startswith("n")), listing
    return release


def inkling_boundary(api, model, history, counted_input):
    # A short reply can use a different rendered prompt than an output budget
    # above 128. Build the exact-fit case using the original template's count.
    route = ROUTE + "/input_tokens"
    target = CONTEXT - OUTPUT
    plain = api.api(route, payload(model, history, OUTPUT + 1))["inputTokens"]
    prefix = counted_input - plain
    assert 0 <= prefix < OUTPUT, (counted_input, plain)

    def fit_plain(target):
        messages = [row.copy() for row in history]
        for _ in range(6):
            count = api.api(route, payload(model, messages, OUTPUT + 1))["inputTokens"]
            if count == target:
                return payload(model, messages)
            assert count < target, (count, target)
            lead = "Reference notes:"
            assert messages[0]["content"].startswith(lead)
            messages[0]["content"] = messages[0]["content"].replace(
                lead, lead + " sample" * (target - count), 1
            )
        raise AssertionError("Could not construct the Inkling context boundary")

    original = fit_plain(target)
    assert api.api(route, original)["inputTokens"] == target
    reply = request(api, original)
    assert reply["usage"]["prompt_tokens"] == target
    over = request(api, {**original, "max_tokens": OUTPUT + 1}, expected_status=422)
    assert over["error"]["code"] == "context_length_exceeded", over
    result = {"inputTokens": target, "reservedOutput": OUTPUT, "answer": reply["answer"],
              "overflowStatus": 422}
    if prefix:
        prefilled = fit_plain(target - prefix)
        assert api.api(route, prefilled)["inputTokens"] == target
        visible = request(api, prefilled)
        assert visible["usage"]["prompt_tokens"] == target
        result["prefilledAnswer"] = visible["answer"]
        result["addedPrefixTokens"] = prefix
    return result


def snapshot(report, path):
    scratch = path.with_suffix(path.suffix + ".tmp")
    scratch.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    scratch.replace(path)


def run(args):
    executable = args.app.resolve() / "Contents/MacOS/soliton"
    platform = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True,
    ).splitlines()
    assert platform == ["Apple M4", str(32 * 1024**3)], platform
    report = {"result": "running", "host": platform[0], "memoryGiB": 32,
              "appSha256": digest(executable), "context": CONTEXT,
              "parallel": 1, "reservation": OUTPUT, "requestedSeconds": args.seconds,
              "minimumConversations": args.conversations, "completed": [],
              "historyMode": "replay" if args.replay else "fixed" if args.seconds == 0 else "live",
              "cancellations": [], "hostSamples": []}
    try:
        with tempfile.TemporaryDirectory(prefix="soliton-dmg-chat-") as directory:
            folder = Path(directory)
            settings, model = settings_for(args, folder)
            report["model"] = model
            report["identity"] = (
                {"qualificationSha256": digest(Path(settings["vllm"]["evidence"]))}
                if args.mlx_profile else
                {"modelSha256": digest(args.model),
                 "runtimeSha256": digest(args.runtime),
                 "serverLibrarySha256": digest(args.runtime.resolve().parent / "libllama-server-impl.dylib")}
            )
            replay = None
            if args.replay:
                reference = json.loads(args.replay.read_text())
                assert reference["model"] == model and reference["context"] == CONTEXT
                assert reference["identity"]["modelSha256"] == report["identity"]["modelSha256"]
                for key in ("appSha256", "reservation", "parallel"):
                    assert reference[key] == report[key], key
                replay = {
                    index: [row for row in reference["completed"] if row["conversation"] == index]
                    for index in range(1, args.conversations + 1)
                }
                assert all(len(rows) == 3 for rows in replay.values()), "Incomplete reference histories"
                report["replayOfRuntime"] = reference["runtimeRelease"]
            with watch_host(report["hostSamples"]):
                with gateway(executable, settings, folder, app_data=folder / "app-data") as api:
                    report["anonymousStatus"] = 401
                    report["startupMs"] = api.start(timeout=300)
                    state = api.api("/studio/state")
                    report["backend"] = state["backend"]
                    if not args.mlx_profile:
                        report["runtimeRelease"] = verify_worker(
                            api, state, args.profile, args.runtime, args.expected_release
                        )
                        report["verifiedWorkerDirectory"] = True
                    with Footprint(api.pid) as memory, track_cpu(api.pid, args.measure_cpu) as cpu:
                        report["warmup"] = []
                        conversation(api, model, 0, report["warmup"], fixed_history=args.seconds == 0,
                                     reference=reference["warmup"] if replay else None)
                        if cpu:
                            report["cpuByConversation"] = []
                        start = time.monotonic()
                        index = 0
                        recovery = None
                        print(model, report.get("runtimeRelease", "mlx"), "ready", flush=True)
                        snapshot(report, args.output)
                        report["conversationSamples"] = []
                        while (index < args.conversations
                               or time.monotonic() - start < args.seconds or recovery is not None):
                            host_start = len(report["hostSamples"])
                            mark = cpu.mark() if cpu else None
                            history = conversation(api, model, index + 1, report["completed"],
                                                   fixed_history=args.seconds == 0,
                                                   recovering=recovery is not None,
                                                   reference=replay.get(index + 1) if replay else None)
                            if cpu:
                                report["cpuByConversation"].append(
                                    {"conversation": index + 1, **cpu.interval(mark, cpu.mark())}
                                )
                            if recovery is not None:
                                recovery["completedRecoveryConversation"] = index + 1
                                recovery["recoveredWithExpectedCode"] = all(
                                    row["correct"] for row in report["completed"][-3:]
                                )
                                recovery = None
                            # A fixed-length replay ends with a complete recovery pair.
                            if index % 4 == 0 and (index + 1 < args.conversations or args.seconds):
                                cancel_body = payload(model, history + [message(
                                    "user", "Count upwards from 1 and separate the numbers with commas.")])
                                reply = request(api, cancel_body, cancel=True)
                                reply["recordedMs"] = cancelled(api)
                                recovery = {"afterConversation": index + 1, **reply}
                                report["cancellations"].append(recovery)
                            index += 1
                            report["elapsedSeconds"] = round(time.monotonic() - start, 3)
                            report["peakPhysicalMiB"] = round(memory.peak / 1024**2, 2)
                            report["peakSummedRssMiB"] = round(memory.peak_rss / 1024**2, 2)
                            report["conversationSamples"].append({
                                "conversation": index,
                                "elapsedSeconds": report["elapsedSeconds"],
                                "firstHostSample": host_start,
                                "hostSampleCount": len(report["hostSamples"]),
                                "peakPhysicalMiB": report["peakPhysicalMiB"],
                                "peakSummedRssMiB": report["peakSummedRssMiB"],
                            })
                            print(model, report["elapsedSeconds"], index,
                                  len(report["cancellations"]), flush=True)
                            snapshot(report, args.output)
                        last_count = report["completed"][-1]["usage"]["prompt_tokens"]
                        if model == INKLING:
                            report["boundary"] = inkling_boundary(api, model, history[:-1], last_count)
                        else:
                            boundary = payload(model, history[:-1], CONTEXT - last_count)
                            exact = request(api, boundary)
                            assert exact["usage"]["prompt_tokens"] == last_count
                            over = request(api, {**boundary, "max_tokens": CONTEXT - last_count + 1},
                                           expected_status=422)
                            assert over["error"]["code"] == "context_length_exceeded", over
                            report["boundary"] = {"inputTokens": last_count,
                                                  "reservedOutput": CONTEXT - last_count,
                                                  "answer": exact["answer"],
                                                  "overflowStatus": 422}
                        report["peakPhysicalMiB"] = round(memory.peak / 1024**2, 2)
                        report["peakSummedRssMiB"] = round(memory.peak_rss / 1024**2, 2)
                        report["physicalSamples"] = memory.samples
                    api.action("stop")
                    report["ownedStop"] = api.api("/studio/state")["status"] == "offline"
                    assert report["ownedStop"]
        long = [row for row in report["completed"] if row["usage"]["prompt_tokens"] >= 3800]
        first_content = [row["firstContentMs"] for row in long if row["firstContentMs"] is not None]
        report["medianNearLimitFirstContentMs"] = median(first_content) if first_content else None
        report["medianNearLimitCompletionMs"] = median(row["completionMs"] for row in long)
        report["qualityFailures"] = sum(not row["correct"] for row in report["completed"])
        report["result"] = "passed" if not report["qualityFailures"] and all(
            row.get("recoveredWithExpectedCode") for row in report["cancellations"]
        ) else "failed"
    except BaseException as error:
        report.update(result="failed", failure=f"{type(error).__name__}: {error}")
        raise
    finally:
        snapshot(report, args.output)
    return report["result"] == "passed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mlx-profile", type=Path)
    parser.add_argument("--profile", choices=NATIVE_PROFILES, default="rwkv7")
    parser.add_argument("--expected-release", choices=["b12600", "b12602"])
    parser.add_argument("--replay", type=Path, help="Repeat the same histories from an earlier native run")
    parser.add_argument("--seconds", type=int, default=1800,
                        help="Use 0 for a fixed-history comparison with the requested conversation count")
    parser.add_argument("--conversations", type=int, default=6)
    parser.add_argument("--measure-cpu", action="store_true", help="Sample background CPU for each conversation")
    args = parser.parse_args()
    if args.output.exists() or args.seconds < 0 or args.conversations < 3:
        parser.error("Use a new output file, nonnegative duration and at least three conversations")
    if (args.mlx_profile and (args.runtime or args.model)) or (
        not args.mlx_profile and not (args.runtime and args.model)
    ):
        parser.error("Use either an MLX profile or a native GGUF runtime and model")
    if args.mlx_profile and args.expected_release:
        parser.error("A llama.cpp release applies only to a native GGUF profile")
    if args.replay and (args.mlx_profile or args.seconds):
        parser.error("A replay uses a native GGUF profile and --seconds 0")
    if not run(args):
        raise SystemExit(1)
