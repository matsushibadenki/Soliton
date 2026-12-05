"""Run a sustained, authenticated text-chat workload against a DMG-installed Soliton."""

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

support = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
gateway, Footprint, Busy = support["gateway"], support["Footprint"], support["Busy"]
HostLoadGuard = support["HostLoadGuard"]
CONTEXT, OUTPUT = 4096, 128
ROUTE = "/v1/chat/completions"
RWKV = "rwkv7-g1m-1.5b"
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
    start, first, usage, done, answer = time.monotonic(), None, None, False, ""
    try:
        connection.request("POST", ROUTE, json.dumps(body), api.headers)
        with connection.getresponse() as response:
            if response.status != expected_status:
                detail = response.read(600).decode("utf-8", errors="replace")
                if response.status == 503 and any(
                    code in detail for code in ('"server_busy"', '"engine_busy"')
                ):
                    raise Busy(response.status, detail)
                raise RuntimeError((response.status, detail))
            if expected_status != 200:
                return json.load(response)
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                frame = json.loads(data)
                assert "error" not in frame, frame
                usage = frame.get("usage") or usage
                for choice in frame.get("choices") or ():
                    content = choice.get("delta", {}).get("content")
                    if content:
                        first = first or time.monotonic()
                        answer += content
                if cancel and first is not None:
                    connection.sock.shutdown(socket.SHUT_RDWR)
                    break
    finally:
        connection.close()
    assert first is not None and (cancel or (done and usage)), (answer, usage, done)
    return {"answer": answer.strip(), "usage": usage,
            "firstContentMs": round((first - start) * 1000, 2),
            "completionMs": round((time.monotonic() - start) * 1000, 2)}


def cancelled(api):
    started = time.monotonic()
    while time.monotonic() - started < 15:
        rows = api.api("/studio/state")["requests"]
        if rows and rows[0]["status"] == "cancelled":
            return round((time.monotonic() - started) * 1000, 2)
        time.sleep(0.05)
    raise TimeoutError("Gateway did not record cancellation")


def conversation(api, model, index, rows, *, fixed_history, recovering=False):
    language, setup, recall = FIXTURES[index % len(FIXTURES)]
    code = str(7300 + index % 100)
    history = [message("user", setup.format(code=code))]
    padded = "Reference notes:" + " sample" * 3820 + "\n" + recall
    for turn, question in enumerate((None, padded, recall)):
        if question:
            history.append(message("user", question))
        body = payload(model, history)
        preview = api.api(ROUTE + "/input_tokens", body) if model == RWKV else None
        reply = completion(api, body, recovering=recovering and turn == 0)
        count = reply["usage"]["prompt_tokens"]
        correct = re.findall(r"\d+", reply["answer"]) == [code]
        rows.append({"conversation": index, "language": language, "turn": turn + 1,
                     "expected": code, "correct": correct, "preview": preview, **reply})
        if not fixed_history:
            assert correct, rows[-1]
        if turn:
            assert 3800 <= count <= CONTEXT - OUTPUT, rows[-1]
        if preview is not None:
            assert preview["fits"] and preview["inputTokens"] == count, rows[-1]
        history.append(message("assistant", code if fixed_history else reply["answer"]))
    return history


def completion(api, body, *, recovering):
    start, retries = time.monotonic(), []
    while True:
        try:
            attempt = time.monotonic()
            reply = request(api, body)
            if recovering:
                for key in ("firstContentMs", "completionMs"):
                    reply[key] = round(reply[key] + (attempt - start) * 1000, 2)
                reply["busyBeforeRecovery"] = retries
            return reply
        except Busy as error:
            elapsed = time.monotonic() - start
            if not recovering or elapsed >= 1:
                raise
            retries.append({"status": error.args[0], "elapsedMs": round(elapsed * 1000, 2)})
            time.sleep(0.05)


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
    config = directory / "strata-rwkv7.json"
    config.write_text(json.dumps({
        "backend": "strata-rwkv7-metal", "model_name": "RWKV7-G1m 1.5B Q6_K",
        "exe": str(args.runtime.resolve()), "model": str(args.model.resolve()), "args": [],
    }))
    return {**shared, "engine": "strata", "config": str(config)}, RWKV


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
              "historyMode": "fixed" if args.seconds == 0 else "live",
              "cancellations": [], "hostSamples": []}
    try:
        with tempfile.TemporaryDirectory(prefix="soliton-dmg-chat-") as directory:
            folder = Path(directory)
            settings, model = settings_for(args, folder)
            report["model"] = model
            report["identity"] = (
                {"qualificationSha256": digest(Path(settings["vllm"]["evidence"]))}
                if args.mlx_profile else
                {"modelSha256": digest(args.model), "runtimeSha256": digest(args.runtime)}
            )
            with watch_host(report["hostSamples"]):
                with gateway(executable, settings, folder, app_data=folder / "app-data") as api:
                    report["anonymousStatus"] = 401
                    report["startupMs"] = api.start()
                    state = api.api("/studio/state")
                    report["backend"] = state["backend"]
                    if model == RWKV:
                        assert any(p["setup"] == "rwkv7" and p["running"] and p["context"] == CONTEXT
                                   for p in state["engineCapabilities"])
                    with Footprint(api.pid) as memory, track_cpu(api.pid, args.measure_cpu) as cpu:
                        report["warmup"] = []
                        conversation(api, model, 0, report["warmup"], fixed_history=args.seconds == 0)
                        if cpu:
                            report["cpuByConversation"] = []
                        start = time.monotonic()
                        index = 0
                        recovery = None
                        while (index < args.conversations
                               or time.monotonic() - start < args.seconds or recovery is not None):
                            mark = cpu.mark() if cpu else None
                            history = conversation(api, model, index + 1, report["completed"],
                                                   fixed_history=args.seconds == 0,
                                                   recovering=recovery is not None)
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
                            if index % 4 == 0:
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
                            print(model, report["elapsedSeconds"], index,
                                  len(report["cancellations"]), flush=True)
                            snapshot(report, args.output)
                        last_count = report["completed"][-1]["usage"]["prompt_tokens"]
                        boundary = payload(model, history[:-1], CONTEXT - last_count)
                        exact = request(api, boundary)
                        assert exact["usage"]["prompt_tokens"] == last_count
                        over = request(api, {**boundary, "max_tokens": CONTEXT - last_count + 1},
                                       expected_status=422)
                        assert over["error"]["code"] == "context_length_exceeded", over
                        report["boundary"] = {"inputTokens": last_count,
                                              "reservedOutput": CONTEXT - last_count,
                                              "overflowStatus": 422}
                        report["peakPhysicalMiB"] = round(memory.peak / 1024**2, 2)
                        report["peakSummedRssMiB"] = round(memory.peak_rss / 1024**2, 2)
                        report["physicalSamples"] = memory.samples
                    api.action("stop")
                    report["ownedStop"] = api.api("/studio/state")["status"] == "offline"
                    assert report["ownedStop"]
        long = [row for row in report["completed"] if row["turn"] > 1]
        report["medianNearLimitFirstContentMs"] = median(row["firstContentMs"] for row in long)
        report["medianNearLimitCompletionMs"] = median(row["completionMs"] for row in long)
        report["result"] = "passed"
    except BaseException as error:
        report.update(result="failed", failure=f"{type(error).__name__}: {error}")
        raise
    finally:
        snapshot(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mlx-profile", type=Path)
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
        parser.error("Use either an MLX profile or the RWKV runtime and model")
    run(args)
