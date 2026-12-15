"""Exercise the RWKV-7 opt-in profile with real weights and isolated Studio state."""

import argparse
import json
import re
import runpy
import subprocess
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

support = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
gateway, Footprint = support["gateway"], support["Footprint"]
MODEL = "rwkv7-g1m-1.5b"
CHAT = "/v1/chat/completions"


def host_memory():
    swap, pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level"],
        text=True,
    ).strip().splitlines()
    return {"swapMiB": float(re.search(r"used = ([0-9.]+)M", swap)[1]),
            "pressure": int(pressure)}


def user(content):
    return {"role": "user", "content": content}


def body(messages, budget=32):
    return {"model": MODEL, "messages": messages, "max_tokens": budget,
            "temperature": 0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}}


def post(api, path, data, *, stop_after_first=False):
    connection = HTTPConnection("127.0.0.1", api.port, timeout=180)
    started = time.monotonic()
    try:
        connection.request("POST", path, json.dumps(data), api.headers)
        response = connection.getresponse()
        if response.getheader("Content-Type", "").startswith("application/json"):
            return response.status, json.load(response)
        answer = ""
        usage = first = None
        done = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            frame = json.loads(data)
            assert not frame.get("error"), frame
            usage = frame.get("usage") or usage
            for choice in frame.get("choices", []):
                text = choice.get("delta", {}).get("content") or ""
                if text:
                    first = first or time.monotonic()
                    answer += text
            if stop_after_first and first is not None:
                break
        assert first is not None and (stop_after_first or (usage and done)), (answer, usage, done)
        return response.status, {"answer": answer, "usage": usage,
                                 "firstContentMs": round((first - started) * 1000, 2),
                                 "completionMs": round((time.monotonic() - started) * 1000, 2)}
    finally:
        connection.close()


def run(args, directory):
    initial = host_memory()
    config = directory / "strata-rwkv7.json"
    config.write_text(json.dumps({"backend": "strata-rwkv7-metal", "model_name": "RWKV7-G1m 1.5B Q6_K",
                                  "exe": str(args.runtime.absolute()), "model": str(args.model.resolve()),
                                  "args": []}, indent=2) + "\n")
    app_data = directory / "app-data" if args.app else None
    bundled_strata = app_data / "Strata-metal-v2" if app_data else Path("Strata-apple").resolve()
    strata = directory / "missing-strata" if args.without_strata else bundled_strata
    server = args.app / "Contents/MacOS/soliton" if args.app else args.server
    settings = {"engine": "strata", "strataRoot": str(strata),
                "config": str(config), "mock": False, "temperature": 0, "maxTokens": 32,
                "python": str(directory / "missing-python") if args.without_strata else "python3",
                "language": "ja"}
    with gateway(server.resolve(), settings, directory, app_data=app_data) as api:
        if app_data:
            assert (app_data / "python-3.12.16/bin/python3").is_file()
            installed = [bundled_strata, *(p.parent for p in
                         (app_data / "strata-runtimes").glob("*/.soliton-strata-runtime.json"))]
            assert any((root / "terminal/serve/server.py").is_file() for root in installed)
        if args.without_strata:
            assert not strata.exists() and not Path(settings["python"]).exists()
            profiles = api.api("/studio/state")["engineCapabilities"]
            assert any(p["setup"] == "rwkv7" and p["runtime"] for p in profiles)
        startup = api.start()
        runtime_cwd_verified = False
        if args.without_strata:
            pid = subprocess.check_output(
                ["/usr/bin/pgrep", "-P", str(api.pid), "-x", "llama-server"], text=True
            ).strip()
            cwd = subprocess.check_output(
                ["/usr/sbin/lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], text=True
            )
            assert any(Path(line[1:]).samefile(args.runtime.resolve().parent)
                       for line in cwd.splitlines() if line.startswith("n")), cwd
            runtime_cwd_verified = True
        state = api.api("/studio/state")
        profiles = state["engineCapabilities"]
        assert any(p["setup"] == "rwkv7" and p["running"] and p["context"] == 4096 for p in profiles)
        runtime_version = state["memoryTuning"]["active"].get("runtimeRelease")
        if args.expected_release:
            assert runtime_version == args.expected_release
            assert any(p["setup"] == "rwkv7" and p["version"] == f"llama.cpp {runtime_version}"
                       for p in profiles)
        assert not state["inklingVision"]
        assert state["modelPlan"]["context"] == 4096
        assert state["modelPlan"]["weightsBytes"] == 1_336_087_072
        assert MODEL in [m["id"] for m in api.api("/v1/models")["data"]]
        path = CHAT + "/input_tokens"
        prompts = [
            ("en", "4279", "The room code is 4279. What is the room code? Answer briefly."),
            ("ja", "42", "下記の番号を数字だけで答えてください。番号は42です。"),
            ("zh", "73", "编号是73。请只回答数字。"),
        ]
        rows = []
        host_samples = [initial]
        with Footprint(api.pid) as memory:
            for lang, expected, question in prompts:
                payload = body([user(question)])
                count = api.api(path, payload)["inputTokens"]
                status, reply = post(api, CHAT, payload)
                assert status == 200 and count == reply["usage"]["prompt_tokens"]
                assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                assert expected in reply["answer"], reply
                rows.append({"language": lang, "inputTokens": count, **reply})
                host_samples.append(host_memory())
            large = body([user("The office has five shelves. " * 650 +
                               "The room code is 4279. What is the room code?")])
            count = api.api(path, large)["inputTokens"]
            assert 3500 <= count < 4096, count
            large["max_tokens"] = 4096 - count
            status, reply = post(api, CHAT, large)
            assert status == 200 and reply["usage"]["prompt_tokens"] == count, reply
            boundary = {"inputTokens": count, "reservedOutputTokens": 4096 - count, **reply}
            large["max_tokens"] += 1
            status, overflow = post(api, CHAT, large)
            assert status == 422 and overflow["error"]["code"] == "context_length_exceeded", overflow
            assert post(api, CHAT, dict(body([user("Hi")]), model="other"))[0] == 422
            assert post(api, CHAT, body([{"role": "user", "content": [{"type": "image_url"}]}]))[0] == 422
            assert post(api, "/v1/completions", {"prompt": "Hi"})[0] == 422

            def desktop(message, budget=32, interrupt=False):
                doc = api.api("/studio/state")["document"]
                conversation = doc["conversations"]["activeId"]
                draft = {"content": message, "conversationId": conversation, "max_tokens": budget}
                check = api.api("/studio/chat/budget", draft)
                payload = dict(body([user(message)], budget), conversationId=conversation)
                status, output = post(api, "/studio/chat", payload, stop_after_first=interrupt)
                assert status == 200
                if not interrupt:
                    assert output["usage"]["prompt_tokens"] == check["inputTokens"]
                    assert output["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                for _ in range(200):
                    if not api.api("/studio/state")["document"]["generating"]:
                        return output
                    time.sleep(0.05)
                raise TimeoutError("Studio generation did not release the conversation")

            first = desktop("Our agreed reference code is 4279. Answer briefly.")
            follow_up = desktop("What was our agreed reference code?")
            assert "4279" in follow_up["answer"], follow_up
            interrupted = desktop("Write a detailed report on all the books in this library.", 160, True)
            assert any(row["status"] == "cancelled" for row in api.api("/studio/state")["requests"])
            api.action("newConversation")
            after_cancel = desktop("A separate reference code is 8316. What is the code?")
            assert "8316" in after_cancel["answer"] and "4279" not in after_cancel["answer"]
            host_samples.append(host_memory())
        api.action("stop")
        assert not args.without_strata or not strata.exists()
        api.start()
        follow_up_after_restart = desktop("What was the separate reference code?")
        assert "8316" in follow_up_after_restart["answer"], follow_up_after_restart
        host_samples.append(host_memory())
        logs = api.api("/studio/state")["logs"]
        api.action("stop")
        return {"model": MODEL, "runtime": f"llama.cpp {runtime_version}" if runtime_version else None,
                "startupMs": startup,
                "hostApplication": "Soliton.app" if args.app else "studio-server",
                "missingStrataAndPython": args.without_strata,
                "runtimeWorkingDirectoryVerified": runtime_cwd_verified,
                "context": 4096, "parallel": 1, "rows": rows, "boundary": boundary,
                "overflowStatus": status, "multiturn": [first, follow_up],
                "cancelledContent": interrupted["answer"], "afterCancel": after_cancel,
                "afterEngineRestart": follow_up_after_restart, "hostSamples": host_samples,
                "peakGatewayTreePhysicalMiB": round(memory.peak / 1024 ** 2, 2),
                "physicalSamples": memory.samples,
                "allocationLogs": [line for line in logs if re.search(
                    r"offload|buffer size|llama_memory_recurrent", line, re.IGNORECASE)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--server", type=Path, default=Path("target/debug/studio-server"))
    entry.add_argument("--app", type=Path, help="Test a packaged app using fresh isolated application data")
    parser.add_argument("--without-strata", action="store_true",
                        help="Point the selected profile at absent Strata and Python paths")
    parser.add_argument("--expected-release", help="Require the gateway to report this verified release")
    for option in ("runtime", "model", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    with tempfile.TemporaryDirectory(prefix="soliton-rwkv7-") as scratch:
        result = run(args, Path(scratch))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as report:
        json.dump(result, report, indent=2, ensure_ascii=False)
        report.write("\n")
    print(json.dumps({"passed": True, "output": str(args.output),
                      "peakGatewayTreePhysicalMiB": result["peakGatewayTreePhysicalMiB"]}))
