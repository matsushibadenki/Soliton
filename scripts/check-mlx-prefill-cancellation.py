#!/usr/bin/env python3
"""Verify cancellation while a qualified MLX worker is prefilling a cold prompt."""

import argparse
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import runpy
import socket
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
SPAN_NAMES = ("batch.prefill", "batch.decode", "sequential.prefill_first", "sequential.decode")
PROGRESS = re.compile(rb": keepalive (\d+)/(\d+)\s*")


def snapshot(client):
    client.action("refreshBackendBudget")
    state = client.api("/studio/state")
    budget = state["modelPlan"]["backendBudget"]
    ledger = budget["backendSpans"]
    assert budget["retainedKv"]["limitBytes"] == 1536 * 1024**2
    assert state["memoryUsage"]["current"]["availableBytes"] >= 4 * 1024**3
    assert ledger["schema"] == "soliton-internal-wall-spans-v1"
    assert ledger["basis"] == "host_wall_no_added_sync"
    spans = {name: ledger["spans"][name] for name in SPAN_NAMES}
    assert all(row["failures"] == 0 for row in spans.values())
    return state, {name: row["calls"] for name, row in spans.items()}


def prepare(client, messages):
    client.action("messages", messages=messages[:-1])
    state = client.api("/studio/state")
    conversation = state["document"]["conversations"]["activeId"]
    draft = {"conversationId": conversation, "content": messages[-1]["content"]}
    preview = client.api("/studio/chat/budget", {**draft, "max_tokens": 64})
    count = preview["inputTokens"]
    assert 3500 <= count <= 4032 and preview["context"] == 4096 and preview["fits"]
    return conversation, count


def chat(client, conversation, message, reserve, *, cancel=False, expect_status=200):
    body = {"conversationId": conversation, "messages": [message],
            "temperature": 0, "max_tokens": reserve, "stream": True}
    connection = HTTPConnection("127.0.0.1", client.port, timeout=60)
    started = time.monotonic()
    try:
        connection.request("POST", "/studio/chat", json.dumps(body), client.headers)
        # HTTPConnection can relinquish its socket on a Connection: close response.
        with connection.sock.dup() as transport, connection.getresponse() as response:
            assert response.status == expect_status, (response.status, response.read(512))
            if expect_status != 200:
                return json.load(response)["error"]["code"]
            answer = ""
            usage = None
            finish = None
            done = False
            for line in response:
                if cancel and (progress := PROGRESS.fullmatch(line)):
                    processed, total = map(int, progress.groups())
                    if 0 < processed < total:
                        assert not answer, "Output began before cancellation"
                        transport.shutdown(socket.SHUT_RDWR)
                        return {"promptProcessedAtDisconnect": processed,
                                "promptTotalAtDisconnect": total,
                                "disconnectMs": round(1000 * (time.monotonic() - started), 2)}
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    continue
                frame = json.loads(data)
                assert not frame.get("error"), frame.get("error")
                usage = frame.get("usage") or usage
                for choice in frame.get("choices", []):
                    answer += choice.get("delta", {}).get("content") or ""
                    finish = choice.get("finish_reason") or finish
            assert not cancel, "Worker did not expose an interruptible prefill step"
            assert done and finish == "stop" and usage, (answer, finish, usage)
            return {"answer": answer.strip(), "usage": usage,
                    "completionMs": round(1000 * (time.monotonic() - started), 2)}
    finally:
        connection.close()


def deltas(before, after):
    return {name: after[name] - before[name] for name in SPAN_NAMES}


def check_cancelled_turn(client, messages, folder, control, prefill_calls, index):
    client.action("newConversation")
    elapsed_start = client.start()
    conversation, count = prepare(client, messages)
    assert count == control["usage"]["prompt_tokens"]
    before, counters = snapshot(client)
    interruption = chat(client, conversation, messages[-1], 4096 - count, cancel=True)
    assert interruption["promptTotalAtDisconnect"] == count

    # Give uncancelled work time to finish so an early snapshot cannot pass alone.
    time.sleep(max(2, control["completionMs"] / 1000 * 1.25))
    after, final = snapshot(client)
    worker = deltas(counters, final)
    assert 0 < worker["batch.prefill"] < prefill_calls, worker
    assert all(worker[name] == 0 for name in SPAN_NAMES[1:]), worker
    assert before["engineSession"] == after["engineSession"]
    document = after["document"]
    terminal = after["requests"][0]
    assert terminal["id"] not in {row["id"] for row in before["requests"]}
    assert terminal["source"] == "chat" and terminal["status"] == "cancelled"
    assert terminal["gateway"]["firstContentMs"] is None
    assert not document["generating"] and document["conversations"]["activeId"] == conversation
    cancelled = document["messages"]
    assert cancelled[-2]["content"] == messages[-1]["content"]
    assert cancelled[-1]["content"] == "" and cancelled[-1]["inference"]["metrics"]["status"] == "cancelled"
    saved = json.loads((folder / "studio.json").read_text())["document"]
    assert saved["messages"] == cancelled and not saved["generating"]

    client.action("newConversation")
    fresh = client.api("/studio/state")
    next_id = fresh["document"]["conversations"]["activeId"]
    assert next_id != conversation and fresh["document"]["messages"] == []
    code = str(42 + index)
    message = {"role": "user", "content": f"Reply with exactly {code} and nothing else."}
    preview = client.api("/studio/chat/budget", {"conversationId": next_id,
                                                   "content": message["content"], "max_tokens": 32})
    assert preview["fits"] and preview["inputTokens"] < 100
    answer = chat(client, next_id, message, 32)
    assert answer["answer"] == code and answer["usage"]["prompt_tokens"] == preview["inputTokens"]
    next_messages = client.api("/studio/state")["document"]["messages"]
    assert [(m["role"], m["content"].strip()) for m in next_messages] == [
        ("user", message["content"]), ("assistant", code),
    ]
    client.action("switchConversation", id=conversation)
    assert client.api("/studio/state")["document"]["messages"] == cancelled
    client.action("stop")
    return {**interruption, "startupMs": elapsed_start,
            "gateway": terminal["gateway"], "workerCalls": worker,
            "cancelledTurnPersisted": True, "followupInputTokens": preview["inputTokens"],
            "followupAnswer": code, "isolatedHistory": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "state", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for qualification checks")
    settings = json.loads(args.state.read_text())["settings"]
    mlx = settings["vllm"]
    assert settings["engine"] == "vllmApple" and mlx["backend"] == "mlx_lm"
    assert (mlx["context"], mlx["kvCacheMiB"], mlx["allocatorCacheMiB"]) == (4096, 1536, 512)
    assert not mlx.get("ssdPersistence")
    evidence = Path(mlx["evidence"]).read_bytes()
    report = json.loads(evidence)
    binding = report["architecture_evidence"]
    assert report["passed"] and report["shutdown_clean"] and report["soak"]["elapsed_seconds"] >= 1800
    assert binding["context_tokens"] == 4096 and binding["concurrency"] == 1
    assert report["backend_versions"]["mlx_lm"] == "0.32.2"
    messages = json.loads(subprocess.check_output([
        "node", "--input-type=module", "-e",
        'import { cacheHistory } from "./scripts/cache-memory-workload.mjs"; '
        'console.log(JSON.stringify(cacheHistory(0).messages));',
    ], cwd=ROOT))
    args.output.mkdir(mode=0o700)
    helper = runpy.run_path(str(ROOT / "scripts/compare-managed-mlx-ssd.py"))
    result = {"passed": False, "evidenceSha256": hashlib.sha256(evidence).hexdigest(), "cancellations": []}
    try:
        with helper["gateway"](args.server.resolve(), settings, args.output) as client:
            client.start()
            conversation, count = prepare(client, messages)
            reserve = 4096 - count
            assert chat(client, conversation, messages[-1], reserve + 1, expect_status=422) == "context_length_exceeded"
            before, counters = snapshot(client)
            control = chat(client, conversation, messages[-1], reserve)
            after, final = snapshot(client)
            worker = deltas(counters, final)
            assert before["engineSession"] == after["engineSession"]
            assert control["answer"] == "STRATA-7391" and control["usage"]["prompt_tokens"] == count
            assert control["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert worker["batch.prefill"] > 1 and worker["batch.decode"] > 0, worker
            result["control"] = {**control, "reservedOutputTokens": reserve,
                                 "oneTokenOverflowRefused": True, "workerCalls": worker}
            client.action("stop")
            for index in range(3):
                sample = check_cancelled_turn(client, messages, args.output, control, worker["batch.prefill"], index)
                result["cancellations"].append(sample)
                print(json.dumps(sample), flush=True)
        result["passed"] = True
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        with (args.output / "cancellation.json").open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
