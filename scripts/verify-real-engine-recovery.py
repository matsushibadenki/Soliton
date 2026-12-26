"""Run startup, stream cancellation and restart checks against one configured real engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import runpy
import socket
import subprocess
import time

gateway = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))["gateway"]
STATE = "/studio/state"
ACTION = "/studio/action"
START_TIMEOUT = 360
CASES = {
    "en": ("Count from 1 to 300, separating numbers with commas.", "Reply only with the number {}."),
    "ja": ("1から300まで、数字をカンマで区切って順に書いてください。", "数字の{}だけを返してください。"),
    "zh": ("请从1数到300，用逗号分隔数字。", "只回复数字{}。"),
}


def wait_for(api, predicate, description, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = api.api(STATE, timeout=5)
        if predicate(state):
            return state
        time.sleep(0.035)
    raise TimeoutError(description)


def children(pid):
    """Snapshot only descendants of the gateway launched here."""
    pairs = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid="], text=True)
    parents = {}
    for line in pairs.splitlines():
        child, parent = map(int, line.split())
        parents.setdefault(parent, []).append(child)
    owned = set()
    pending = parents.get(pid, [])[:]
    while pending:
        child = pending.pop()
        if child not in owned:
            owned.add(child)
            pending.extend(parents.get(child, ()))
    return owned


def stop_during_startup(api, fields):
    before = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(api.api, ACTION, {"action": "start", **fields}, timeout=START_TIMEOUT)

        def is_starting(state):
            if request.done():
                request.result()
            return state["status"] == "starting"

        starting = wait_for(api, is_starting, "Engine never reported startup")
        owned = children(api.pid)
        api.action("stop")
        try:
            request.result(timeout=20)
            interrupted_by = "worker stop"
            assert starting.get("engineSession"), "Start succeeded before publishing a worker"
        except RuntimeError as exc:
            if "engine_start_cancelled" not in str(exc):
                raise
            interrupted_by = "preflight cancellation"
    stopped = api.api(STATE)
    assert stopped["status"] == "offline" and not stopped.get("engineSession")
    assert not children(api.pid), "Owned processes survived startup cancellation"
    return {"phase": interrupted_by, "ownedProcessesObserved": len(owned),
            "elapsedMs": round((time.monotonic() - before) * 1000)}


def start(api, fields):
    api.api(ACTION, {"action": "start", **fields}, timeout=START_TIMEOUT)

    def ready(state):
        if state["status"] == "offline":
            raise RuntimeError("Engine exited during startup: " + str(state["logs"][-4:]))
        return state["status"] == "ready"
    return wait_for(api, ready, "Engine did not reach readiness", seconds=START_TIMEOUT)


def stream(api, prompt, limit, interrupt=False):
    connection = HTTPConnection("127.0.0.1", api.port, timeout=240)
    chunks = []
    try:
        connection.request("POST", "/studio/chat", json.dumps({
            "messages": [{"role": "user", "content": prompt}], "max_tokens": limit,
            "temperature": 0,
            "conversationId": api.api(STATE)["document"]["conversations"]["activeId"],
        }), api.headers)
        with connection.getresponse() as response:
            assert response.status == 200, response.read(600).decode()
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    assert not interrupt, "Model finished before generation could be cancelled"
                    return "".join(chunks)
                frame = json.loads(payload)
                assert not frame.get("error"), frame
                for choice in frame.get("choices") or []:
                    assert not (interrupt and choice.get("finish_reason")), "Received terminal generation before cancelling"
                    if text := choice.get("delta", {}).get("content"):
                        chunks.append(text)
                if interrupt and chunks:
                    connection.sock.shutdown(socket.SHUT_RDWR)
                    return "".join(chunks)
    finally:
        connection.close()
    raise AssertionError("Stream ended without the expected output and terminal event")


def verify(args, settings, report):
    with gateway(args.server.resolve(), {}, args.output.parent) as api:
        api.action("switchEngine", engine=settings["engine"])
        api.action("settings", settings={**api.api(STATE)["settings"], **settings})
        for index, (language, (long_prompt, short_prompt)) in enumerate(CASES.items()):
            desired = api.api(STATE)["settings"]
            desired["language"] = language
            api.action("settings", settings=desired)
            # Bind the same selection a Studio Start click submits.
            choices = api.api(ACTION, {"action": "engineChoices"}, timeout=START_TIMEOUT)
            issue = choices["issue"]
            assert not issue or not issue["blocking"], issue
            fields = {"engine": desired["engine"], "model": args.launch_model,
                      "mock": False, "launchKey": choices["launchKey"]}
            startup = stop_during_startup(api, fields)
            original_session = start(api, fields)["engineSession"]
            api.action("newConversation")
            partial = stream(api, long_prompt, 128, interrupt=True)
            cancelled = wait_for(api, lambda state: not state["document"]["generating"]
                                 and state["requests"] and state["requests"][-1]["status"] == "cancelled",
                                 "Generation did not finish cancellation")
            assert cancelled["document"]["messages"][-1]["content"].startswith(partial)
            if desired["engine"] == "lfm3Omni":
                wait_for(api, lambda state: state.get("omniBusy") is False,
                         "Omni did not release its native slot")
            next_code = ("42", "73", "91")[index]
            answer = stream(api, short_prompt.format(next_code), 16).strip()
            assert answer == next_code, (language, "following cancellation", answer)
            previous = wait_for(api, lambda state: not state["document"]["generating"],
                                "The following response did not finalize")["document"]["messages"]
            api.action("stop")
            assert not children(api.pid), "Owned processes survived engine stop"
            restarted = start(api, fields)
            assert restarted["engineSession"] != original_session
            assert restarted["document"]["messages"] == previous
            new_code = ("58", "64", "85")[index]
            answer = stream(api, short_prompt.format(new_code), 16).strip()
            assert answer == new_code, (language, "after restart", answer)
            wait_for(api, lambda state: not state["document"]["generating"], "Reply did not finalize")
            api.action("stop")
            assert not children(api.pid), "Owned processes survived final stop"
            case = {"language": language, "startup": startup, "generationCancelled": True,
                    "followingAnswer": next_code, "answerAfterRestart": new_code,
                    "historyPreserved": True, "ownedProcessesReaped": True}
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=Path("target/debug/studio-server"))
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--launch-model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or (args.output.parent / "studio.json").exists():
        parser.error("Use a new output directory for each isolated run")
    settings = json.loads(args.settings.read_text())
    assert settings["engine"] in {"strata", "vllmApple", "mlxPrefix", "lfm3Omni"} and not settings.get("mock")
    settings.update(mock=False, temperature=0, maxTokens=128)
    verify(args, settings, {"engine": settings["engine"], "route": "/studio/chat", "cases": []})


if __name__ == "__main__":
    main()
