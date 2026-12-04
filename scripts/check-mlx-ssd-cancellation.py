#!/usr/bin/env python3
"""Exercise SSD I/O cancellation after the isolated MLX worker is qualified."""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import runpy
import secrets
import time


def interrupt_during_stage(client, root, message, phase):
    original = set(root.glob("stage-*"))
    body = {
        "messages": [message], "stream": True, "temperature": 0,
        "seed": 0, "max_tokens": 128,
    }
    connection = HTTPConnection("127.0.0.1", client.port, timeout=60)
    try:
        connection.request("POST", "/studio/chat", json.dumps(body), client.headers)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            for stage in set(root.glob("stage-*")) - original:
                manifest = stage / "identity.json"
                payload = stage / "state.safetensors"
                if (phase == "save" and payload.exists() and not manifest.exists()
                        or phase == "restore" and manifest.exists() and not payload.exists()):
                    return stage.name
            time.sleep(0.001)
        raise RuntimeError(f"Did not observe active {phase} staging")
    finally:
        connection.close()


def check_recovery(client, root, stage):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        current = client.api("/studio/state")
        if (not current["document"]["generating"] and not (root / stage).exists()
                and current["requests"] and current["requests"][0]["status"] == "cancelled"):
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("Cancellation and staging cleanup were not both observed")
    if any(message["role"] == "assistant" and message["content"]
           for message in current["document"]["messages"]):
        raise RuntimeError("Assistant content was retained after pre-output cancellation")
    return current["requests"][0]["status"]


def check_new_conversation(client, query, code):
    client.action("newConversation")
    reply = client.inference([query], route="/studio/chat")
    history = client.api("/studio/state")["document"]["messages"]
    assert reply["answer"].strip() == code, reply
    assert [(m["role"], m["content"]) for m in history] == [
        ("user", query["content"]), ("assistant", reply["answer"]),
    ]
    return {"newConversationAnswer": reply["answer"].strip(), "isolatedHistory": True}


def committed_files(root):
    return {path.name for path in (root / "store").glob("*.cache")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("state", "controller", "evidence", "server", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text())
    if evidence.get("passed") is not True or not evidence.get("architecture_evidence"):
        parser.error("A complete, passing qualification report is required")
    if args.output.exists() or not __debug__:
        parser.error("Use a new output directory and enable assertions")
    controller = args.controller.resolve(strict=True)
    cache = controller / "cache"
    settings = json.loads(args.state.read_text())["settings"]
    settings["vllm"].update(root=str(controller), evidence=str(args.evidence.resolve()))
    helpers = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
    args.output.mkdir(mode=0o700)
    nonce = secrets.token_hex(8)

    def query(tag, code, padding):
        return {"role": "user", "content": (
            f"Notebook {nonce}-{tag}. " + "The inventory has already been checked. " * padding
            + f"The handoff code is {code}. Reply with only the two digits of the handoff code."
        )}

    with helpers["gateway"](args.server.resolve(), settings, args.output) as client:
        client.start()
        before_save = committed_files(cache)
        stage = interrupt_during_stage(client, cache, query("save", "42", 330), "save")
        save_status = check_recovery(client, cache, stage)
        if committed_files(cache) != before_save:
            raise RuntimeError("Cancellation during serialization changed committed cache files")
        report = {"save": dict(
            check_new_conversation(client, query("next-save", "91", 2), "91"),
            status=save_status, stagingRemoved=True, committedFilesUnchanged=True,
        )}
        client.action("newConversation")
        anchor = query("restore", "42", 330)
        seeded = client.inference([anchor], route="/studio/chat")
        assert seeded["answer"].strip() == "42", seeded
        client.action("stop")
        client.start()
        client.action("newConversation")
        stage = interrupt_during_stage(client, cache, anchor, "restore")
        restore_status = check_recovery(client, cache, stage)
        report["restore"] = dict(
            check_new_conversation(client, query("next-restore", "73", 2), "73"),
            status=restore_status, stagingRemoved=True,
        )
        client.action("newConversation")
        corrupt_query = query("corruption", "42", 330)
        before = committed_files(cache)
        clean = client.inference([corrupt_query], route="/studio/chat")
        [entry] = committed_files(cache) - before
        with (cache / "store" / entry).open("r+b") as file:
            file.seek(-1, 2)
            byte = file.read(1)
            file.seek(-1, 2)
            file.write(bytes([byte[0] ^ 1]))
        client.action("stop")
        client.start()
        client.action("newConversation")
        fallback = client.inference([corrupt_query], route="/studio/chat")
        client.action("stop")
        client.start()
        client.action("newConversation")
        restored = client.inference([corrupt_query], route="/studio/chat")
        assert clean["answer"] == fallback["answer"] == restored["answer"], (clean, fallback, restored)
        for key in ("prompt_tokens", "completion_tokens"):
            assert clean["usage"][key] == fallback["usage"][key] == restored["usage"][key]
        assert fallback["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert restored["usage"]["prompt_tokens_details"]["cached_tokens"] == (
            clean["usage"]["prompt_tokens"] - 1
        )
        report["corruption"] = {"fallbackCachedTokens": 0,
                                "repairedCachedTokens": clean["usage"]["prompt_tokens"] - 1,
                                "identicalAnswerAndTokenCounts": True}

        # An unsaved RAM-hit follow-up must still replay correctly after restart.
        history = [corrupt_query, {"role": "assistant", "content": restored["answer"]}]
        follow_up = {"role": "user", "content":
                     "Replace the old handoff code with 73. Reply with only the new digits."}
        before = committed_files(cache)
        warm = client.inference([follow_up], route="/studio/chat")
        assert warm["answer"].strip() == "73", warm
        assert warm["usage"]["prompt_tokens_details"]["cached_tokens"] >= 512
        assert committed_files(cache) == before
        client.action("stop")
        client.start()
        client.action("newConversation")
        client.action("messages", messages=history)
        replay = client.inference([follow_up], route="/studio/chat")
        assert replay["answer"] == warm["answer"], (warm, replay)
        for key in ("prompt_tokens", "completion_tokens"):
            assert replay["usage"][key] == warm["usage"][key], (warm, replay)
        assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        report["unsavedFollowUp"] = {
            "ramCachedTokens": warm["usage"]["prompt_tokens_details"]["cached_tokens"],
            "restartCachedTokens": 0,
            "identicalAnswerAndTokenCounts": True,
        }
        client.action("stop")
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
