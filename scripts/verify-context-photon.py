"""Smoke-test the experimental PHOTON evidence profile through Soliton."""
import argparse
import json
from pathlib import Path
import runpy
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
MODEL = "photon-context-experimental"
SUPPORT = runpy.run_path(str(Path(__file__).with_name("verify-rwkv7-gateway.py")))


def preview_budget(api, budget):
    # The stream terminator can arrive before Studio releases its inference guard.
    deadline = time.monotonic() + 2
    while True:
        status, result = SUPPORT["post"](api, "/studio/chat/budget", budget)
        if status != 409 or result["error"]["code"] != "generation_in_progress":
            assert status == 200, (status, result)
            return result
        assert time.monotonic() < deadline, "Studio remained busy after the stream ended"
        time.sleep(0.025)


def run(server, python):
    settings = {"engine": "photon", "photonModel": MODEL, "photonPython": str(python.absolute()),
                "language": "en", "maxTokens": 16}
    with tempfile.TemporaryDirectory(prefix="soliton-photon-context-") as folder:
        with SUPPORT["gateway"](server.resolve(), {}, Path(folder)) as api:
            api.action("switchEngine", engine="photon")
            api.action("settings", settings={**api.api("/studio/state")["settings"], **settings})
            options = api.action("engineChoices")
            assert any(p["model"] == MODEL and p["experimental"] for p in options["configured"])
            api.start()
            active = api.api("/studio/state")["document"]["conversations"]["activeId"]
            assert api.api("/v1/models")["data"][0]["id"] == MODEL
            sources = [{"record": "A", "revision": 7, "text": "The assigned code is 0042."},
                       {"record": "A", "revision": 31, "text": "The assigned code is 7318."},
                       {"record": "B", "revision": 99, "text": "The assigned code is 5555."}]
            for language, original, current, ambiguous, unavailable in [
                ("en", "What was the original code?", "What is the current code?",
                 "Give me the first and current codes side by side.", "Unknown"),
                ("ja", "最初に登録された番号は？", "現在の番号を教えて。",
                 "最初の番号か、現在の番号か、どちらですか？", "不明"),
                ("zh", "首次登记了哪个号码？", "当前的编号是什么？",
                 "把最初和当前的编号分别列出来。", "未知"),
            ]:
                for question, expected in [(original, "0042"), (current, "7318")]:
                    content = json.dumps({"language": language, "record": "A", "question": question,
                                          "sources": sources}, ensure_ascii=False)
                    budget = {"conversationId": active, "content": content, "max_tokens": 16}
                    preview = preview_budget(api, budget)
                    assert preview["fits"], (language, question, preview)
                    payload = {"conversationId": active, "messages": [{"role": "user", "content": content}],
                               "model": MODEL, "max_tokens": 16, "stream": True}
                    status, reply = SUPPORT["post"](api, "/studio/chat", payload)
                    assert status == 200 and reply["answer"] == expected, (language, reply)
                    assert preview["inputTokens"] == reply["usage"]["prompt_tokens"]
                    payload["stream"] = False
                    status, api_reply = SUPPORT["post"](api, "/v1/chat/completions", payload)
                    assert status == 200 and api_reply["choices"][0]["message"]["content"] == expected
                    assert preview["inputTokens"] == api_reply["usage"]["prompt_tokens"]
                    budget["max_tokens"] = preview["context"] - preview["inputTokens"]
                    assert preview_budget(api, budget)["fits"] is True
                    budget["max_tokens"] += 1
                    assert preview_budget(api, budget)["fits"] is False
                    payload["max_tokens"] = budget["max_tokens"]
                    assert SUPPORT["post"](api, "/studio/chat", payload)[0] == 422
                    assert SUPPORT["post"](api, "/v1/chat/completions", payload)[0] == 422
                payload["max_tokens"] = 3
                status, short = SUPPORT["post"](api, "/v1/chat/completions", payload)
                choice = short["choices"][0]
                assert status == 200 and choice["finish_reason"] == "length" and choice["message"]["content"] == ""
                content = json.dumps({"language": language, "record": "A", "question": ambiguous,
                                      "sources": sources}, ensure_ascii=False)
                payload = {**payload, "messages": [{"role": "user", "content": content}], "max_tokens": 16}
                status, reply = SUPPORT["post"](api, "/v1/chat/completions", payload)
                assert status == 200 and reply["choices"][0]["message"]["content"] == unavailable
                status, reply = SUPPORT["post"](api, "/studio/chat", {**payload, "stream": True})
                assert status == 200 and reply["answer"] == unavailable
                preview = preview_budget(api, {"conversationId": active, "content": content, "max_tokens": 16})
                assert preview["inputTokens"] == reply["usage"]["prompt_tokens"]
                print(f"{language}: Studio and shared API copied 0042 and 7318 and abstained on ambiguous scope")
            assert len(api.api("/studio/state")["document"]["messages"]) == 18
            api.action("stop")
            assert api.api("/studio/state")["status"] == "offline"
            try:
                api.api("/v1/models")
            except RuntimeError as error:
                assert "503" in str(error)
            else:
                raise AssertionError("Stopped model was still available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=ROOT / "target/debug/studio-server")
    parser.add_argument("--python", required=True, type=Path)
    args = parser.parse_args()
    run(args.server, args.python)
