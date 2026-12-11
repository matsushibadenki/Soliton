"""Smoke-test the experimental PHOTON evidence profile through Soliton."""
import argparse
import json
from pathlib import Path
import runpy
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MODEL = "photon-context-experimental"
SUPPORT = runpy.run_path(str(Path(__file__).with_name("verify-rwkv7-gateway.py")))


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
            for language, original, current in [
                ("en", "What was the original code?", "What is the current code?"),
                ("ja", "最初に登録された番号は？", "現在の番号を教えて。"),
                ("zh", "首次登记了哪个号码？", "当前的编号是什么？"),
            ]:
                for question, expected in [(original, "0042"), (current, "7318")]:
                    content = json.dumps({"language": language, "record": "A", "question": question,
                                          "sources": sources}, ensure_ascii=False)
                    budget = {"conversationId": active, "content": content, "max_tokens": 16}
                    status, preview = SUPPORT["post"](api, "/studio/chat/budget", budget)
                    assert status == 200 and preview["fits"]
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
                    assert SUPPORT["post"](api, "/studio/chat/budget", budget)[1]["fits"] is True
                    budget["max_tokens"] += 1
                    assert SUPPORT["post"](api, "/studio/chat/budget", budget)[1]["fits"] is False
                    payload["max_tokens"] = budget["max_tokens"]
                    assert SUPPORT["post"](api, "/studio/chat", payload)[0] == 422
                    assert SUPPORT["post"](api, "/v1/chat/completions", payload)[0] == 422
                payload["max_tokens"] = 3
                status, short = SUPPORT["post"](api, "/v1/chat/completions", payload)
                choice = short["choices"][0]
                assert status == 200 and choice["finish_reason"] == "length" and choice["message"]["content"] == ""
                print(f"{language}: Studio and shared API copied 0042 and 7318; counts and overflow matched")
            assert len(api.api("/studio/state")["document"]["messages"]) == 12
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
