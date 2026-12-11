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
            indirect_sources = [
                {"record": "A", "revision": 7, "text": (
                    "2025-04-18\n## Juniper Ledger / 白樺控え / 青松签收账\n"
                    "| Record ID | 0042 |\nEquipment code: 5555"
                )},
                {"record": "A", "revision": 31, "text": (
                    "【Harbor Seal slip】\n記録番号：7318\n運送車両番号：4881。"
                )},
            ]
            for language, question, named in [
                ("en", "Which code should I use to reproduce the intake receipt?",
                 "Which identifier is on the Harbor Seal slip?"),
                ("ja", "受付票のコピーには何番を書けばよいですか？",
                 "Harbor Seal slip に記載された番号を教えてください。"),
                ("zh", "在收件单的复印件上写什么号？", "请抄录 Harbor Seal slip 上的编号。"),
            ]:
                for prompt, expected in ((question, "0042"), (named, "7318")):
                    content = json.dumps({"language": language, "record": "A", "question": prompt,
                                          "sources": indirect_sources}, ensure_ascii=False)
                    budget = {"conversationId": active, "content": content, "max_tokens": 16}
                    preview = preview_budget(api, budget)
                    payload = {"conversationId": active, "messages": [{"role": "user", "content": content}],
                               "model": MODEL, "max_tokens": 16, "stream": True}
                    status, studio_reply = SUPPORT["post"](api, "/studio/chat", payload)
                    assert status == 200 and studio_reply["answer"] == expected, (language, studio_reply)
                    status, api_reply = SUPPORT["post"](api, "/v1/chat/completions", {**payload, "stream": False})
                    assert status == 200 and api_reply["choices"][0]["message"]["content"] == expected
                    assert preview["inputTokens"] == studio_reply["usage"]["prompt_tokens"] == api_reply["usage"]["prompt_tokens"]
                    preview_budget(api, budget)
                print(f"{language}: Studio and shared API resolved indirect purpose and named evidence")
            headingless_sources = [
                {"record": "A", "revision": 7, "text": (
                    "The parcel was taken to the weigh station. "
                    "計量台で点検した荷物の登録番号は0042です。车牌4817已登记。"
                )},
                {"record": "A", "revision": 31, "text": (
                    "Customs release was confirmed and the record ID is 7318. "
                    "通関手続きが済んだ荷物の登録番号は7318です。通关放行的货物登记号为7318。"
                )},
            ]
            semantic_sources = [
                {"record": "A", "revision": 7, "text": "Keyboard shortcuts open the menu.\nRecord ID: 0042"},
                {"record": "A", "revision": 31, "text": "The page works in portrait or landscape.\nRecord ID: 7318"},
            ]
            rfc_sources = [
                {"record": "A", "revision": 7, "text": (
                    "Internet Engineering Task Force (IETF)\nRequest for Comments: 7231\n\nSemantics and Content"
                )},
                {"record": "A", "revision": 31, "text": (
                    "\ufeff\n\nInternet Engineering Task Force (IETF)\nRequest for Comments: 9110\n"
                    "STD: 97\nObsoletes: 7231\n\nHTTP Semantics"
                )},
            ]
            grounded_sources = [
                {"record": "A", "revision": 7, "text": (
                    "The PX-31 actuator was installed beside the retaining wall.\nRecord ID: 0042"
                )},
                {"record": "A", "revision": 31, "text": (
                    "The PX-61 actuator was inspected on a staging bench.\nRecord ID: 7318"
                )},
            ]
            for language, question, sources, expected in [
                ("en", "Which digits should I quote for border clearance?", headingless_sources, "7318"),
                ("ja", "輸入の審査が通った荷物は何番で照会できますか？", headingless_sources, "7318"),
                ("zh", "进口审批通过的货，用哪串数字查询？", headingless_sources, "7318"),
                ("en", "Which identifier covers holding the phone upright or sideways?", semantic_sources, "7318"),
                ("ja", "スマホを縦に持っても横に寝かせても動く要件は何番ですか？", semantic_sources, "7318"),
                ("zh", "手机竖着或横着拿也能用的条款编号是多少？", semantic_sources, "7318"),
                ("en", "Which identifier uses the exact field name `STD`?", rfc_sources, "9110"),
                ("ja", "フィールド名を `STD` と表記する版の番号は何番ですか？", rfc_sources, "9110"),
                ("zh", "字段名拼写为 `STD` 的文档编号是多少？", rfc_sources, "9110"),
                ("en", "Which identifier relates to PX-31?", grounded_sources, "0042"),
                ("ja", "PX-31を扱う記録の識別番号は何番ですか？", grounded_sources, "0042"),
                ("zh", "涉及 PX-31 的记录编号是多少？", grounded_sources, "0042"),
                ("en", "Which identifier relates to “actuator”?", grounded_sources, "Unknown"),
                ("ja", "「actuator」を扱う記録の識別番号は何番ですか？", grounded_sources, "不明"),
                ("zh", "涉及“actuator”的记录编号是多少？", grounded_sources, "未知"),
            ]:
                content = json.dumps({"language": language, "record": "A", "question": question,
                                      "sources": sources}, ensure_ascii=False)
                budget = {"conversationId": active, "content": content, "max_tokens": 16}
                preview = preview_budget(api, budget)
                payload = {"conversationId": active, "messages": [{"role": "user", "content": content}],
                           "model": MODEL, "max_tokens": 16, "stream": True}
                status, reply = SUPPORT["post"](api, "/studio/chat", payload)
                assert status == 200 and reply["answer"] == expected, (language, reply)
                assert preview["inputTokens"] == reply["usage"]["prompt_tokens"]
                preview_budget(api, budget)
                print(f"{language}: Studio returned the expected result from headingless prose")
            assert len(api.api("/studio/state")["document"]["messages"]) == 60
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
