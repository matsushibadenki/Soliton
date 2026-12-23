"""Smoke-test the experimental PHOTON evidence profile through Soliton."""
import argparse
import hashlib
import json
from http.client import HTTPConnection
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


def verify_evidence(api, active):
    fixtures = ROOT / "Photon-apple/fixtures"
    staged = (fixtures / "usgs-2010-1161-staged.txt").read_text() + "Record ID: 8143"
    fixed = (fixtures / "usgs-2010-1161-fixed.txt").read_text() + "Record ID: 6021"
    questions = (
        ("en", "Which identifier describes the runoff sampler collecting at 120 s intervals for the first five "
               "samples after the lower threshold at a discharge of about 2.4 ft³/s and the runoff sampler collecting "
               "at 420 s intervals after the higher threshold at a discharge of 56 ft³/s?", "Unknown"),
        ("ja", "流出水の採水器が低い方のしきい値に達した後、最初の5試料では120秒間隔で採水する、流量が約2.4 ft³/sで、かつ"
               "流出水の採水器が高い方のしきい値に達した後、420秒間隔で採水する、流量が56 ft³/sで記録の番号を教えてください。", "不明"),
        ("zh", "径流采样器达到较低阈值后，前五次取样时按120秒间隔取样，流量约为2.4 ft³/s时，并且"
               "径流采样器达到较高阈值后按420秒间隔取样，流量为56 ft³/s时，记录编号是多少？", "未知"),
    )
    version = 31
    raw = staged.encode()
    digest = hashlib.sha256(raw).hexdigest()
    for language, question, unknown in questions:
        record = "取樣"
        sources = [{"record": record, "revision": 7, "text": fixed},
                   {"record": record, "revision": version, "text": staged}]
        content = json.dumps({"language": language, "record": record, "question": question, "sources": sources},
                             ensure_ascii=False)
        payload = {"conversationId": active, "messages": [{"role": "user", "content": content}],
                   "model": MODEL, "max_tokens": 16, "stream": False}
        status, plain = SUPPORT["post"](api, "/v1/chat/completions", payload)
        assert status == 200 and plain["choices"][0]["message"]["content"] == "8143"
        assert "soliton_evidence" not in plain
        opted_in = {**payload, "soliton_include_evidence": True}
        status, annotated = SUPPORT["post"](api, "/v1/chat/completions", opted_in)
        assert status == 200 and annotated["choices"] == plain["choices"] and annotated["usage"] == plain["usage"]
        ranges = annotated["soliton_evidence"]
        assert len(ranges) == 4
        excerpts = []
        for evidence in ranges:
            assert (evidence["record"], evidence["revision"], evidence["sha256"]) == (record, version, digest)
            start, end = evidence["startByte"], evidence["endByte"]
            assert 0 <= start < end <= len(raw)
            excerpts.append(raw[start:end].decode())
        assert [excerpt.split()[0] for excerpt in excerpts] == ["When", "The", "To", "This"]
        connection = HTTPConnection("127.0.0.1", api.port, timeout=20)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps({**opted_in, "stream": True}), api.headers)
            response = connection.getresponse()
            assert response.status == 200
            events = [json.loads(line[5:]) for line in response if line.startswith(b"data:") and b"[DONE]" not in line]
            assert "soliton_evidence" not in events[0]
            assert events[-1]["choices"][0]["finish_reason"] == "stop" and events[-1]["soliton_evidence"] == ranges
        finally:
            connection.close()
        status, studio = SUPPORT["post"](api, "/studio/chat", {**payload, "stream": True})
        assert status == 200 and studio["answer"] == "8143"
        preview_budget(api, {"conversationId": active, "content": content, "max_tokens": 16})
        last = api.api("/studio/state")["document"]["messages"][-1]
        assert last["inference"]["photonEvidence"] == [{**span, "excerpt": text} for span, text in zip(ranges, excerpts)]
        status, truncated = SUPPORT["post"](api, "/v1/chat/completions", {**opted_in, "max_tokens": 3})
        assert status == 200 and truncated["choices"][0]["finish_reason"] == "length"
        assert "soliton_evidence" not in truncated
        sources[0]["text"] = staged.replace("8143", "6021")
        ambiguous = json.loads(content)
        ambiguous["sources"] = sources
        payload["messages"][-1]["content"] = json.dumps(ambiguous, ensure_ascii=False)
        status, answer = SUPPORT["post"](api, "/v1/chat/completions", {**payload, "soliton_include_evidence": True})
        assert status == 200 and answer["choices"][0]["message"]["content"] == unknown
        assert "soliton_evidence" not in answer
    messages = api.api("/studio/state")["document"]["messages"]
    edited = {**messages[-2], "content": messages[-2]["content"].replace("8143", "9999")}
    api.action("messages", messages=[*messages[:-2], edited, messages[-1]])
    assert "photonEvidence" not in api.api("/studio/state")["document"]["messages"][-1]["inference"]
    api.action("messages", messages=messages)
    assert len(api.api("/studio/state")["document"]["messages"][-1]["inference"]["photonEvidence"]) == 4
    print("en, ja, zh: four exact source ranges through API JSON, SSE and Studio state")


def verify_attached_revisions(api, active):
    first = "初回の原文。\nRecord ID: 3217\n初回の補足。"
    current = "現行の原文。\nRecord ID: 7318\n現行の補足。"

    def attach(revision, name, text):
        state = api.api("/studio/state")["document"]["photonRevisions"]
        api.action("photonRevisionFile", conversationId=active, revisionSet=state["id"],
                   revision=revision, file={"name": name, "text": text})
        return api.api("/studio/state")["document"]["photonRevisions"]["id"]

    attach(1, "first.txt", first)
    selected = attach(2, "current.txt", current)
    question = "What is the current code?"
    budget = preview_budget(api, {"conversationId": active, "content": question,
                                  "photonRevisionSet": selected, "max_tokens": 16})
    chat = {"conversationId": active, "photonRevisionSet": selected, "model": MODEL, "stream": True,
            "max_tokens": 16, "messages": [{"role": "user", "content": question}]}
    status, answer = SUPPORT["post"](api, "/studio/chat", chat)
    assert status == 200 and answer["answer"] == "7318"
    assert answer["usage"]["prompt_tokens"] == budget["inputTokens"]
    preview_budget(api, {"conversationId": active, "content": question, "max_tokens": 16,
                         "photonRevisionSet": selected})
    document = api.api("/studio/state")["document"]
    evidence = document["messages"][-1]["inference"]["photonEvidence"]
    assert evidence[0]["record"] == selected and evidence[0]["revision"] == 2
    opened = api.action("photonRevisionSource", conversationId=active, ranges=evidence)
    assert opened["name"] == "current.txt" and "".join(piece["text"] for piece in opened["pieces"]) == current
    assert [piece["text"] for piece in opened["pieces"] if piece["match"]] == ["Record ID: 7318"]
    raw = {"model": MODEL, "stream": False, "max_tokens": 16, "soliton_include_evidence": True,
           "messages": [{"role": "user", "content": document["messages"][-2]["content"]}]}
    status, api_reply = SUPPORT["post"](api, "/v1/chat/completions", raw)
    assert status == 200 and api_reply["choices"][0]["message"]["content"] == "7318"
    assert api_reply["soliton_evidence"] == [{k: v for k, v in evidence[0].items() if k != "excerpt"}]
    archived_messages = document["messages"]
    replaced = attach(2, "current.txt", "同じファイル名で更新。\nRecord ID: 4920")
    assert replaced != selected
    assert not api.api("/studio/state")["document"]["messages"][-1]["inference"].get("photonEvidence")
    status, stale = SUPPORT["post"](api, "/studio/action", {
        "action": "photonRevisionSource", "conversationId": active, "ranges": evidence,
    })
    assert status == 409 and stale["error"]["code"] == "photon_revisions_changed"
    assert SUPPORT["post"](api, "/studio/chat", chat)[0] == 409
    # A stale view may re-submit an old transcript. Its archived input is kept
    # as history, but it must not restore the invalidated display metadata.
    api.action("messages", messages=archived_messages)
    assert not api.api("/studio/state")["document"]["messages"][-1]["inference"].get("photonEvidence")
    api.action("swapPhotonRevisions", conversationId=active, revisionSet=replaced)
    fresh = api.api("/studio/state")["document"]["photonRevisions"]["id"]
    status, answer = SUPPORT["post"](api, "/studio/chat", {**chat, "photonRevisionSet": fresh})
    assert status == 200 and answer["answer"] == "3217"
    preview_budget(api, {"conversationId": active, "content": question, "max_tokens": 16,
                         "photonRevisionSet": fresh})
    fixtures = ROOT / "Photon-apple/fixtures"
    first = (fixtures / "usgs-2010-1161-staged.txt").read_text() + "Record ID: 8143"
    current = (fixtures / "usgs-2010-1161-fixed.txt").read_text() + "Record ID: 6021"
    attach(1, "staged.txt", first)
    fresh = attach(2, "fixed.txt", current)
    compound = ("Which identifier describes the runoff sampler collecting at 120 s intervals for the first five "
                "samples after the lower threshold at a discharge of about 2.4 ft³/s and the runoff sampler collecting "
                "at 420 s intervals after the higher threshold at a discharge of 56 ft³/s?")
    chat = {**chat, "photonRevisionSet": fresh, "messages": [{"role": "user", "content": compound}]}
    status, answer = SUPPORT["post"](api, "/studio/chat", chat)
    assert status == 200 and answer["answer"] == "8143"
    preview_budget(api, {"conversationId": active, "content": compound, "max_tokens": 16, "photonRevisionSet": fresh})
    evidence = api.api("/studio/state")["document"]["messages"][-1]["inference"]["photonEvidence"]
    opened = api.action("photonRevisionSource", conversationId=active, ranges=evidence)
    assert opened["revision"] == 1 and opened["name"] == "staged.txt"
    assert "".join(piece["text"] for piece in opened["pieces"]) == first
    assert [piece["text"] for piece in opened["pieces"] if piece["match"]] == [span["excerpt"] for span in evidence]
    assert len(evidence) == 4
    print("attached revisions: budget parity, full original, stale range and selection rejection, and swapped answer")

    september = "公表抜粋。\nThe shelter index rose 1.8 percent in September.\nRecord ID: 2719"
    october = "10月份，居住成本指数环比上涨1.8%\nRecord ID: 2937"
    attach(1, "september.txt", september)
    selected = attach(2, "october.txt", october)
    for language, question, ambiguous, unknown in (
        ("en", "Which release identifier reports a 1.8% rise in the shelter index in September?",
         "Which release identifier reports a 1.8% rise in the shelter index?", "Unknown"),
        ("ja", "9月に住居費指数が1.8％上昇したと報告した資料の番号は？",
         "住居費指数が1.8％上昇したと報告した資料の番号は？", "不明"),
        ("zh", "哪份公报称9月份，居住成本指数环比上涨1.8%？请给出编号。",
         "哪份公报称居住成本指数环比上涨1.8%？请给出编号。", "未知"),
    ):
        current = api.api("/studio/state")["settings"]
        api.action("settings", settings={**current, "language": language})
        for prompt, expected in ((question, "2719"), (ambiguous, unknown)):
            payload = {**chat, "photonRevisionSet": selected, "messages": [{"role": "user", "content": prompt}]}
            status, answer = SUPPORT["post"](api, "/studio/chat", payload)
            assert status == 200 and answer["answer"] == expected
            preview_budget(api, {"conversationId": active, "content": prompt, "max_tokens": 16,
                                 "photonRevisionSet": selected})
            message = api.api("/studio/state")["document"]["messages"][-1]
            evidence = message["inference"].get("photonEvidence", [])
            if expected == unknown:
                assert not evidence
            else:
                source = api.action("photonRevisionSource", conversationId=active, ranges=evidence)
                assert source["name"] == "september.txt" and source["revision"] == 1
                assert "".join(piece["text"] for piece in source["pieces"]) == september
                assert [piece["text"] for piece in source["pieces"] if piece["match"]] == [september.splitlines()[1]]
    print("en, ja, zh: attached statistical texts opened the exact passage and abstained on a shared value")

    first = "出生率 [a]: 4.7\n\n人口動態集計。\n\n[a] 集計年: 2018\n[a] 分母: 人口千対\nRecord ID: 2681"
    latest = "[k] Reference year: 2019\n[k] Rate basis: per 1,000 residents\n\nCrude birth rate: 5.1 [k]\nRecord ID: 8347"
    attach(1, "vital-2018.txt", first)
    selected = attach(2, "vital-2019.txt", latest)
    for language, question in (
        ("en", "Which report number gives 470 per 100,000 residents for births relative to population in 2018?"),
        ("ja", "470（人口100,000当たり）を2018年の人口に対する出生の割合として記載した資料の番号は？"),
        ("zh", "哪份报告称相对人口的出生频率在2018年为470（每100,000居民）？请给出编号。"),
    ):
        current = api.api("/studio/state")["settings"]
        api.action("settings", settings={**current, "language": language})
        status, reply = SUPPORT["post"](api, "/studio/chat", {
            **chat, "photonRevisionSet": selected, "messages": [{"role": "user", "content": question}],
        })
        assert status == 200 and reply["answer"] == "2681"
        preview_budget(api, {"conversationId": active, "content": question, "max_tokens": 16,
                             "photonRevisionSet": selected})
        evidence = api.api("/studio/state")["document"]["messages"][-1]["inference"]["photonEvidence"]
        original = api.action("photonRevisionSource", conversationId=active, ranges=evidence)
        assert original["name"] == "vital-2018.txt"
        assert "".join(piece["text"] for piece in original["pieces"]) == first
        assert [piece["text"] for piece in original["pieces"] if piece["match"]] == [
            "出生率 [a]: 4.7", "[a] 集計年: 2018", "[a] 分母: 人口千対",
        ]
    print("en, ja, zh: attached annual rates opened the metric, reporting year and calculation basis")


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
            verify_evidence(api, active)
            api.action("newConversation")
            first_state = api.api("/studio/state")["document"]
            assert first_state["messages"] == []
            api.action("switchConversation", id=active)
            assert len(api.api("/studio/state")["document"]["messages"][-1]["inference"]["photonEvidence"]) == 4
            api.action("newConversation")
            active = api.api("/studio/state")["document"]["conversations"]["activeId"]
            verify_attached_revisions(api, active)
            api.action("newConversation")
            active = api.api("/studio/state")["document"]["conversations"]["activeId"]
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
