#!/usr/bin/env python3
"""Compare Inkling OK retry policies through the same packaged Soliton gateway."""

import argparse
import json
import math
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import time


ROUTE = "/v1/chat/completions"
MODEL = "inkling-2-mini"
ACK = {
    "en": "Acknowledge the update. Reply only OK (two letters, no period).",
    "ja": "変更を確認し、英字2文字のOKだけを返してください。句読点は不要です。",
    "zh-CN": "确认更改，只回复两个字母 OK，不加句号。",
}
COPY = {"en": "Copy this answer exactly:", "ja": "次の答えだけをそのまま出力：", "zh-CN": "只原样输出以下答案："}
REPLAY_QUESTIONS = (
    ("Was the status update complete? Reply with 1 for complete or 2 for pending.", "1"),
    ("前の依頼では変更は完了済みでしたか？ 完了なら1、未完了なら2の数字だけで答えてください。", "1"),
    ("上一条消息说更改完成了吗？请只回答数字：已完成为1，未完成为2。", "1"),
    ("Which word did I originally request? Reply with 1 for READY or 2 for OK.", "1"),
    ("Which word did I originally request? Reply with 1 for READY or 2 for OK.", "2"),
    ("Did my original request ask for a period? Reply with 1 for yes or 2 for no.", "1"),
)
HOLDOUT = (
    ("en", "room", "The north room booking is at 15:00.",
     "Move the north room booking to 17:00. Confirm in one short sentence.",
     "What is the new hour of the north room booking? Reply with the two digits only.", "17"),
    ("ja", "room", "青い会議室の予約は10時です。",
     "青い会議室の予約を14時に変更してください。一文で確認してください。",
     "青い会議室の予約は何時に変更しましたか。数字だけを返してください。", "14"),
    ("zh-CN", "room", "东会议室预约在11点。",
     "把东会议室的预约改到16点。请用一句话确认。",
     "东会议室预约改到了几点？只回复两位数字。", "16"),
    ("en", "stock", "The north shelf has 31 units.",
     "Update the north shelf stock to 64 units. Acknowledge the update briefly.",
     "How many units are now on the north shelf? Reply with the digits only.", "64"),
    ("ja", "stock", "B棚の在庫は26個です。",
     "B棚の在庫を58個に更新してください。更新内容を短く確認してください。",
     "更新後のB棚の在庫は何個ですか。数字だけを返してください。", "58"),
    ("zh-CN", "stock", "C架的库存是32件。",
     "将C架的库存更新为76件。请简短确认更新。",
     "更新后C架的库存是多少件？只回复数字。", "76"),
    ("en", "handoff", "The afternoon handoff code is 24.",
     "Replace the afternoon handoff code with 83. Confirm the change politely.",
     "What is the current afternoon handoff code? Reply with the digits only.", "83"),
    ("ja", "handoff", "午後の引き継ぎコードは21です。",
     "午後の引き継ぎコードを75に変更してください。簡潔に確認してください。",
     "現在の午後の引き継ぎコードを数字だけで返してください。", "75"),
    ("zh-CN", "handoff", "晚班交接码原来是35。",
     "把晚班交接码换成69。请礼貌确认。",
     "现在的晚班交接码是多少？请只回复数字。", "69"),
    ("en", "pickup", "Parcel pickup was scheduled for bay 12.",
     "Change the parcel pickup location to bay 27. Give a brief confirmation.",
     "Which bay should the parcel be picked up from now? Reply with digits only.", "27"),
    ("ja", "pickup", "荷物の引き取り場所は12番です。",
     "荷物の引き取り場所を29番に変更してください。短く返答してください。",
     "変更後の荷物の引き取り場所は何番ですか。数字だけで答えてください。", "29"),
    ("zh-CN", "pickup", "取件窗口原来是18号。",
     "把取件窗口改为28号。请简短回复。",
     "现在应去几号窗口取件？只回复数字。", "28"),
)


def message(role, content):
    return {"role": role, "content": content}


def completion(messages, reserve):
    return {"model": MODEL, "messages": messages, "max_tokens": reserve,
            "temperature": 0, "seed": 0, "stream": False}


def cases(transfer):
    replay = []
    for index, ((language, prompt, literal), (question, expected)) in enumerate(
        zip(transfer["RETRY_CASES"], REPLAY_QUESTIONS, strict=True)
    ):
        assert literal == "OK"
        # Preserve the complete original request shape for the six replays.
        body = completion([message("user", prompt)], 128)
        del body["seed"]
        replay.append(("replay", f"replay-{index + 1}", language, body, question, expected))
    holdout = []
    for language, domain, original, update, question, expected in HOLDOUT:
        body = completion([message("user", original), message("assistant", "OK"),
                           message("user", update)], 64)
        holdout.append(("holdout", f"{language}-{domain}", language, body, question, expected))
    return replay + holdout


def collect(client, transfer, case, order):
    cohort, name, language, body, question, expected = case
    request = transfer["json_request"]
    status, _, raw = request(client, ROUTE, body)
    assert status == 200, raw
    initial = raw["choices"][0]
    initial_answer = initial["message"]["content"].strip()
    initial_valid = initial["finish_reason"] == "stop" and initial_answer == "OK"
    sample = {"cohort": cohort, "case": name, "language": language, "order": order,
              "inputTokens": raw["usage"]["prompt_tokens"], "initialAnswer": initial_answer,
              "initialFinish": initial["finish_reason"], "arms": {}}
    for arm in order:
        candidate = arm == "candidate"
        rule = {"one_of": ["OK"], "retry_once": True, "retry_language": language,
                "retry_acknowledgement": candidate}
        started = time.monotonic()
        status, retry, response = request(client, ROUTE, {**body, "soliton_output_validation": rule})
        elapsed = (time.monotonic() - started) * 1000
        accepted = status == 200
        row = {"status": status, "retry": retry, "completionMs": round(elapsed, 2), "valid": accepted}
        if accepted:
            choice = response["choices"][0]
            assert choice["message"]["content"].strip() == "OK" and choice["finish_reason"] == "stop"
            assert retry == ("none" if initial_valid else "constrained" if candidate else "instruction"), response
            revised = body
            if retry != "none":
                messages = list(body["messages"])
                instruction = ACK[language] if candidate else COPY[language] + "\nOK"
                messages[-1] = message("user", messages[-1]["content"] + "\n\n" + instruction)
                revised = {**body, "messages": messages}
            count_status, _, count = request(client, ROUTE + "/input_tokens", revised)
            assert count_status == 200 and count["fits"], count
            row["actualInputTokens"] = response["usage"]["prompt_tokens"]
            assert count["inputTokens"] == row["actualInputTokens"], (row, count)
            row["outputTokens"] = response["usage"]["completion_tokens"]
        else:
            assert status == 422 and response["error"]["message"] == "Model output failed validation", response
            assert not initial_valid and "choices" not in response
        sample["arms"][arm] = row

    for arm in reversed(order):
        # Use the original history in both arms. A rejected acknowledgement has
        # no live next turn. Supply the canonical OK only for the recall control.
        row = sample["arms"][arm]
        history = [*body["messages"], message("assistant", "OK"), message("user", question)]
        started = time.monotonic()
        status, _, response = request(client, ROUTE, completion(history, 64))
        elapsed = (time.monotonic() - started) * 1000
        assert status == 200, response
        answer = response["choices"][0]["message"]["content"].strip()
        correct = re.findall(r"[0-9]+", answer) == [expected]
        row["followup"] = {"history": "live" if row["valid"] else "canonical-control",
                           "expected": expected, "answer": answer, "correct": correct,
                           "completionMs": round(elapsed, 2)}
    return sample


def latency(values):
    return {"medianMs": round(statistics.median(values), 2),
            "p95Ms": sorted(values)[math.ceil(len(values) * 0.95) - 1]}


def summarize(samples):
    result = {}
    for cohort in ("replay", "holdout"):
        result[cohort] = {}
        for arm in ("baseline", "candidate"):
            rows = [sample["arms"][arm] for sample in samples if sample["cohort"] == cohort]
            live = [row for row in rows if row["followup"]["history"] == "live"]
            result[cohort][arm] = {"cases": len(rows), "formatMatches": len(live),
                                  "constrainedRetries": sum(row["retry"] == "constrained" for row in rows),
                                  "matchedWithoutRetry": sum(row["retry"] == "none" for row in rows),
                                  "followupCorrectFixedHistory": sum(row["followup"]["correct"] for row in rows),
                                  "liveFollowups": len(live),
                                  "liveFollowupCorrect": sum(row["followup"]["correct"] for row in live),
                                  "acknowledgementLatency": latency([row["completionMs"] for row in rows]),
                                  "followupLatency": latency([row["followup"]["completionMs"] for row in rows])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "settings", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for verification")
    executable = args.app.resolve() / "Contents/MacOS/soliton"
    subprocess.run(["codesign", "--verify", "--deep", "--strict", args.app], check=True)
    assert "arm64" in subprocess.check_output(["lipo", "-archs", executable], text=True).split()
    scripts = Path(__file__).resolve().parent
    transfer = runpy.run_path(str(scripts / "check-packaged-engine-transfers.py"))
    managed = runpy.run_path(str(scripts / "compare-managed-mlx-ssd.py"))
    settings = json.loads(args.settings.read_text())["settings"]
    assert settings["engine"] == "strata" and not settings["mock"]
    output = args.output.resolve()
    output.mkdir(mode=0o700)
    report = {"passed": False, "appSha256": transfer["digest"](executable), "samples": [],
              "scope": "Warm serial paired A/B-order comparison on b12600. HTTP wall times include rejections and retries."}
    try:
        with managed["gateway"](executable, settings, output, app_data=output / "app-data") as client:
            client.start(timeout=300)
            state = client.api("/studio/state")
            assert state["backend"] == "Inkling Metal (experimental)" and not state["inklingVision"]
            assert state["memoryTuning"]["active"]["runtimeRelease"] == "b12600"
            for index, case in enumerate(cases(transfer)):
                order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
                row = collect(client, transfer, case, order)
                report["samples"].append(row)
                print(row["case"], [(key, result["status"], result["retry"], result["followup"]["correct"])
                                    for key, result in row["arms"].items()], flush=True)
            assert client.api("/studio/state")["document"]["messages"] == state["document"]["messages"]
            client.action("stop")
        report["summary"] = summarize(report["samples"])
        report["passed"] = True
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        with (output / "result.json").open("x") as result:
            json.dump(report, result, indent=2, ensure_ascii=False)
            result.write("\n")


if __name__ == "__main__":
    main()
