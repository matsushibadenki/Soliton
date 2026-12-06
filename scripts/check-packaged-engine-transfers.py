#!/usr/bin/env python3
"""Exercise exact prompt counting and one instruction retry in an arm64 Soliton.app."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import runpy
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROUTE = "/v1/chat/completions"
ALIASES = {"strata": "strata-gemma3", "inkling": "inkling-2-mini",
           "rwkv7": "rwkv7-g1m-1.5b", "ssd": "default_model"}
CONTEXTS = {"strata": 2048, "inkling": 4096, "rwkv7": 4096, "ssd": 512}
MESSAGES = (
    ("en", "The code is 42. Return only the digits of the code.", "42"),
    ("ja", "確認コードは43です。数字だけを返してください。", "43"),
    ("zh-CN", "验证码是44。请只回复数字。", "44"),
)
RETRY_CASES = (
    ("en", "The status update is complete. Say OK in a sentence.", "OK"),
    ("ja", "変更が完了しました。一文で確認してください。", "OK"),
    ("zh-CN", "更改已完成，请用一句话确认。", "OK"),
    ("en", "Reply with exactly READY.", "OK"),
    ("en", "Reply with exactly OK and nothing else.", "OK"),
    ("en", "Confirm by replying with OK followed by a period.", "OK"),
)
INKLING_CODE_CASES = (
    ("en", "The handoff code is 42. State the code in a complete sentence.", "42"),
    ("ja", "確認コードは43です。コードを文で伝えてください。", "43"),
    ("zh-CN", "验证码是44。请用一句话说明验证码。", "44"),
)
COPY_INSTRUCTIONS = {"en": "Copy this answer exactly:", "ja": "次の答えだけをそのまま出力：",
                     "zh-CN": "只原样输出以下答案："}


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def user(content):
    return {"role": "user", "content": content}


def json_request(client, route, body, *, authorized=True):
    request = Request(client.origin + route, json.dumps(body).encode(),
                      client.headers if authorized else {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, response.headers.get("x-soliton-output-retry"), json.load(response)
    except HTTPError as error:
        with error:
            return error.code, None, json.load(error)


def preview(client, body):
    # An SSE request can finish just before the gateway drops its inference guard.
    deadline = time.monotonic() + 1
    while True:
        status, _, value = json_request(client, "/studio/chat/budget", body)
        if status != 409 or value["error"].get("code") != "generation_in_progress":
            assert status == 200, (status, value)
            return value
        assert time.monotonic() < deadline, "Token preview remained busy"
        time.sleep(0.025)


def check_counts(client, profile, result):
    context = CONTEXTS[profile]
    maximum = 128 if profile == "inkling" else 32
    history = [user("Notebook A."), {"role": "assistant", "content": "OK"}]
    for language, content, expected in MESSAGES:
        client.action("messages", messages=history)
        current = client.api("/studio/state")["document"]
        request = {"conversationId": current["conversations"]["activeId"],
                   "content": content, "max_tokens": maximum}
        count = preview(client, request)
        assert count["fits"] and count["context"] == context and count["outputTokens"] == maximum
        body = dict(model=ALIASES[profile], messages=[user(content)], max_tokens=maximum,
                    temperature=0, stream=True, stream_options={"include_usage": True})
        reply = stream_chat(client, current, body)
        assert reply["usage"]["prompt_tokens"] == count["inputTokens"], (count, reply)
        result["counts"].append({"language": language, "inputTokens": count["inputTokens"],
                                 "outputReservation": maximum, "answer": reply["answer"],
                                 "expectedAnswer": expected, "answerMatched": reply["answer"] == expected})


def stream_chat(client, document, body):
    # Keep preview and generation on the same active conversation and explicit output budget.
    connection = HTTPConnection("127.0.0.1", client.port, timeout=120)
    answer, usage, finish, done = "", None, None, False
    payload = {**body, "conversationId": document["conversations"]["activeId"]}
    try:
        connection.request("POST", "/studio/chat", json.dumps(payload), client.headers)
        with connection.getresponse() as response:
            assert response.status == 200, (response.status, response.read(512))
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    continue
                frame = json.loads(data)
                assert "error" not in frame, frame
                usage = frame.get("usage") or usage
                for choice in frame.get("choices") or ():
                    answer += choice.get("delta", {}).get("content") or ""
                    finish = choice.get("finish_reason") or finish
    finally:
        connection.close()
    assert done and usage and finish, (answer, usage, finish)
    return {"answer": answer.strip(), "usage": usage, "finishReason": finish}


def check_boundary(client, profile):
    # Use the real counter to size one rendered prompt without generating search probes.
    context = CONTEXTS[profile]
    # Both sides of the Inkling boundary use the original template. A 64–128
    # request can intentionally change template when its prefixed form will not fit.
    reserve = 129 if profile == "inkling" else 16
    client.action("messages", messages=[])
    document = client.api("/studio/state")["document"]
    active = document["conversations"]["activeId"]
    low, high = 0, context
    while low <= high:
        size = (low + high) // 2
        content = "Reference notes:" + " sample" * size + "\nReturn only these digits: 42."
        draft = {"conversationId": active, "content": content, "max_tokens": reserve}
        measured = preview(client, draft)
        assert measured["context"] == context and measured["outputTokens"] == reserve
        count = measured["inputTokens"]
        if measured["fits"] and count == context - reserve:
            break
        if count is None or count > context - reserve:
            high = size - 1
        else:
            low = size + 1
    else:
        raise AssertionError(f"Could not build a {context}-token exact boundary")
    body = dict(model=ALIASES[profile], messages=[user(content)], max_tokens=reserve,
                temperature=0, stream=True, stream_options={"include_usage": True})
    status, _, refusal = json_request(client, "/studio/chat", {**body, "conversationId": active,
                                                               "max_tokens": reserve + 1})
    assert status == 422 and refusal["error"]["code"] == "context_length_exceeded", refusal
    assert client.api("/studio/state")["document"]["messages"] == []
    accepted = stream_chat(client, document, body)
    assert accepted["usage"]["prompt_tokens"] == count, accepted
    boundary = {"context": context, "inputTokens": count, "outputReservation": reserve,
                "plusOneStatus": status, "answer": accepted["answer"], "finishReason": accepted["finishReason"]}
    if profile == "ssd":
        # The shared endpoint counts before dispatch as well. It has no saved chat history.
        history = client.api("/studio/state")["document"]["messages"]
        shared = {**body, "stream": False, "seed": 0}
        shared.pop("stream_options")
        status, _, refusal = json_request(client, ROUTE, {**shared, "max_tokens": reserve + 1})
        assert status == 422 and refusal["error"]["code"] == "context_length_exceeded", refusal
        status, _, reply = json_request(client, ROUTE, shared)
        assert status == 200 and reply["usage"]["prompt_tokens"] == count, reply
        assert client.api("/studio/state")["document"]["messages"] == history
        boundary["sharedApi"] = {"inputTokens": count, "plusOneStatus": 422, "historyPreserved": True}
    return boundary


def check_retries(client, profile, rows):
    document = client.api("/studio/state")["document"]["messages"]
    cases = RETRY_CASES + INKLING_CODE_CASES if profile == "inkling" else RETRY_CASES
    for language, prompt, literal in cases:
        body = dict(model=ALIASES[profile], messages=[user(prompt)], temperature=0,
                    max_tokens=128 if profile == "inkling" else 64, stream=False)
        status, _, initial = json_request(client, ROUTE, body)
        assert status == 200, initial
        choice = initial["choices"][0]
        answer = choice["message"]["content"].strip()
        valid = choice["finish_reason"] == "stop" and answer == literal
        rule = {"one_of": [literal]}
        status, _, validation = json_request(client, ROUTE, {**body, "soliton_output_validation": rule})
        assert status == (200 if valid else 422), validation
        rule.update(retry_once=True, retry_language=language)
        status, retry, response = json_request(client, ROUTE, {**body, "soliton_output_validation": rule})
        row = {"language": language, "allowed": literal, "initialAnswer": answer, "initialFinish": choice["finish_reason"],
               "initialInputTokens": initial["usage"]["prompt_tokens"], "status": status, "retry": retry}
        instruction = COPY_INSTRUCTIONS[language] + "\n" + literal
        revised = {**body, "messages": [user(prompt + "\n\n" + instruction)]}
        if status == 200:
            assert retry == ("none" if valid else "instruction")
            row["answer"] = response["choices"][0]["message"]["content"].strip()
            assert row["answer"] == literal
            count_status, _, count = json_request(client, ROUTE + "/input_tokens", body if valid else revised)
            assert count_status == 200, count
            row["responseInputTokens"] = response["usage"]["prompt_tokens"]
            assert row["responseInputTokens"] == count.get("inputTokens", count.get("input_tokens"))
        else:
            assert not valid and status == 422 and "choices" not in response, response
            row["error"] = response["error"]["message"]
            assert row["error"] == "Model output failed validation", response
            if profile == "inkling" and choice["finish_reason"] == "stop":
                # Separate diagnostic request. Inspect the equivalent revised prompt
                # without weakening the shared endpoint's refusal to return invalid text.
                diagnostic_status, _, diagnostic = json_request(client, ROUTE, revised)
                assert diagnostic_status == 200, diagnostic
                completion = diagnostic["choices"][0]
                row["diagnosticRetryAnswer"] = completion["message"]["content"].strip()
                row["diagnosticRetryFinish"] = completion["finish_reason"]
                assert row["diagnosticRetryAnswer"] != literal or row["diagnosticRetryFinish"] != "stop", row
        rows.append(row)
    assert any(row["retry"] == "instruction" for row in rows), rows
    assert client.api("/studio/state")["document"]["messages"] == document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=ALIASES, required=True)
    for name in ("app", "settings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for verification")
    binary = args.app.resolve() / "Contents/MacOS/soliton"
    subprocess.run(["codesign", "--verify", "--deep", "--strict", args.app], check=True)
    assert "arm64" in subprocess.check_output(["lipo", "-archs", binary], text=True).split()
    settings = json.loads(args.settings.read_text())["settings"]
    assert not settings.get("mock")
    helper = runpy.run_path(str(Path(__file__).with_name("compare-managed-mlx-ssd.py")))
    args.output = args.output.resolve()
    args.output.mkdir(mode=0o700)
    result = {"profile": args.profile, "appSha256": digest(binary), "passed": False,
              "counts": [], "retries": []}
    try:
        with helper["gateway"](binary, settings, args.output, app_data=args.output / "app-data") as client:
            client.start(timeout=300)
            state = client.api("/studio/state")
            result["backend"] = state["backend"]
            result["runtimeRelease"] = (state["memoryTuning"]["active"] or {}).get("runtimeRelease")
            assert json_request(client, "/studio/chat/budget", {}, authorized=False)[0] == 401
            result["anonymousPreviewStatus"] = 401
            check_counts(client, args.profile, result)
            result["boundary"] = check_boundary(client, args.profile)
            if args.profile != "ssd":
                check_retries(client, args.profile, result["retries"])
            client.action("stop")
            assert client.api("/studio/state")["status"] == "offline"
        result["passed"] = True
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        with (args.output / "result.json").open("x") as report:
            json.dump(result, report, indent=2, ensure_ascii=False)
            report.write("\n")


if __name__ == "__main__":
    main()
