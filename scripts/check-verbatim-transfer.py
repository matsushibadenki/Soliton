"""Exercise source-checked quotations on an isolated, authenticated Soliton gateway."""

import argparse
import json
from pathlib import Path
import runpy
import tempfile

HERE = Path(__file__).parent
request = runpy.run_path(str(HERE / "check-packaged-engine-transfers.py"))[
    "json_request"
]
gateway = runpy.run_path(str(HERE / "compare-managed-mlx-ssd.py"))["gateway"]
ROUTE = "/v1/chat/completions"
CASES = (
    ("en", "Ticket Q-007.", "Quote my previous message verbatim. No introduction."),
    (
        "ja",
        "確認は007。",
        "直前の私の発言をそのまま引用してください。引用符は不要です。",
    ),
    ("zh-CN", "编号为007。", "请逐字引用我的上一条消息，不要加引号。"),
    ("en", "  007  ", "Reply with exactly 007, without spaces."),
)


def verify(client, model):
    rows = []
    for language, source, question in CASES:
        messages = [
            {"role": "user", "content": "419"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": source},
            {"role": "assistant", "content": "999"},
            {"role": "user", "content": question},
        ]
        body = dict(
            model=model, messages=messages, max_tokens=64, temperature=0, stream=False
        )
        status, _, control = request(client, ROUTE, body)
        assert status == 200, control
        baseline = control["choices"][0]
        rule = {
            "quote_previous_user": True,
            "retry_once": True,
            "retry_language": language,
        }
        status, retry, result = request(
            client, ROUTE, {**body, "soliton_output_validation": rule}
        )
        if status == 200:
            answer = result["choices"][0]["message"]["content"]
            assert answer == source and retry in ("none", "instruction"), (
                answer,
                retry,
            )
        else:
            assert (
                status == 422
                and "choices" not in result
                and result["error"]["message"] == "Model output failed validation"
            ), result
        rows.append(
            dict(
                language=language,
                source=source,
                initial=baseline["message"]["content"],
                finish=baseline["finish_reason"],
                status=status,
                retry=retry,
            )
        )
    assert request(client, ROUTE, body, authorized=False)[0] == 401
    for changes in ({"messages": [messages[-1]]}, {"stream": True}):
        assert (
            request(
                client, ROUTE, {**body, **changes, "soliton_output_validation": rule}
            )[0]
            == 400
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        with gateway(
            args.server.resolve(),
            json.loads(args.settings.read_text())["settings"],
            Path(tmp),
        ) as client:
            client.start(timeout=300)
            rows = verify(client, args.model)
            client.action("stop")
    args.output.write_text(
        json.dumps(dict(model=args.model, cases=rows), indent=2, ensure_ascii=False)
        + "\n"
    )
    print(args.model, [r["status"] for r in rows])
