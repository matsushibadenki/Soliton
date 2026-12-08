"""Private loopback adapter for Soliton's experimental byte-level reading engine."""

import codecs
import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


from document_reading import chat_answer
from run import assistant_prompt

MODEL = "photon-long-reading-fp16"
CONTEXT = 8192
OUTPUT_LIMIT = 96


UNREADABLE = {
    "ja": "配送先を読み取れませんでした。配送記録を確認してください。",
    "en": "I could not read the destination. Please check the dispatch record.",
    "zh": "未能读出目的地，请核对配送记录。",
}


def bounded_reply(text, limit):
    encoded = text.encode()
    # The budget counts bytes, but a visible reply must end at a character boundary.
    content = codecs.getincrementaldecoder("utf-8")().decode(
        encoded[:limit], final=False
    )
    return content, len(content.encode()), "length" if len(encoded) > limit else "stop"


def generated_reply(raw, limit, language):
    at_limit = len(raw) == limit
    try:
        content = codecs.getincrementaldecoder("utf-8")().decode(
            raw, final=not at_limit
        )
    except UnicodeDecodeError:
        return bounded_reply(UNREADABLE[language], limit)
    if "�" in content or any(ord(char) < 32 and char != "\t" for char in content):
        return bounded_reply(UNREADABLE[language], limit)
    return content, len(raw), "length" if at_limit else "stop"


class Reader(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, body, mime="application/json"):
        data = json.dumps(body).encode() if mime == "application/json" else body
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            return True
        self.reply(401, {"error": "Unauthorized"})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/health":
            self.reply(
                200,
                {
                    "status": "ok",
                    "inference_ready": True,
                    "model": MODEL,
                    "runtime": self.server.runtime,
                },
            )
        elif self.path == "/v1/models":
            self.reply(
                200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
            )
        else:
            self.reply(404, {"error": "Unknown route"})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            self.reply(404, {"error": "Unknown route"})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 256 * 1024:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or body.get("model", MODEL) != MODEL:
                raise ValueError("Expected " + MODEL)
            messages = body.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or not all(
                    isinstance(m, dict)
                    and m.get("role") in ("system", "user", "assistant")
                    and isinstance(m.get("content"), str)
                    for m in messages
                )
            ):
                raise ValueError("Photon requires text messages")
            text = "\n".join(m["content"] for m in messages).rstrip("\n") + "\n"
            prompt = assistant_prompt(text, self.server.language).encode()
            limit = body.get("max_tokens", 64)
            if type(limit) is not int or limit < 1:
                raise ValueError("Invalid output budget")
            limit = min(limit, OUTPUT_LIMIT)
            if len(prompt) + limit > CONTEXT:
                raise ValueError("Photon input and output exceed 8192 byte tokens")
        except (ValueError, UnicodeError) as exc:
            self.reply(422, {"error": {"message": str(exc)}})
            return
        answer = chat_answer(messages, self.server.language)
        if answer is None:
            raw = self.server.read_line(prompt, limit)
            content, used, finish = generated_reply(raw, limit, self.server.language)
        else:
            content, used, finish = bounded_reply(answer, limit)
        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": used,
            "total_tokens": len(prompt) + used,
        }
        if body.get("stream"):

            def event(delta, reason):
                return (
                    "data: "
                    + json.dumps(
                        {
                            "model": MODEL,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": reason}
                            ],
                            "usage": usage,
                        }
                    )
                    + "\n\n"
                )

            self.reply(
                200,
                (
                    event({"role": "assistant", "content": content}, None)
                    + event({}, finish)
                    + "data: [DONE]\n\n"
                ).encode(),
                "text/event-stream",
            )
        else:
            self.reply(
                200,
                {
                    "model": MODEL,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": usage,
                },
            )


if __name__ == "__main__":
    checkpoint = Path(__file__).parent / "checkpoints/long-reading-fp16.safetensors"
    runtime = os.environ.get("SOLITON_PHOTON_RUNTIME", "mlx")
    if runtime == "cpu":
        from cpu_reader import CpuReader

        read_line = CpuReader(checkpoint).reading_line
    else:
        import mlx.core as mx
        from photon import Session
        from run import generate_reading_line, load

        model, _ = load(checkpoint)
        mx.eval(model.parameters())
        model.reconstruct = mx.compile(model.reconstruct)

        def read_line(prompt, limit):
            return generate_reading_line(Session(model, list(prompt)), limit)

    with HTTPServer(("127.0.0.1", int(sys.argv[1])), Reader) as server:
        server.read_line = read_line
        server.runtime = runtime
        server.language = sys.argv[2]
        server.auth = ("Bearer " + os.environ.pop("SOLITON_PHOTON_KEY")).encode()
        server.serve_forever()
