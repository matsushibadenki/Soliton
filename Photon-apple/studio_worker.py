"""Private loopback adapter for Soliton's experimental byte-level reading engine."""

import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mlx.core as mx

from document_reading import report_answer
from photon import Session
from run import assistant_prompt, generate_reading_line, load

MODEL = "photon-long-reading-fp16"
CONTEXT = 8192
OUTPUT_LIMIT = 96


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
            self.reply(200, {"status": "ok", "inference_ready": True, "model": MODEL})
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
        answer = report_answer(messages, self.server.language)
        if answer is None:
            session = Session(self.server.model, list(prompt))
            result = generate_reading_line(session, limit)
            content = result.decode(errors="replace")
            finish = "length" if len(result) == limit else "stop"
        else:
            encoded = answer.encode()
            content = encoded[:limit].decode(errors="ignore")
            result = content.encode()
            finish = "length" if len(encoded) > limit else "stop"
        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(result),
            "total_tokens": len(prompt) + len(result),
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
    model, _ = load(Path(__file__).parent / "checkpoints/long-reading-fp16.safetensors")
    mx.eval(model.parameters())
    # Frozen checkpoint: this transform takes a tensor and creates only local caches.
    # Each chat still owns its attention caches and generates tokens sequentially.
    model.reconstruct = mx.compile(model.reconstruct)
    with HTTPServer(("127.0.0.1", int(sys.argv[1])), Reader) as server:
        server.model = model
        server.language = sys.argv[2]
        server.auth = ("Bearer " + os.environ.pop("SOLITON_PHOTON_KEY")).encode()
        server.serve_forever()
