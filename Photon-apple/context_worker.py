"""Private Soliton gateway for the experimental PHOTON evidence profile."""
import hashlib
import json
import os
import sys
from http.server import HTTPServer

from context_photon import CONTEXT, MODEL, Engine, prepare, temporal_patterns
from mlx_chat_worker import Handler

INPUT_GUIDANCE = {
    "en": "Send a JSON question, record and sources with unique revision numbers.",
    "ja": "question・record・sources を JSON で指定し、改訂番号を重複させないでください。",
    "zh": "请发送包含 question、record 和 sources 的 JSON，并使用唯一的版本号。",
}
OVER_BUDGET = {
    "en": "The input and reserved output exceed the context limit.",
    "ja": "入力と出力予約の合計がコンテキスト上限を超えています。",
    "zh": "输入与预留输出之和超出上下文上限。",
}


def response_ranges(answer, trace, sources):
    if len(trace) != 1 or trace[0].code != answer:
        return []
    spans = trace[0].locations
    if not 1 <= len(spans) <= 8:
        return []
    index = spans[0][0]
    if not 0 <= index < len(sources):
        return []
    record, revision, passage = sources[index]
    raw = passage.encode()
    digest = hashlib.sha256(raw).hexdigest()
    ranges = []
    end = size = 0
    for entry, start, stop in spans:
        if entry != index or not end <= start < stop <= len(raw):
            return []
        size += stop - start
        if size > 1024:
            return []
        try:
            raw[start:stop].decode()
        except UnicodeDecodeError:
            return []
        end = stop
        ranges.append({"record": record, "revision": revision, "sha256": digest, "startByte": start, "endByte": stop})
    return ranges


class EvidenceHandler(Handler):
    def do_POST(self):
        if not self.authorized():
            return
        if self.path not in ("/count", "/v1/chat/completions"):
            self.reply(404, {"error": {"message": "Unknown route"}})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 256 * 1024:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or body.get("model", MODEL) != MODEL:
                raise ValueError("Expected " + MODEL)
            messages = body.get("messages")
            if (not isinstance(messages, list) or not messages
                    or not isinstance(messages[-1], dict) or messages[-1].get("role") != "user"):
                raise ValueError("Expected a final user message with a JSON evidence request")
            output = body.get("max_tokens", 16)
            if type(output) is not int or output < 1:
                raise ValueError("Invalid output budget")
            selected_sources = [] if self.path != "/count" and body.get("soliton_include_evidence") is True else None
            evidence = prepare(messages[-1].get("content"), self.server.language, selected_sources=selected_sources)
            engine = self.server.engine
            sections = engine.encoder.sections(evidence)
            count = engine.count(sections)
            fits = count + output <= CONTEXT
            if self.path == "/count":
                self.reply(200, {"inputTokens": count, "outputTokens": output,
                                 "context": CONTEXT, "fits": fits})
                return
            if not fits:
                message = OVER_BUDGET.get(self.server.language, OVER_BUDGET["en"])
                self.reply(422, {"error": {"code": "context_length_exceeded", "message": message}})
                return
        except (ValueError, UnicodeError):
            guidance = INPUT_GUIDANCE.get(self.server.language, INPUT_GUIDANCE["en"])
            self.reply(422, {"error": {"message": guidance}})
            return

        try:
            trace = []
            answer = engine.answer(evidence, sections, reuse=self.server.reuse_sources, guarded=True,
                                   on_evidence=trace.append if selected_sources is not None else None)
            used = len(answer.encode())
        except Exception as error:
            print(f"PHOTON evidence readout failed: {error}", file=sys.stderr)
            self.reply(500, {"error": {"message": "PHOTON evidence readout failed"}})
            return
        finish = "stop"
        if used > output:
            # A prefix of a record identifier can designate a different record.
            answer, used, finish = "", 0, "length"
        ranges = response_ranges(answer, trace, selected_sources) if finish == "stop" and selected_sources else []
        metadata = {"soliton_evidence": ranges} if ranges else {}
        usage = {"prompt_tokens": count, "completion_tokens": used, "total_tokens": count + used}
        if not body.get("stream"):
            self.reply(200, {"model": MODEL, "object": "chat.completion", "usage": usage, **metadata,
                             "choices": [{"index": 0, "finish_reason": finish,
                                          "message": {"role": "assistant", "content": answer}}]})
            return

        def event(delta, reason, metrics=None, extra=None):
            return "data: " + json.dumps({
                "model": MODEL, "object": "chat.completion.chunk", "usage": metrics,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                **(extra or {}),
            }, ensure_ascii=False) + "\n\n"

        stream = (event({"role": "assistant", "content": answer}, None)
                  + event({}, finish, usage, metadata) + "data: [DONE]\n\n").encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(stream)))
            self.end_headers()
            self.wfile.write(stream)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    engine = Engine()
    temporal_patterns()
    with HTTPServer(("127.0.0.1", int(sys.argv[1])), EvidenceHandler) as server:
        server.auth = ("Bearer " + os.environ.pop("SOLITON_PHOTON_KEY")).encode()
        server.name = server.directory = MODEL
        server.context = CONTEXT
        server.engine = engine
        server.language = sys.argv[2]
        server.reuse_sources = os.environ.get("SOLITON_PHOTON_EVIDENCE_REUSE") == "1"
        server.serve_forever()
