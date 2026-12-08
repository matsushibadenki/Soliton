"""Offline text-chat worker for Photon with explicit MLX and CPU runtimes."""

import hmac
import json
import math
import os
import re
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

CPU = os.environ.get("SOLITON_PHOTON_RUNTIME") == "cpu"

TOKENIZER_OPTIONS = {"local_files_only": True, "trust_remote_code": False}
MAX_CONTEXT = 4096


def profile(directory):
    folder = Path(directory)
    if not folder.is_absolute() or not folder.is_dir():
        raise ValueError("Select an existing local chat model directory")
    config = json.loads((folder / "config.json").read_text())
    if config.get("model_file") or not any(folder.glob("model*.safetensors")):
        raise ValueError(
            "Expected local SafeTensors weights and a built-in text architecture"
        )
    index = folder / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(
            Path(name).name != name or not (folder / name).is_file() for name in shards
        ):
            raise ValueError("Missing local model shard")
    if CPU:
        from cpu_chat import configuration

        configuration(folder)
    else:
        from mlx_lm.utils import _get_classes

        _get_classes(config)
    context = config.get("max_position_embeddings")
    if type(context) is not int or context < 2:
        raise ValueError("The model does not declare a usable context length")
    return min(MAX_CONTEXT, context), config["model_type"]


def prompt_ids(tokenizer, messages, architecture):
    if (
        not isinstance(messages, list)
        or not messages
        or not all(
            isinstance(m, dict)
            and m.get("role") in ("system", "user", "assistant")
            and isinstance(m.get("content"), str)
            for m in messages
        )
        or messages[-1]["role"] != "user"
    ):
        raise ValueError("Expected a text conversation ending with a user message")
    if architecture == "gemma2" and messages[0]["role"] == "user":
        text = messages[-1]["content"]
        if re.search(r"[ぁ-ヿ]", text):
            instruction = "特に言語の指定がなければ、日本語で答えてください。"
        elif re.search(r"[一-鿿]", text):
            instruction = "请用简体中文回答，除非用户明确指定其他语言。"
        else:
            instruction = "Answer in the user's language unless they request a different language."
        messages = [{"role": "system", "content": instruction}, *messages]
    if architecture == "gemma2" and messages[0]["role"] == "system":
        i = 0
        while i < len(messages) and messages[i]["role"] == "system":
            i += 1
        if i >= len(messages) or messages[i]["role"] != "user":
            raise ValueError("Expected a user message after system instructions")
        prefix = "\n\n".join(m["content"] for m in messages[: i + 1])
        messages = [{"role": "user", "content": prefix}, *messages[i + 1 :]]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def inspect(directory):
    context, arch = profile(directory)
    if CPU:
        from cpu_chat import tokenizer_for

        tokenizer = tokenizer_for(directory)
    else:
        from mlx_lm.utils import load_tokenizer

        tokenizer = load_tokenizer(Path(directory), TOKENIZER_OPTIONS.copy())
    if not prompt_ids(tokenizer, [{"role": "user", "content": "Hello"}], arch):
        raise ValueError("Missing chat template")
    return {"path": directory, "context": context}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            return True
        self.reply(401, {"error": {"message": "Unauthorized"}})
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
                    "model": self.server.name,
                    "model_path": self.server.directory,
                    "runtime": "cpu" if CPU else "mlx",
                    "context": self.server.context,
                },
            )
        elif self.path == "/v1/models":
            self.reply(
                200,
                {
                    "object": "list",
                    "data": [{"id": self.server.name, "object": "model"}],
                },
            )
        else:
            self.reply(404, {"error": {"message": "Unknown route"}})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path not in ("/count", "/v1/chat/completions"):
            self.reply(404, {"error": {"message": "Unknown route"}})
            return
        if not self.server.lock.acquire(blocking=False):
            self.reply(409, {"error": {"message": "Photon generation is busy"}})
            return
        streaming = False
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2 * 1024 * 1024:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(size))
            if (
                not isinstance(body, dict)
                or body.get("model", self.server.name) != self.server.name
            ):
                raise ValueError("Expected the selected local chat model")
            limit = body.get("max_tokens", 256)
            if type(limit) is not int or limit <= 0:
                raise ValueError("Invalid output budget")
            ids = prompt_ids(
                self.server.tokenizer, body.get("messages"), self.server.arch
            )
            fits = len(ids) + limit <= self.server.context
            if self.path == "/count":
                self.reply(
                    200,
                    {
                        "inputTokens": len(ids),
                        "outputTokens": limit,
                        "context": self.server.context,
                        "fits": fits,
                    },
                )
                return
            if not fits:
                raise ValueError(
                    f"Input {len(ids)} plus output {limit} exceeds context {self.server.context}"
                )
            temp = body.get("temperature", 0)
            if type(temp) not in (int, float) or not math.isfinite(temp) or temp < 0:
                raise ValueError("Invalid temperature")
            chunks = []
            usage, finish = None, None

            def emit(fragment, count, reason):
                nonlocal streaming, usage, finish
                finish = reason
                usage = {
                    "prompt_tokens": len(ids),
                    "completion_tokens": count,
                    "total_tokens": len(ids) + count,
                }
                if body.get("stream"):
                    if not streaming:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        streaming = True
                    obj = {
                        "model": self.server.name,
                        "object": "chat.completion.chunk",
                        "usage": usage,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": fragment},
                                "finish_reason": reason,
                            }
                        ],
                    }
                    self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                    self.wfile.flush()
                else:
                    chunks.append(fragment)

            if CPU:
                from cpu_chat import generate

                generate(
                    self.server.model, self.server.tokenizer, ids, limit, temp, emit
                )
            else:
                from mlx_lm import stream_generate
                from mlx_lm.sample_utils import make_sampler

                for step in stream_generate(
                    self.server.model,
                    self.server.tokenizer,
                    ids,
                    max_tokens=limit,
                    sampler=make_sampler(temp=temp),
                ):
                    emit(step.text, step.generation_tokens, step.finish_reason)
            if streaming:
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.reply(
                    200,
                    {
                        "model": self.server.name,
                        "object": "chat.completion",
                        "usage": usage,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "".join(chunks),
                                },
                                "finish_reason": finish,
                            }
                        ],
                    },
                )
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if not streaming:
                self.reply(422, {"error": {"message": str(exc)}})
            else:
                print(f"Photon generation interrupted: {exc}", file=sys.stderr)
        finally:
            self.server.lock.release()


if __name__ == "__main__":
    if sys.argv[1] == "--inspect":
        found = []
        for directory in sys.argv[2:]:
            try:
                found.append(inspect(directory))
            except Exception:
                continue
        print(json.dumps(found))
    else:
        directory = sys.argv[2]
        context, arch = profile(directory)
        if CPU:
            from cpu_chat import load

            model, tokenizer = load(directory)
        else:
            from mlx_lm import load

            model, tokenizer = load(
                directory, tokenizer_config=TOKENIZER_OPTIONS.copy()
            )
        prompt_ids(tokenizer, [{"role": "user", "content": "Hello"}], arch)
        with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as server:
            server.auth = ("Bearer " + os.environ.pop("SOLITON_PHOTON_KEY")).encode()
            server.model, server.tokenizer = model, tokenizer
            server.context, server.arch = context, arch
            server.directory, server.name = directory, Path(directory).name
            server.lock = threading.Lock()
            server.serve_forever()
