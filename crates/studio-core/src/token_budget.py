"""Local text token counting only; no weights, downloads or remote model code."""
from collections import OrderedDict
import hashlib
import json
import os
import stat
import sys
from pathlib import Path


def stamp():
    # Tokenizer files cannot silently change under a reused object. No weights read.
    entries = []
    pending = [(sys.argv[1], "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as children:
            for child in children:
                relative = prefix + child.name
                if child.is_dir(follow_symlinks=False):
                    pending.append((child.path, relative + "/"))
                    continue
                try:
                    info = child.stat()
                except FileNotFoundError:
                    if child.is_symlink():
                        # Like pathlib's is_file, ignore dangling symlinks.
                        continue
                    raise
                if stat.S_ISREG(info.st_mode):
                    entries.append((relative, info.st_dev, info.st_ino, info.st_size,
                                    info.st_mtime_ns, info.st_ctime_ns))
    return tuple(sorted(entries))


def qualified_tokenizer(root):
    """Exact, measured Gemma serialization only; all other files use AutoTokenizer.

    This is an implementation allowlist, not backend compatibility evidence.
    Startup evidence/version checks and per-request file stamps remain mandatory.
    No optional dependency probes are patched or disabled.
    """
    import hashlib
    from importlib.metadata import version
    expected = {
        "tokenizer.json": "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922",
        "tokenizer_config.json": "f3a9ecd05833ba49de8432fff27b66bb061ad6a69d17df158de03dc07420e02a",
        "tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
        "special_tokens_map.json": "db82f8bd9b25d14f9c788e6bde64de84d42f1c2538f1c245ba6cb3e872d14b18",
    }
    names = set(expected) | {"README.md", "config.json", "model.safetensors", "model.safetensors.index.json", ".git", ".gitattributes"}
    if not {p.name for p in root.iterdir()} <= names or not set(expected) <= {p.name for p in root.iterdir()}:
        return None
    if tuple(version(p) for p in ("transformers", "tokenizers", "jinja2")) not in {
        ("5.19.0", "0.23.3", "3.1.6"),
        ("5.20.2", "0.23.3", "3.1.6"),
        ("5.22.2", "0.23.3", "3.1.6"),
    }:
        return None
    for name, digest in expected.items():
        with (root / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                return None
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from jinja2.exceptions import TemplateError
    config = json.loads((root / "tokenizer_config.json").read_text())
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    def raise_exception(message):
        raise TemplateError(message)
    environment.globals["raise_exception"] = raise_exception
    template = environment.from_string(config["chat_template"])
    backend = Tokenizer.from_file(str(root / "tokenizer.json"))

    class QualifiedGemma:
        # One worker, one immutable tokenizer. Keep only a length, digest and count.
        history = None

        def render(self, messages, add_generation_prompt):
            # Exact pinned template uses only messages, bos_token and generation flag.
            # enable_thinking/tools are unused by this template, just as upstream.
            return template.render(messages=messages, bos_token=config["bos_token"],
                                   add_generation_prompt=add_generation_prompt)

        def apply_chat_template(self, messages, **kwargs):
            text = self.render(messages, kwargs["add_generation_prompt"])
            return backend.encode(text, add_special_tokens=False).ids

        def count_chat(self, messages, *, enable_thinking=None):
            text = self.render(messages, True)
            # In the pinned vocabulary this literal is an unnormalized added
            # token with no whitespace stripping. No BPE merge crosses it.
            marker = "<start_of_turn>user\n"
            minimum = 4096  # Avoid a second encoder call on short histories.
            if len(messages) >= 3 and len(text) >= minimum:
                cut = text.rfind(marker)
                if cut >= minimum:
                    previous = 0
                    count = 0
                    if self.history is not None:
                        offset, digest, saved_count = self.history
                        if (offset <= cut and text.startswith(marker, offset)
                                and hashlib.sha256(text[:offset].encode()).digest() == digest):
                            previous, count = offset, saved_count
                    if previous != cut:
                        # Both ends are tokenizer boundaries. Advance the saved
                        # count so later turns only tokenize the newest interval.
                        count += len(backend.encode(text[previous:cut], add_special_tokens=False))
                        self.history = cut, hashlib.sha256(text[:cut].encode()).digest(), count
                    return count + len(backend.encode(text[cut:], add_special_tokens=False))
            return len(backend.encode(text, add_special_tokens=False))

        def encode(self, prompt):
            # Match the pinned Transformers 5 Gemma implementation: raw input
            # uses the serialized BOS postprocessor, regardless of config flag.
            return backend.encode(prompt, add_special_tokens=True).ids

    return QualifiedGemma()


before = stamp()
tokenizer = qualified_tokenizer(Path(sys.argv[1]))
# Only the pinned deterministic template can safely reuse a count.
cacheable = tokenizer is not None
if tokenizer is None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
if stamp() != before:
    raise RuntimeError("tokenizer files changed during load")


# Per worker, retain only fixed-size digests and integer metadata.
counts = OrderedDict()
COUNT_CACHE_ENTRIES = 128


def count(request):
    if stamp() != before:
        raise RuntimeError("tokenizer files changed; restart and revalidate")
    if "messages" in request:
        inputs = {"messages": request["messages"],
                  "chat_template_kwargs": request.get("chat_template_kwargs", {})}
    else:
        inputs = {"prompt": request["prompt"]}
    key = (hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).digest()
           if cacheable else None)
    cached = counts.get(key) if key is not None else None
    if cached is None and cacheable and "messages" in inputs:
        cached = tokenizer.count_chat(inputs["messages"], **inputs["chat_template_kwargs"])
    if cached is None:
        if "messages" in inputs:
            tokens = tokenizer.apply_chat_template(
                inputs["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
                tools=None, **inputs["chat_template_kwargs"]
            )
        else:
            tokens = tokenizer.encode(inputs["prompt"])
        if not isinstance(tokens, list) or not all(type(token) is int for token in tokens):
            raise RuntimeError("invalid tokenizer result")
        cached = len(tokens)
    if stamp() != before:
        raise RuntimeError("tokenizer files changed during count")
    if key is not None:
        counts[key] = cached
        counts.move_to_end(key)
        if len(counts) > COUNT_CACHE_ENTRIES:
            counts.popitem(last=False)
    return cached


if "--soliton-token-counter" in sys.argv:
    from jinja2.exceptions import TemplateError

    while True:
        line = sys.stdin.buffer.readline(2 * 1024 * 1024 + 1)
        if not line:
            break
        if len(line) > 2 * 1024 * 1024 or not line.endswith(b"\n"):
            raise RuntimeError("invalid frame")
        frame = json.loads(line)
        try:
            result = {"id": frame["id"], "prompt_tokens": count(frame["request"])}
        except TemplateError as exc:
            # Chat templates explicitly raise this base exception for unsupported
            # conversation roles or order. Syntax/runtime faults remain fatal.
            if type(exc) is not TemplateError or "messages" not in frame["request"]:
                raise
            if stamp() != before:
                raise RuntimeError("tokenizer files changed during count") from None
            result = {"id": frame["id"], "error": "chat_template_rejected"}
        print(json.dumps(result), flush=True)
        del frame, result, line
else:
    print(json.dumps({"prompt_tokens": count(json.load(sys.stdin))}))
