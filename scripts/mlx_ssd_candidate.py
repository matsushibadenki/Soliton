"""Storage boundary for the Gemma 2 / MLX-LM 0.32.2 qualification candidate."""

import hashlib
import io
import json
import os
from contextlib import closing
from pathlib import Path
import re
import select
import socket
import subprocess
import tempfile
import threading
import time

from prefix_cache_writes import CommittedPrefixes


class SnapshotPayload(io.RawIOBase):
    """Read only the safetensors payload of the already verified store entry."""

    name = "prefix.safetensors"

    def __init__(self, file, size, cancelled):
        super().__init__()
        self.file = file
        self.offset = file.tell()
        self.size = size
        self.cancelled = cancelled

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.tell(), io.SEEK_END: self.size}[whence]
        position = base + offset
        if not 0 <= position <= self.size:
            raise ValueError("Seek outside snapshot payload")
        self.file.seek(self.offset + position)
        return position

    def tell(self):
        return self.file.tell() - self.offset

    def readinto(self, buffer):
        if self.cancelled():
            raise ConnectionAbortedError("MLX snapshot restore cancelled")
        view = memoryview(buffer)[:self.size - self.tell()]
        return self.file.readinto(view)


class Gemma2SnapshotStore:
    FORMAT = "mlx-lm/0.32.2/gemma2-2b/exact-prefix-v1"
    CONTEXT = 4096

    def __init__(self, root, executable, quota, identity, cache_module):
        if set(identity) != {"model", "tokenizer", "runtime"} or any(
            not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
            for value in identity.values()
        ):
            raise ValueError("Expected model, tokenizer and runtime SHA-256 identities")
        if type(quota) is not int or not 64 * 1024**2 <= quota <= 4096 * 1024**2:
            raise ValueError("Expected a 64–4096 MiB disk quota")
        self.root = Path(root)
        if not self.root.is_absolute() or self.root.is_symlink():
            raise ValueError("Expected an absolute private cache directory")
        self.root.mkdir(mode=0o700, exist_ok=True)
        info = self.root.stat()
        if not self.root.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Expected an owner-only cache directory")
        self.executable = Path(executable).resolve(strict=True)
        self.quota = quota
        self.identity = dict(identity, format=self.FORMAT)
        self.cache = cache_module
        self.committed = CommittedPrefixes(self.root / "store")
        self.serialized_bytes = 0
        self.committed_bytes = 0

    def _key(self, tokens):
        if not 1 <= len(tokens) < self.CONTEXT:
            raise ValueError("Prefix must leave room for generation")
        encoded = json.dumps(tokens, separators=(",", ":")).encode()
        return dict(self.identity, prefix=hashlib.sha256(encoded).hexdigest())

    @staticmethod
    def _valid(state, count):
        return len(state) == 26 and all(layer.offset == count for layer in state)

    def _disk(self, action, folder, key, cancelled, channel=None):
        manifest = folder / "identity.json"
        manifest.write_text(json.dumps(key))
        if cancelled():
            return None
        command = [str(self.executable), str(self.root / "store"), str(self.quota),
                   action, str(manifest), str(channel.fileno()) if channel is not None
                   else str(folder / "state.safetensors")]
        if action == "put":
            # Let the atomic store finish its commit and release its lock.
            result = subprocess.run(command, capture_output=True, timeout=20, check=True)
            return json.loads(result.stdout)

        deadline = time.monotonic() + 20
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              pass_fds=(channel.fileno(),)) as child:
            try:
                while not cancelled():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, 20)
                    try:
                        output, _ = child.communicate(timeout=min(0.025, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                    if child.returncode != 0:
                        raise subprocess.CalledProcessError(child.returncode, command)
                    return json.loads(output)
                return None
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()

    def save(self, tokens, state, cancelled):
        key = self._key(tokens)
        if cancelled() or not self._valid(state, len(tokens)):
            return False
        if self.committed.unchanged(key["prefix"]):
            return False
        try:
            with tempfile.TemporaryDirectory(dir=self.root, prefix="stage-") as stage:
                folder = Path(stage)
                payload = folder / "state.safetensors"
                if sum(layer.nbytes for layer in state) >= self.quota:
                    return False
                self.cache.save_prompt_cache(str(payload), state, key)
                size = payload.stat().st_size
                self.serialized_bytes += size
                if cancelled() or size >= self.quota:
                    return False
                # A commit already in progress may finish. It contains only
                # the exact prefix and becomes visible atomically.
                receipt = self._disk("put", folder, key, cancelled)
                if receipt is None:
                    return False
                self.committed_bytes += size
                self.committed.remember(key["prefix"], receipt)
                return not cancelled()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return False

    def restore(self, tokens, cancelled):
        key = self._key(tokens)
        if cancelled():
            return None
        try:
            with tempfile.TemporaryDirectory(dir=self.root, prefix="stage-") as stage:
                folder = Path(stage)
                reader, sender = socket.socketpair(type=socket.SOCK_DGRAM)
                with reader, sender:
                    receipt = self._disk("open", folder, key, cancelled, sender)
                    if receipt is None:
                        return None
                    reader.setblocking(False)
                    marker, descriptors, flags, _ = socket.recv_fds(reader, 1, 1)
                    if marker != b"\x01" or len(descriptors) != 1 or flags & socket.MSG_CTRUNC:
                        for descriptor in descriptors:
                            os.close(descriptor)
                        return None
                    with os.fdopen(descriptors[0], "rb", buffering=0) as file:
                        if cancelled():
                            return None
                        with io.BufferedReader(SnapshotPayload(file, receipt["bytes"], cancelled)) as payload:
                            state, metadata = self.cache.load_prompt_cache(payload, return_metadata=True)
                            if metadata != key or not self._valid(state, len(tokens)):
                                return None
                            # MLX loads tensors lazily. Materialize while the verified descriptor is open.
                            self.cache.mx.eval([layer.state for layer in state])
                if cancelled() or metadata != key or not self._valid(state, len(tokens)):
                    return None
                self.committed.remember(key["prefix"], receipt)
                return state
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return None


class Gemma2RequestSnapshot:
    """One generation's disk state. The worker supplies its own cancel signal."""

    PREFILL_STEP = 512

    def __init__(self, store, input_tokens, output_reservation, cancelled):
        if (type(output_reservation) is not int or output_reservation < 1
                or not 2 <= len(input_tokens) <= store.CONTEXT - output_reservation):
            raise ValueError("Prompt and reserved output must fit 4,096 tokens")
        self.store = store
        self.input_tokens = tuple(input_tokens)
        self.prefix = self.input_tokens[:-1]
        self.cancelled = cancelled
        self.save_attempted = False

    def restore_on_ram_miss(self, ram_state, remaining):
        # A RAM hit is authoritative. Disk lookup is exact and leaves the
        # final prompt token for the normal decode transition.
        if ram_state is not None:
            reused = len(self.input_tokens) - len(remaining)
            # Skip a large write when RAM saves meaningful prefill and the new
            # suffix fits in one chunk. Incidental template matches still save.
            if reused >= self.PREFILL_STEP and len(remaining) <= self.PREFILL_STEP:
                self.save_attempted = True
            return ram_state, remaining
        if self.cancelled() or tuple(remaining) != self.input_tokens:
            return ram_state, remaining
        state = self.store.restore(self.prefix, self.cancelled)
        if state is None or self.cancelled():
            return ram_state, remaining
        self.save_attempted = True
        return state, list(self.input_tokens[-1:])

    def observe_prefill(self, state, processed, total):
        # The progress count is relative to the uncached suffix. The store
        # independently checks every absolute layer offset against the key.
        if self.save_attempted or total < 2 or processed != total - 1 or self.cancelled():
            return False
        self.save_attempted = True
        return self.store.save(self.prefix, state, self.cancelled)


def peer_disconnected(connection):
    """Check the private HTTP connection without consuming request data."""
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable) and connection.recv(
            1, socket.MSG_PEEK | socket.MSG_DONTWAIT
        ) == b""
    except BlockingIOError:
        return False
    except (OSError, ValueError):
        return True


def install_serial_worker_hooks(server, generation, store):
    """Install on a dedicated worker after validating the Gemma 2 launch profile."""
    expected = (
        "8d475058966cf90afcf8cb857f218c2b9dbc01ad1c506d9726de655a90d80723",
        "9d46803799f99d6fc7c35fff2d4357c79b1a25ae98cc63efeaaebeb50a7b5f33",
        "c96cb169fd5e0ec4584a162dd61dc62ab08ccdca03a9850f8a491ce6809145e6",
    )
    sources = (server, generation, store.cache)
    if any(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest
           for module, digest in zip(sources, expected, strict=True)):
        raise ValueError("SSD worker requires reviewed MLX-LM 0.32.2 sources")
    worker = server.ResponseGenerator
    handler = server.APIHandler
    lru = store.cache.LRUPromptCache
    local = threading.local()
    complete = handler.handle_completion
    single = worker._serve_single
    fetch = lru.fetch_nearest_cache
    insert = lru.insert_cache
    stream = server.stream_generate

    def completion(self, request, stop_words):
        # Capture the socket, not the handler. Only the live request may use it.
        connection = self.connection
        request._soliton_cancelled = lambda: peer_disconnected(connection)
        return complete(self, request, stop_words)

    def serve_single(self, item, generation_stream):
        cli = self.cli_args
        if (cli.prefill_step_size != 512 or cli.prompt_cache_bytes != 1536 * 1024**2
                or cli.draft_model is not None or cli.adapter_path is not None):
            # Preserve the upstream queue contract on a refused worker profile.
            item[0].put(ValueError("SSD requires the reviewed Gemma 2 worker profile"))
            return
        _, request, args = item
        try:
            local.cancelled = getattr(request, "_soliton_cancelled", None)
            local.reservation = args.max_tokens
            return single(self, item, generation_stream)
        finally:
            local.cancelled = None
            local.snapshot = None

    def fetch_cache(self, model, tokens):
        cancelled = getattr(local, "cancelled", None)
        if cancelled is None:
            return fetch(self, model, tokens)
        if cancelled():
            raise ConnectionAbortedError("MLX request cancelled")
        if len(tokens) < 2:
            return fetch(self, model, tokens)
        snapshot = Gemma2RequestSnapshot(store, tokens, local.reservation, cancelled)
        local.snapshot = snapshot
        state, remaining = snapshot.restore_on_ram_miss(*fetch(self, model, tokens))
        if cancelled():
            raise ConnectionAbortedError("MLX request cancelled")
        return state, remaining

    def stream_with_snapshot(*args, **kwargs):
        snapshot = getattr(local, "snapshot", None)
        if snapshot is None:
            yield from stream(*args, **kwargs)
            return
        original_progress = kwargs["prompt_progress_callback"]

        def progress(processed, total):
            snapshot.observe_prefill(kwargs["prompt_cache"], processed, total)
            if snapshot.cancelled():
                raise ConnectionAbortedError("MLX request cancelled")
            original_progress(processed, total)

        kwargs["prompt_progress_callback"] = progress
        with closing(stream(*args, **kwargs)) as tokens:
            for token in tokens:
                if snapshot.cancelled():
                    return
                yield token

    def insert_cache(self, *args, **kwargs):
        cancelled = getattr(local, "cancelled", None)
        if cancelled is None or not cancelled():
            return insert(self, *args, **kwargs)

    handler.handle_completion = completion
    worker._serve_single = serve_single
    # This candidate is a single-request worker. Bind both the cache state and
    # prefill callbacks to one queue item for the lifetime of the request.
    worker._is_batchable = lambda self, args: False
    lru.fetch_nearest_cache = fetch_cache
    lru.insert_cache = insert_cache
    server.stream_generate = stream_with_snapshot
