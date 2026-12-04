"""Load the opt-in SSD candidate from an isolated managed controller."""

import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys


def digest_files(paths, root):
    result = {}
    for path in sorted(paths):
        with path.open("rb") as source:
            result[str(path.relative_to(root))] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def install(server, cache):
    directory = Path(__file__).parent
    settings = runpy.run_path(str(directory / "mlx_ssd_settings.py"))
    executable = Path(settings["STORE_EXECUTABLE"]).resolve(strict=True)
    with executable.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != settings["STORE_SHA256"]:
            raise ValueError("SSD store executable changed")
    if (importlib.metadata.version("mlx-lm") != "0.32.2"
            or os.environ.get("VLLM_APPLE_KV_CACHE_MIB") != "1536"
            or os.environ.get("VLLM_APPLE_ALLOCATOR_CACHE_MIB") != "512"):
        raise ValueError("SSD requires the reviewed MLX memory budgets and release")
    model = Path(sys.argv[sys.argv.index("--model") + 1]).resolve(strict=True)
    config = model / "config.json"
    if hashlib.sha256(config.read_bytes()).hexdigest() != (
        "41c1077a8a8b14f3e016c0000365aae99fb9eb128596c8378a178f717dca1640"
    ):
        raise ValueError("SSD requires the reviewed Gemma 2 model configuration")
    assets = [path for path in model.iterdir() if path.is_file()
              and path.suffix in {".json", ".model", ".txt", ".safetensors"}]
    package = Path(server.__file__).parent
    # The ordinary launcher separately binds the complete backend environment.
    identity = {
        "model": digest_files(assets, model),
        "tokenizer": digest_files([p for p in assets if p.suffix != ".safetensors"], model),
        "runtime": hashlib.sha256((
            digest_files(directory.rglob("*.py"), directory)
            + digest_files(package.rglob("*.py"), package)
            + settings["STORE_SHA256"]
            + settings["BACKEND_SHA256"]
        ).encode()).hexdigest(),
    }
    sys.path.insert(0, str(directory))
    try:
        from mlx_ssd_candidate import Gemma2SnapshotStore, install_serial_worker_hooks

        store = Gemma2SnapshotStore(
            settings["CACHE_ROOT"], executable, settings["QUOTA_MIB"] * 1024**2, identity, cache
        )
        install_serial_worker_hooks(server, importlib.import_module("mlx_lm.generate"), store)
    finally:
        sys.path.remove(str(directory))
