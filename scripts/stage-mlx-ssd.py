#!/usr/bin/env python3
"""Stage the opt-in SSD controller or its matched SSD-off control."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "output", "relay-patch"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--without-persistence", action="store_true",
                        help="apply the same relay patch without adding the SSD worker")
    args = parser.parse_args()
    source = args.controller.resolve(strict=True)
    destination = args.output.resolve()
    if destination.exists() or destination.is_relative_to(source):
        parser.error("Choose a new directory outside the source controller")
    if not args.without_persistence:
        if args.backend is None or args.store is None:
            parser.error("--backend and --store are required with SSD persistence")
        executable = args.store.resolve(strict=True)
        backend = args.backend.absolute()
        fingerprint = subprocess.check_output(
            [sys.executable, "-c",
             "from pathlib import Path; import sys; from vllm_apple.backend_fingerprint import "
             "fingerprint_backend; print(fingerprint_backend(Path(sys.argv[1])))",
             str(backend)], cwd=source, text=True,
        ).strip()
    patch = args.relay_patch.resolve(strict=True)
    activate = "    budget['main'](diagnostics=ledger.snapshot)"
    launcher = "vllm_apple/mlx_internal_spans.py"
    upstream = (source / launcher).read_text()
    if upstream.count(activate) != 1:
        parser.error("The controller lacks the reviewed internal-spans launcher")
    destination.mkdir(mode=0o700)
    shutil.copytree(source / "vllm_apple", destination / "vllm_apple",
                    ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["patch", "-p1", "--batch", "--forward", "-i", str(patch)],
                   cwd=destination, check=True)
    if args.without_persistence:
        return
    package = destination / "vllm_apple"
    for name in ("mlx_ssd_worker.py", "mlx_ssd_candidate.py", "prefix_cache_writes.py"):
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    with executable.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    settings = {
        "STORE_EXECUTABLE": str(executable),
        "STORE_SHA256": digest,
        "BACKEND_SHA256": fingerprint,
        "CACHE_ROOT": str(destination / "cache"),
        "QUOTA_MIB": 2048,
    }
    (package / "mlx_ssd_settings.py").write_text(
        "".join(f"{name} = {value!r}\n" for name, value in settings.items())
    )
    hook = ("    ssd = runpy.run_path(str(Path(__file__).with_name('mlx_ssd_worker.py')))\n"
            "    ssd['install'](server, cache)\n")
    (destination / launcher).write_text(upstream.replace(activate, hook + activate))


if __name__ == "__main__":
    main()
