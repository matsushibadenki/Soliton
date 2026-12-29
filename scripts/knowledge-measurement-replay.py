"""Replay the paired reports in both orders, with one warm local model."""
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.generate import wired_limit
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import load_adapters, remove_lora_layers

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "crates/studio-core/src"))
from knowledge_worker import copy_proposal, fingerprint, literal_greedy, short_decode_cache, short_greedy


def generate(model, tokenizer, ids, suffix, decoder):
    if decoder == "gemma-literal-v1":
        return literal_greedy(model, tokenizer, ids, 16, suffix, None)
    if decoder == "gemma-short-v2":
        return short_greedy(model, tokenizer, ids, 16, copy_proposal(suffix, tokenizer))
    assert decoder == "stream"
    text = ""
    for result in stream_generate(model, tokenizer, prompt=list(ids), max_tokens=16,
                                  sampler=make_sampler(temp=0)):
        text += result.text
    return text, result.generation_tokens, result.finish_reason


def replay(source, weights, output, signs=False):
    # The four available adapters cover only the original 150 prompts.
    series = "signs" if signs else "measurements"
    reports = {arm: json.loads((root / "docs/evaluation" /
                f"knowledge-{series}-{arm}-20261229.json").read_text())
               for arm in ("before", "after")}
    original = fingerprint(source)
    for report in reports.values():
        assert original == report["source"]
        for name, version in report["versions"].items():
            assert importlib.metadata.version(name) == version
    mx.set_cache_limit(256 * 1024 * 1024)
    model, tokenizer = load(str(source))
    observations = []
    for field in ("optics", "print", "rain", "venue"):
        path = weights / field
        sha = hashlib.sha256((path / "adapters.safetensors").read_bytes()).hexdigest()
        for lang in ("en", "ja", "zh"):
            name = field + "-" + lang
            for arm in ("before", "after", "after", "before"):
                job = reports[arm][name]
                assert sha == job["adapter"]
                config = json.loads((path / "adapter_config.json").read_text())
                config["lora_parameters"]["scale"] = job["scale"]
                with tempfile.TemporaryDirectory() as temp:
                    folder = Path(temp)
                    shutil.copyfile(path / "adapters.safetensors", folder / "adapters.safetensors")
                    (folder / "adapter_config.json").write_text(json.dumps(config))
                    model = load_adapters(model, temp)
                    model.eval()
                    suffixes = job["context"]["evaluation"]
                    queries = [tokenizer.apply_chat_template(
                        [{"role": "user", "content": p + ("\n" + s if s else "")}],
                        tokenize=True, add_generation_prompt=True, return_dict=False)
                        for p, s in zip(job["prompts"], suffixes, strict=True)]
                    decoder = job["decode"]
                    mx.clear_cache()
                    ms = []
                    with contextlib.ExitStack() as stack:
                        if decoder != "stream":
                            stack.enter_context(short_decode_cache(mx))
                            stack.enter_context(wired_limit(model))
                        for i, ids in enumerate(queries):
                            mx.random.seed(0)
                            start = time.monotonic()
                            text, tokens, finish = generate(model, tokenizer, ids, suffixes[i], decoder)
                            ms.append(round((time.monotonic() - start) * 1000))
                            row = job["rows"][i]
                            assert (text, tokens, finish != "stop") == (
                                row["answer"], job["tokens"][i], row["truncated"]), (name, i, arm, text)
                    observations.append({"job": name, "arm": arm, "ms": ms})
                    model = remove_lora_layers(model)
            print(name, flush=True)
    with output.open("x") as destination:
        json.dump(observations, destination, indent=2)
        destination.write("\n")


if __name__ == "__main__":
    assert sys.argv[4:] in ([], ["--signs"])
    replay(*(Path(p).resolve() for p in sys.argv[1:4]), signs="--signs" in sys.argv)
