"""Re-run both numeric-context plans with identical weights and fresh KV per query."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.generate import wired_limit
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import load_adapters

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "crates/studio-core/src"))
from knowledge_worker import (annotated_draft, fingerprint, generation_hint, literal_greedy,
                              short_decode_cache, table_abstention)


def generate(model, tokenizer, ids, hint):
    if len(ids) <= 128 or (hint or "").startswith("Copy exactly: "):
        return literal_greedy(model, tokenizer, ids, 16, hint, None)
    text = ""
    for result in stream_generate(model, tokenizer, prompt=list(ids), max_tokens=16,
                                  sampler=make_sampler(temp=0)):
        text += result.text
    return text, result.generation_tokens, result.finish_reason


def replay(source, folder, output, fiscal_short=False, japanese_tables=False):
    series = "fiscal" if fiscal_short else "period"
    files = ({"before": "notes-before1", "after": "notes-final"} if japanese_tables else
             {arm: f"{series}-{arm}" for arm in ("before", "after")})
    reports = {arm: json.loads((folder / f"{name}.json").read_text()) for arm, name in files.items()}
    sha = fingerprint(source)
    weights = folder / (files["before"] + ".json.adapter")
    adapter = hashlib.sha256((weights / "adapters.safetensors").read_bytes()).hexdigest()
    scale = json.loads((weights / "adapter_config.json").read_text())["lora_parameters"]["scale"]
    for report in reports.values():
        assert sha == report["source"]
        for name, version in report["versions"].items():
            assert importlib.metadata.version(name) == version
    mx.set_cache_limit(256 * 1024 * 1024)
    model, tokenizer = load(str(source))
    model = load_adapters(model, str(weights))
    model.eval()
    observations = []
    with short_decode_cache(mx), wired_limit(model):
        for lang in (("ja",) if japanese_tables else ("en", "ja", "zh")):
            jobs = {arm: report["locker-" + lang] for arm, report in reports.items()}
            prompts = jobs["before"]["prompts"]
            assert prompts == jobs["after"]["prompts"] and len(prompts) == (32 if fiscal_short or japanese_tables else 30)
            prepared = {}
            for arm, job in jobs.items():
                assert job["adapter"] == adapter and job["scale"] == scale
                assert job["decode"] == "gemma-literal-v1"
                plan = job["context"]
                raw = {"training": [{"prompt": ""} for _ in plan["training"]],
                       "evaluation": [{"prompt": q} for q in prompts]}
                prepared[arm] = annotated_draft(raw, plan)["evaluation"]
            if fiscal_short:
                assert all(q.startswith("<table") == (i >= 19) for i, q in enumerate(prompts))
                prompts = prompts[:19]
            indices = list(range(len(prompts)))
            if japanese_tables:
                hints = jobs["before"]["context"]["evaluation"]
                assert hints == jobs["after"]["context"]["evaluation"]
                indices = [i for i, q in enumerate(prompts)
                           if q.startswith("<table") and not table_abstention(hints[i])]
                assert len(indices) == 9
            for run in range(20 if japanese_tables else 4 if fiscal_short else 2):
                for i in indices:
                    prompt = prompts[i]
                    order = list(jobs) if (i + run) % 2 == 0 else list(reversed(jobs))
                    for arm in order:
                        job = jobs[arm]
                        mx.clear_cache()
                        mx.random.seed(0)
                        start = time.monotonic()
                        ids = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prepared[arm][i]["prompt"]}],
                            tokenize=True, add_generation_prompt=True, return_dict=False)
                        hint = job["context"]["evaluation"][i]
                        if japanese_tables:
                            hint = generation_hint(hint)
                        answer, tokens, finish = generate(model, tokenizer, ids, hint)
                        ms = round((time.monotonic() - start) * 1000, 2)
                        assert len(ids) == job["inputTokens"][i]
                        row = job["rows"][i]
                        same = (answer, tokens, finish != "stop") == (
                            row["answer"], job["tokens"][i], row["truncated"])
                        observations.append(dict(lang=lang, arm=arm, run=run, i=i, ms=ms,
                                                 table=prompt.startswith("<table"), same=same,
                                                 **({} if same else dict(answer=answer, finish=finish))))
                print(lang, run, flush=True)
    with output.open("x") as dest:
        json.dump(observations, dest, ensure_ascii=False, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    assert sys.argv[4:] in ([], ["--fiscal-short"], ["--japanese-tables"])
    replay(*(Path(p).resolve() for p in sys.argv[1:4]), fiscal_short="--fiscal-short" in sys.argv,
           japanese_tables="--japanese-tables" in sys.argv)
