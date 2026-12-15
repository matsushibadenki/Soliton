"""Compare two framed admission workers using the qualified backend Python.

Usage: python compare-token-history.py BEFORE_SOURCE AFTER_SOURCE MODEL
The report is written to stdout. Use a clean checkout for the baseline source.
"""
import hashlib
import json
import resource
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer


def fixture(tokenizer):
    def history(n, suffix):
        return [
            {"role": "user", "content": "The code is 42. " + "green leaf " * n},
            {"role": "assistant", "content": "42"},
            {"role": "user", "content": suffix},
        ]

    def count(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True,
                   add_generation_prompt=True, return_dict=False))

    low, high = 0, 4096
    while low < high:
        mid = (low + high + 1) // 2
        if count(history(mid, "Repeat the code.")) <= 4050:
            low = mid
        else:
            high = mid - 1
    cases = []
    for i in range(48):
        text = ["Repeat the code.", "番号だけ答えて。", "只回答编号。"][i % 3]
        messages = history(low, f"{text} ({i})")
        inputs = {"messages": messages, "max_tokens": 16,
                  "chat_template_kwargs": {"enable_thinking": bool(i % 2)}}
        expected = count(messages)
        assert 4000 <= expected <= 4080
        cases.extend([("edit", inputs, expected), ("repeat", inputs, expected)])
    return cases


def cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def trial(source, model, cases):
    times = {"edit": [], "repeat": []}
    started_cpu = cpu()
    with subprocess.Popen([sys.executable, "-I", "-u", "-c", source, str(model),
                           "--soliton-token-counter"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            for i, (kind, request, expected) in enumerate(cases):
                frame = (json.dumps({"id": i, "request": request}) + "\n").encode()
                start = time.perf_counter_ns()
                worker.stdin.write(frame)
                worker.stdin.flush()
                if not select.select([worker.stdout], [], [], 30)[0]:
                    raise TimeoutError("No token count within 30 seconds")
                reply = json.loads(worker.stdout.readline())
                elapsed = (time.perf_counter_ns() - start) / 1e6
                assert reply == {"id": i, "prompt_tokens": expected}
                if i >= 2:  # First edit and repeat prime both caches.
                    times[kind].append(elapsed)
            worker.stdin.close()
            assert worker.wait(timeout=10) == 0
        finally:
            if worker.poll() is None:
                worker.kill()
    return {"medianMs": {k: round(statistics.median(v), 3) for k, v in times.items()},
            "workerCpuMsIncludingStartup": round((cpu() - started_cpu) * 1000, 1)}


if __name__ == "__main__":
    before, after, model = map(Path, sys.argv[1:])
    sources = {"before": before.read_text(), "after": after.read_text()}
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    cases = fixture(tokenizer)
    print(json.dumps({
        "requestsPerWorker": len(cases),
        "inputRange": [min(x[2] for x in cases), max(x[2] for x in cases)],
        "sourceSha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "runs": [{"arm": arm, **trial(sources[arm], model, cases)}
                 for arm in ["before", "after", "after", "before"]],
    }, indent=2))
