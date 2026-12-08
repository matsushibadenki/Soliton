"""Replay labeled requests against authenticated baseline/candidate Photon workers on Metal."""
import argparse
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BASE = "402240eca58179564d526062354adcb9250e209a"
FILES = ("studio_worker.py", "photon.py", "run.py", "document_reading.py", "numeric_evidence.py")
# One record per language. Use both short and long documents; labels and answers
# are arbitrary facts, independent of the checkpoint's training cities.
DATA = {
    "en": ("Shift supervisor", "Reed", "Backup supervisor", "Lin",
           "Who is the shift supervisor?", "What is the backup supervisor?",
           "No unambiguous field value found.", "What yield percentage for Line 104?",
           "Dispatch record 89.\nThe confirmed destination is Bern.\nWhat is the final destination?", "Bern is the final destination."),
    "ja": ("夜間責任者", "水谷", "代理責任者", "安達",
           "夜間責任者は誰ですか？", "代理責任者は？",
           "項目の値を特定できません。", "Line 104の歩留まりは何パーセントですか？",
           "配送記録89。\n確定した配送先はベルンである。\n最終目的地はどこですか。", "最終目的地はベルンです。"),
    "zh": ("夜班负责人", "罗敏", "代理负责人", "林澄",
           "夜班负责人是谁？", "代理负责人是谁？",
           "无法确定该字段的值。", "Line 104的成品率是多少百分比？",
           "运输记录89。\n确认的目的地是伯尔尼。\n最终目的地是哪里？", "最终目的地是伯尔尼。"),
}


def cases(lang):
    key, value, alt, other, question, follow, unknown, numeric, dispatch, city = DATA[lang]
    record = f"{key}: {value}\n{alt}：{other}"
    long = "\n".join(f"Sensor {i}: {i*3}" for i in range(200)) + "\n" + record
    table = "Line | Yield (%)\n" + "\n".join(f"Line {i} | {i/2:.1f}" for i in range(24, 120))
    def user(text):
        return {"role": "user", "content": text}
    missing = {"en": "No unambiguous value found.", "ja": "該当する数値を特定できません。", "zh": "无法确定对应的数值。"}[lang]
    place_key, place, place_question = {
        "en": ("Display stand", "Annex M", "Where was the display stand?"),
        "ja": ("受け渡し場所", "南別館", "受け渡し場所はどこですか。"),
        "zh": ("交接点", "南厅", "交接点是哪里？"),
    }[lang]
    similar = "Line | Yield (%)\nLine 10 | 10.8\nLine 105 | 10.8"
    return [
        ("natural", [user(record + "\n" + question)], value),
        ("natural-long", [user(question + "\n" + long)], value),
        ("follow-up", [user(record), {"role": "assistant", "content": f"{alt}: 999"}, user(follow)], other),
        ("conflict", [user(record + f"\n{key}: 812\n" + question)], unknown),
        ("explicit-long", [user("/field " + key + "\n" + long)], value),
        ("numeric-table", [user(numeric + "\n" + table)], "52.0"),
        ("missing-row", [user(numeric + "\n" + similar)], missing),
        ("place", [user(f"{place_key}＝{place}"), user(place_question)], place),
        ("absent-field", [user(f"{place_key}＝{place}"), user(question)], unknown),
        ("dispatch", [user(dispatch)], city),
        ("dispatch-long", [user("\n".join(f"[{i}] ------------" for i in range(150)) + "\n" + dispatch)], city),
    ]


@contextmanager
def worker(folder, lang):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    key = secrets.token_hex(24)
    proc = subprocess.Popen([sys.executable, "-B", folder / "studio_worker.py", str(port), lang],
                            env={**os.environ, "SOLITON_PHOTON_KEY": key})
    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{port}" + path, data=data,
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return json.load(response)
    try:
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                if call("/health")["inference_ready"]:
                    break
            except OSError:
                time.sleep(.05)
        else:
            raise RuntimeError("Worker did not start")
        yield call
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def compare_decoder():
    from compare_reading_update import confirmation_prompts, prompts
    import mlx.core as mx
    from photon import Session
    from run import assistant_prompt, generate_reading_line, load

    model, _ = load(ROOT / "checkpoints/long-reading-fp16.safetensors")
    mx.eval(model.parameters())
    eager = model.reconstruct
    compiled = mx.compile(eager)
    # Exclude compilation and first-use kernel costs from warm latency.
    for transform in (eager, compiled):
        model.reconstruct = transform
        generate_reading_line(Session(model, [32] * 128), 64)
    timings = {"eager": [], "compiled": []}
    mismatches = []
    scores = {"eager": 0, "compiled": 0}
    for index, (case, text, expected, limit) in enumerate([*prompts(), *confirmation_prompts()]):
        ids = list(assistant_prompt(text, case.split("-")[0]).encode())
        if len(ids) + limit > 8192:
            continue
        answers = {}
        arms = [("eager", eager), ("compiled", compiled)]
        for name, transform in (arms if index % 2 == 0 else reversed(arms)):
            model.reconstruct = transform
            start = time.perf_counter_ns()
            answers[name] = generate_reading_line(Session(model, ids), limit)
            timings[name].append((time.perf_counter_ns() - start) / 1e6)
            scores[name] += answers[name] == expected.encode()
        if answers["eager"] != answers["compiled"]:
            mismatches.append(case)
    return dict(cases=len(timings["eager"]), mismatches=mismatches, correct=scores,
                median_ms={name:round(statistics.median(ms),3) for name,ms in timings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp)
        (old / "checkpoints").symlink_to(ROOT / "checkpoints")
        for name in FILES:
            (old / name).write_bytes(subprocess.check_output(["git", "show", f"{BASE}:Photon-apple/{name}"], cwd=ROOT))
        for lang in DATA:
            for variant in ("baseline", "candidate", "candidate", "baseline"):
                with worker(old if variant == "baseline" else ROOT, lang) as call:
                    suite = cases(lang)
                    for repetition in range(4):
                        for kind, messages, expected in suite:
                            start = time.perf_counter_ns()
                            reply = call("/v1/chat/completions", {"messages": messages, "max_tokens": 96})
                            elapsed = (time.perf_counter_ns() - start) / 1e6
                            if repetition:
                                rows.append(dict(language=lang, case=kind, version=variant, ms=round(elapsed,3),
                                                 answer=reply["choices"][0]["message"]["content"], expected=expected))
    summaries = []
    for lang in DATA:
        for kind, _, expected in cases(lang):
            item = dict(language=lang, case=kind, expected=expected)
            for version in ("baseline", "candidate"):
                runs = [r for r in rows if (r["language"], r["case"], r["version"]) == (lang, kind, version)]
                item[version] = dict(answers=sorted({r["answer"] for r in runs}), ms=[r["ms"] for r in runs])
            summaries.append(item)
    result = dict(baseline=BASE, hardware=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  checkpoint_sha256=hashlib.sha256((ROOT / "checkpoints/long-reading-fp16.safetensors").read_bytes()).hexdigest(),
                  candidate_sha256={name:hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  rows=summaries, decoder=compare_decoder())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Decoder", result["decoder"])
    for version in ("baseline", "candidate"):
        for kind, *_ in cases("en"):
            subset = [r for r in rows if (r["case"], r["version"]) == (kind,version)]
            print(version, kind, sum(r["answer"] == r["expected"] for r in subset), "/", len(subset),
                  round(statistics.median(r["ms"] for r in subset), 3), "ms")


if __name__ == "__main__":
    main()
