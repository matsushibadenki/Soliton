"""Train and compare inline and independent PHOTON evidence on fixed revision questions."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import resource
import statistics
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from context_photon import BASE, CONTEXT, TERMS, Engine, Encoder, KINDS, Readout, UNAVAILABLE, checkpoint_digest, prepare

TRAIN_QUESTIONS = {
    "en": (("What was the original code?", "Give the first number.", "Which ID was initially assigned?", "Before the update, which code was recorded?"),
           ("What is the current code?", "Give the latest number.", "Which ID is assigned now?", "After the update, which code is in force?")),
    "ja": (("当初の番号を教えて。", "初回の番号は何ですか？", "最初に登録された番号は？", "変更前の番号を答えてください。"),
           ("現在の番号を教えて。", "最新の番号は何ですか？", "今登録されている番号は？", "変更後の番号を答えてください。")),
    "zh": (("原来的编号是什么？", "给出最初的编号。", "首次登记了哪个号码？", "改动之前的号码是多少？"),
           ("当前的编号是什么？", "给出最新的编号。", "现在登记的是哪个号码？", "改动之后的号码是多少？")),
}
TEST_QUESTIONS = {
    "en": (("The intake form needs the number we started with.", "Which code appeared in the initial log?", "Look up the pre-update number."),
           ("Use the number that is valid today.", "Which code appears in the updated log?", "Look up the post-update number.")),
    "ja": (("最初の受付票に載っていた番号を知りたい。", "当初使っていた番号を確認したい。", "更新より前の控えにある番号は？"),
           ("いま有効な番号を確認したい。", "現行の台帳を照会して番号を教えて。", "更新済みの控えにある番号は？")),
    "zh": (("取出第一次记录的编号。", "初次填表时用了哪个号码？", "我要核对更新以前的编号。"),
           ("请查一下目前有效的编号。", "更新后的表上写了什么号码？", "现在要用哪一个登记号？")),
}
RECORDS = {
    "en": ("The assigned code is {code}.", "The clerk wrote {code} in the register.",
           "A separate shift reviewed the entry. ", "The log does not show a number."),
    "ja": ("割り当て番号は{code}です。", "受付担当者は台帳に{code}と記した。",
           "別の担当者が記録を照合しました。", "台帳には番号が記載されていません。"),
    "zh": ("分配的编号是{code}。", "登记员在清册上写下了{code}。",
           "另一班工作人员复核了记录。", "清册没有写明编号。"),
}
KINDS_OF_CASE = ("first", "current", "missing-record", "missing-code")


def cases(held_out):
    rng = np.random.default_rng(8861 if held_out else 172)
    wording = TEST_QUESTIONS if held_out else TRAIN_QUESTIONS
    count = 24 if held_out else 48
    for language in wording:
        train, test, filler, absent = RECORDS[language]
        for index in range(count):
            first, current, distractor = [f"{n:04d}" for n in rng.choice(10000, 3, replace=False)]
            intent = index % 2
            question = wording[language][intent][index // 2 % len(wording[language][intent])]
            category = KINDS_OF_CASE[intent]
            pattern = test if held_out else train
            text = filler * ((0, 4, 16, 24)[index // 6] if held_out else index % 7)
            passages = [(7, first), (31, current)]
            if index % (8 if held_out else 6) == 5:
                category = "missing-record"
            elif index % (8 if held_out else 6) == 6:
                category = "missing-code"
                passages[intent] = (passages[intent][0], None)
            sources = [
                {"record": "Target", "revision": version,
                 "text": text + (pattern.format(code=code) if code is not None else absent)}
                for version, code in passages if category != "missing-record"
            ]
            sources += [
                {"record": "Target", "revision": 19, "text": pattern.format(code=distractor)},
            ] if category != "missing-record" else []
            sources.append({"record": "Other", "revision": 42, "text": pattern.format(code=distractor)})
            rng.shuffle(sources)
            answer = UNAVAILABLE[language] if category.startswith("missing") else (first, current)[intent]
            yield category, {"language": language, "question": question, "record": "Target", "sources": sources}, answer


def training_features(encoder, kind):
    features, labels = [], []
    for category, case, answer in cases(False):
        request = prepare(json.dumps(case, ensure_ascii=False))
        inputs = encoder.features(request, encoder.sections(request), kind)
        mx.eval(inputs)
        features.append(inputs)
        labels.append(next((
            i + 1 for i, (role, _) in enumerate(request[1])
            if role[0 if category == "first" else 1] and answer != UNAVAILABLE[request[2]]
        ), 0))
    return tuple(mx.stack(xs) for xs in zip(*features, strict=True)), mx.array(labels)


def fit_readout(width, features, targets, *, seed=23):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = Readout(width)
    optimizer = optim.Adam(learning_rate=0.003)

    def loss(model, inputs, target):
        return nn.losses.cross_entropy(model(*inputs), target, reduction="mean")

    grad = nn.value_and_grad(model, loss)
    for _ in range(260):
        pick = mx.array(rng.integers(len(targets), size=24).tolist())
        value, grads = grad(model, tuple(x[pick] for x in features), targets[pick])
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, value)
    return model, value.item()


def fit(directory):
    directory.mkdir(parents=True, exist_ok=True)
    encoder = Encoder()
    for kind in KINDS:
        features, targets = training_features(encoder, kind)
        model, loss = fit_readout(encoder.width, features, targets)
        tensors = dict(tree_flatten(model.parameters()))
        mx.save_safetensors(str(directory / f"{kind}.safetensors"), tensors, metadata={
            "format": "soliton-photon-evidence-v1", "kind": kind,
            "base_sha256": checkpoint_digest(BASE),
        })
        print(f"{kind}: training cross-entropy {loss:.4f}", flush=True)


def measure(kind, weights, reverse, guarded):
    engine = Engine(weights, kind)
    rows = list(cases(True))
    for _, row, _ in rows[:2]:
        request = prepare(json.dumps(row, ensure_ascii=False))
        engine.answer(request, engine.encoder.sections(request), guarded=guarded)
    observed = []
    for index in (reversed(range(len(rows))) if reverse else range(len(rows))):
        category, row, expected = rows[index]
        payload = json.dumps(row, ensure_ascii=False)
        mx.reset_peak_memory()
        started = time.perf_counter_ns()
        request = prepare(payload)
        sections = engine.encoder.sections(request)
        count = engine.count(sections)
        assert count + 16 <= CONTEXT
        answer = engine.answer(request, sections, guarded=guarded)
        elapsed = time.perf_counter_ns() - started
        observed.append({
            "case": index, "language": row["language"], "category": category, "expected": expected,
            "answer": answer, "inputBytes": count, "elapsedMs": round(elapsed / 1e6, 4),
            "mlxPeakBytes": mx.get_peak_memory(),
        })
    return {"cases": observed, "rssPeakBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def measure_reuse(weights):
    """Keep both requests on the learned path so the cache is exercised."""
    engine = Engine(weights)
    rows = list(cases(True))
    result = {lang: {"full": [], "reused": []} for lang in TEST_QUESTIONS}
    for index, (category, case, _) in enumerate(rows):
        if category == "missing-record":
            continue
        language = case["language"]
        original = prepare(json.dumps(case, ensure_ascii=False))
        changed = dict(case, question=TEST_QUESTIONS[language][1 - index % 2][0])
        follow_up = prepare(json.dumps(changed, ensure_ascii=False))
        engine.answer(original, engine.encoder.sections(original), reuse=True)
        pair = {}
        for mode in (("full", "reused") if index % 2 else ("reused", "full")):
            started = time.perf_counter_ns()
            sections = engine.encoder.sections(follow_up)
            pair[mode] = engine.answer(follow_up, sections, reuse=mode == "reused")
            result[language][mode].append((time.perf_counter_ns() - started) / 1e6)
        assert pair["full"] == pair["reused"], (case, pair)
    return {lang: {"pairs": len(values["full"]),
                   "fullMedianMs": statistics.median(values["full"]),
                   "reusedMedianMs": statistics.median(values["reused"])} for lang, values in result.items()}


def sweep(directory, guarded):
    trials = {kind: [] for kind in KINDS}
    for index, kind in enumerate((*KINDS, *reversed(KINDS))):
        result = subprocess.run(
            [sys.executable, __file__, "--measure", kind, "--weights", str(directory),
             *(["--reverse"] if index >= len(KINDS) else []),
             *(["--guarded"] if guarded else [])],
            capture_output=True, text=True, check=True,
        )
        trials[kind].append(json.loads(result.stdout))
    summary = {}
    for kind, runs in trials.items():
        a, b = [sorted(run["cases"], key=lambda row: row["case"]) for run in runs]
        assert [(x["case"], x["answer"]) for x in a] == [(x["case"], x["answer"]) for x in b]
        summary[kind] = {}
        for lang in TEST_QUESTIONS:
            rows = [x for x in a if x["language"] == lang]
            measures = [x for x in a + b if x["language"] == lang]
            correct = sum(x["answer"] == x["expected"] for x in rows)
            summary[kind][lang] = {
                "correct": correct, "cases": len(rows),
                "answerableCorrect": sum(x["expected"] != UNAVAILABLE[lang] and x["answer"] == x["expected"] for x in rows),
                "answerable": sum(x["expected"] != UNAVAILABLE[lang] for x in rows),
                "medianMs": statistics.median(x["elapsedMs"] for x in measures),
                "mlxPeakBytes": max(x["mlxPeakBytes"] for x in measures),
            }
        summary[kind]["rssPeakBytes"] = max(run["rssPeakBytes"] for run in runs)
    return summary, trials


def benchmark(directory, output):
    if output.exists():
        raise FileExistsError(output)
    summary, trials = sweep(directory, False)
    guarded_summary, guarded_trials = sweep(directory, True)
    report = {
        "host": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "mlxVersion": version("mlx"),
        "trainedCases": len(list(cases(False))), "heldOutCases": len(list(cases(True))),
        "measurement": "In-process single-answer latency including JSON, source selection, Metal and source copy. Fresh process per arm, two warmups and two order-reversed sweeps. RSS is macOS peak process resident bytes. MLX peak includes active arrays.",
        "modelSha256": checkpoint_digest(BASE),
        "temporalTermsSha256": checkpoint_digest(TERMS),
        "weightsSha256": {kind: checkpoint_digest(directory / f"{kind}.safetensors") for kind in KINDS},
        "summary": summary, "trials": trials,
        "guardedSummary": guarded_summary, "guardedTrials": guarded_trials,
        "followUpSourceReusePath": "unguarded learned readout",
        "followUpSourceReuse": measure_reuse(directory / "separate.safetensors"),
    }
    with output.open("x") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")
    print(json.dumps({"unguarded": summary, "guarded": guarded_summary,
                      "followUpSourceReuse": report["followUpSourceReuse"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--measure", choices=KINDS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(measure(args.measure, args.weights / f"{args.measure}.safetensors", args.reverse, args.guarded)))
    else:
        if args.train:
            fit(args.weights)
        if args.output:
            benchmark(args.weights, args.output)
