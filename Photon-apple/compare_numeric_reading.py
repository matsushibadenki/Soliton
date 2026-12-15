"""Compare full-budget and one-line decoding, and explicit numeric retrieval on M4."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import mlx.core as mx

from benchmark import sync
from compare_reading_update import confirmation_prompts, prompts
from compare_trained import hardware_label
from long_reading import ROOT, answer_correct
from numeric_evidence import read_number
from photon import Session
from run import assistant_prompt, generate_reading_line, load


def numeric_reports():
    for case, prompt, gold, _ in [*prompts(), *confirmation_prompts()]:
        if "-report-" not in case:
            continue
        body = prompt.rsplit("\n[assistant response,", 1)[0]
        lines = [line for line in body.splitlines() if line.strip()]
        question = lines.pop()
        if question in (
            "Give the number alone.",
            "数値だけを答えてください。",
            "请只回答数值。",
        ):
            question = lines.pop()
        unit = "seconds" if "seconds" in question or "秒" in question else "percent"
        yield case, "\n".join(lines), question, unit, gold


def independent_reports():
    texts = {
        "en": (
            "Evaporation loss reached {}%.",
            "Fracture loss reached {}%.",
            "The curtain opened after {} seconds.",
            "The hatch opened after {} seconds.",
            "How much was lost to evaporation?",
            "How many seconds until the curtain opened?",
            "What was the salinity?",
            "How many seconds did ignition take?",
        ),
        "ja": (
            "蒸発による損失は{}％。",
            "破損による損失は{}％。",
            "暗幕の展開には{}秒を要した。",
            "天窓の展開には{}秒を要した。",
            "蒸発による損失の割合は？",
            "暗幕の展開は何秒でしたか。",
            "塩分濃度は何％ですか。",
            "着火に要する秒数は？",
        ),
        "zh": (
            "蒸发损耗为百分之{}。",
            "破损损耗为百分之{}。",
            "幕布在{}秒后展开。",
            "舱盖在{}秒后展开。",
            "蒸发损耗占多少？",
            "幕布展开耗时多少秒？",
            "盐度是多少？",
            "点火耗时多少秒？",
        ),
    }
    for lang, (evap, fracture, curtain, hatch, *queries) in texts.items():
        for index, (rate, secs) in enumerate((("3.08", "1,742.5"), ("28.04", "6.075"))):
            lines = [
                evap.format(rate),
                hatch.format("31.8"),
                fracture.format("9.72"),
                curtain.format(secs),
            ]
            doc = "\n".join(reversed(lines) if index else lines)
            for i, (unit, gold) in enumerate((("percent", rate), ("seconds", secs))):
                yield f"{lang}-hold-{unit}-{index}", doc, queries[i], unit, gold
        for i, (fact, unit) in enumerate(((evap, "percent"), (curtain, "seconds"))):
            doc = "\n".join(fact.format(v) for v in ("16.8", "34.02"))
            yield f"{lang}-conflict-{unit}", doc, queries[i], unit, None
            yield (
                f"{lang}-absent-{unit}",
                fact.format("16.8"),
                queries[2 + i],
                unit,
                None,
            )


def measure_cli(hold, checkpoint):
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "report.txt"
        for name, doc, question, unit, gold in hold:
            if not name.endswith("percent-0"):
                continue
            path.write_text(doc, encoding="utf8")
            commands = {
                "extract": [
                    "read-number",
                    str(path),
                    "--unit",
                    unit,
                    "--question",
                    question,
                ],
                "generate": [
                    "generate",
                    doc + "\n" + question + "\n",
                    "--reading-language",
                    name.split("-")[0],
                    "--checkpoint",
                    str(checkpoint),
                ],
            }
            for mode in ("generate", "extract", "extract", "generate"):
                start = time.perf_counter_ns()
                output = subprocess.check_output(
                    [sys.executable, ROOT / "run.py", *commands[mode]], text=True
                )
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if mode == "extract" and json.loads(output)["value"] != gold:
                    raise ValueError(f"CLI source mismatch for {name}")
                rows.append(dict(case=name, mode=mode, elapsed_ms=elapsed))
    return rows


def compare(output):
    path = ROOT / "checkpoints/long-reading-fp16.safetensors"
    model, _ = load(path)

    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    samples = list(prompts()) + list(confirmation_prompts())
    hold = list(independent_reports())
    for name, doc, q, _, gold in hold:
        if gold is not None:
            samples.append((name, doc + "\n" + q + "\n", gold, 64))
    reference = {}
    timing = []
    for parallel in (False, True):
        for short in (False, True, True, False):

            def decode(prompt_ids, budget):
                session = Session(model, prompt_ids)
                if short:
                    line = generate_reading_line(
                        session, budget, parallel_chunks=parallel
                    )
                else:
                    line = bytes(
                        session.generate(budget, parallel_chunks=parallel)
                    ).partition(b"\n")[0]
                sync(session)
                return line

            decode(list(b"warm up response"), 64)
            times = {}
            for name, prompt, gold, budget in samples:
                formatted = assistant_prompt(prompt, name.split("-")[0])
                ids = list(formatted.encode())
                start = time.perf_counter_ns()
                result = decode(ids, budget)
                times[name] = (time.perf_counter_ns() - start) / 1e6
                key = (parallel, name)
                if key in reference and reference[key] != result:
                    raise ValueError(f"First line changed for {key!r}")
                reference[key] = result
            timing.append(
                dict(
                    parallel=parallel,
                    early=short,
                    mean_ms=statistics.mean(times.values()),
                    numeric_mean_ms=statistics.mean(
                        t for k, t in times.items() if "-report-" in k
                    ),
                )
            )
            print(timing[-1], flush=True)
    reports = []
    for name, doc, question, unit, gold in [*numeric_reports(), *hold]:
        times = []
        for _ in range(7):
            start = time.perf_counter_ns()
            hit = read_number(doc, question, unit)
            times.append((time.perf_counter_ns() - start) / 1e6)
        if hit and doc[hit.start : hit.end] != hit.value:
            raise ValueError("Invalid source span")
        generated = reference.get((False, name))
        reports.append(
            dict(
                case=name,
                expected=gold,
                retrieved=asdict(hit) if hit else None,
                generated=generated.decode(errors="replace")
                if generated is not None
                else None,
                retrieval_median_ms=statistics.median(times),
            )
        )
    dispatch = [
        (k, g) for k, _, g, _ in samples if "-report-" not in k and "-hold-" not in k
    ]
    output.write_text(
        json.dumps(
            dict(
                hardware=hardware_label(),
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                compared_per_layout=len(samples),
                dispatch_correct=sum(
                    answer_correct(k, reference[False, k], g) for k, g in dispatch
                ),
                dispatch_total=len(dispatch),
                runs=timing,
                fresh_process_cli=measure_cli(hold, path),
                reports=reports,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    compare(parser.parse_args().output)
