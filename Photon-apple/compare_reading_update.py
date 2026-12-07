"""Paired M4 benchmark of engine and checkpoint changes, including fresh reading prompts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import mlx.core as mx

from benchmark import sync
from compare_trained import hardware_label
from long_reading import (
    LANGS,
    ROOT,
    TEXT,
    answer_correct,
    assistant_prompt,
    cases,
    report_cases,
)
import photon
from photon import Session
from run import load

BASE = "2c952c0"
WEIGHTS = ["dispatch-fp16.safetensors", "long-reading-fp16.safetensors"]
NEW = {
    "en": (
        "Depot {} recorded the seal number and the weight of the carton. The replacement label was filed with the shift log.",
        "Which city does the binding delivery instruction designate?",
        "The audit found a defect rate of {}%.",
        "What percentage of items were defective? Give the number alone.",
    ),
    "ja": (
        "受付番号{}の貨物について、倉庫の当番が封印と重量を照合し、予備の荷札を保管した。",
        "正式な指示書ではどの都市へ配送することになっていますか。",
        "監査の結果、不良品の割合は{}%だった。",
        "不良品の割合は何パーセントですか。数値だけを答えてください。",
    ),
    "zh": (
        "仓库人员核对了编号{}的封条与纸箱重量，然后把备用标签存入当班记录。",
        "按正式运输指示，这批货物应该送到哪座城市？",
        "审计发现，次品占总件数的{}%。",
        "次品占全部物品的百分比是多少？只写数值。",
    ),
}


def prompts():
    for name, prompt, gold in [*cases("long"), *report_cases()]:
        yield name, prompt, gold, 64
    for lang in LANGS:
        t = TEXT[lang]
        note, question, measure, number_q = NEW[lang]
        for group, (length, offset) in enumerate(((1500, 0), (2800, 3), (4200, 9))):
            rng = random.Random(f"new-{lang}-{group}")
            notes, filled = [], 0
            while filled < length:
                line = note.format(rng.randrange(10**6))
                notes.append(line)
                filled += len(line.encode()) + 1
            pos = [len(notes) // 2, len(notes), 0][group]
            for city in range(3):
                label = t["cities"][city]
                field = label.ljust(
                    max(map(len, t["cities"])), " " if lang == "en" else "　"
                )
                fact = t["facts"][group % 2].format(field)
                raw = "\n".join(
                    [
                        t["header"].format(f"Q-{group}"),
                        t["old"].format(t["cities"][(group + 1) % 3]),
                        *notes[:pos],
                        fact,
                        *notes[pos:],
                        question,
                        "",
                    ]
                )
                yield (
                    f"{lang}-new-{group}-{city}",
                    " " * offset + assistant_prompt(raw, lang),
                    t["answer"].format(label),
                    96,
                )
            gold = ("18.34", "62.9", "47.53")[group]
            raw = "\n".join(
                [*notes[:pos], measure.format(gold), *notes[pos:], number_q, ""]
            )
            yield (
                f"{lang}-new-report-{group}",
                " " * offset + assistant_prompt(raw, lang),
                gold,
                96,
            )

    yield from blind_prompts()


def blind_prompts():
    # A second holdout defined after identifying alignment as a problem. Keep
    # its narrative, questions, record IDs and numbers out of model training.
    details = {
        "en": (
            "At checkpoint {}, the carrier noticed a torn sleeve on the waybill. Staff copied the reference onto a clean envelope before dispatch.",
            "The consignee will receive the shipment in {}.",
            "Which city is to receive the load?",
            "The inventory shortfall came to {} percent.",
            "What percentage was missing? Write the numeric value.",
        ),
        "ja": (
            "照合地点{}で伝票の袋が破れていることに気付き、係員は番号を新しい封筒に転記してから発送した。",
            "この荷物を受取人に引き渡す都市は{}である。",
            "届け先の都市名を回答してください。",
            "棚卸しで判明した不足率は{}パーセントだった。",
            "不足率は何パーセントでしたか。数字だけを記してください。",
        ),
        "zh": (
            "在检查点{}，承运人发现货运单的封套破损。发货前，工作人员把编号抄到了新信封上。",
            "收货人将在{}接收这批货物。",
            "请指出这批货物要送达的城市。",
            "盘点结果显示短缺比例为百分之{}。",
            "短缺的百分比是多少？请只写数值。",
        ),
    }
    for lang in LANGS:
        note, alternate, query, numeric, number_q = details[lang]
        t = TEXT[lang]
        for group, (length, offset) in enumerate(
            ((900, 5), (1800, 0), (3300, 7), (5000, 13))
        ):
            rng = random.Random(f"blind-v1-{lang}-{group}")
            notes, filled = [], 0
            while filled < length:
                line = note.format(rng.randrange(100000, 999999))
                notes.append(line)
                filled += len(line.encode()) + 1
            pos = [0, len(notes) // 2, len(notes), len(notes) // 3][group]
            header = t["header"].format(f"B-{rng.randrange(10000)}")
            old = t["old"].format(rng.choice(t["cities"]))

            def prompt(evidence, question):
                body = "\n".join(
                    [header, old, *notes[:pos], evidence, *notes[pos:], question, ""]
                )
                return " " * offset + assistant_prompt(body, lang)

            for i, city in enumerate(t["cities"]):
                field = city.ljust(
                    max(map(len, t["cities"])), " " if lang == "en" else "　"
                )
                fact = alternate if group % 2 else t["facts"][group // 2]
                yield (
                    f"{lang}-blind-{group}-{i}",
                    prompt(fact.format(field), query),
                    t["answer"].format(city),
                    96,
                )
            if group % 2:
                gold = str(rng.randrange(10, 90)) + "." + str(rng.randrange(10, 99))
                yield (
                    f"{lang}-blind-report-{group}",
                    prompt(numeric.format(gold), number_q),
                    gold,
                    96,
                )


def confirmation_prompts():
    """New questions for the public formatter, using ordinary unpadded message bodies."""
    fields = {
        "en": (
            "The receiving clerk registered container {} and checked the seal against the arrival log.",
            "Which city is named in the final routing decision?",
            "Recorded efficiency was {} percent.",
            "What efficiency was recorded, in percent?",
        ),
        "ja": (
            "受付担当は伝票{}と到着記録にある封印番号を照合し、台帳に記入した。",
            "今回、正式に決まった届け先の都市名は何ですか。",
            "記録された効率は{}パーセントである。",
            "効率の数値だけを回答してください。",
        ),
        "zh": (
            "接货人员登记了集装箱{}，并核对了到货记录上的封条编号。",
            "请告诉我最终运输决定中的目的地城市。",
            "本次所记录的效率为百分之{}。",
            "记录的效率是多少？只写百分数的数值。",
        ),
    }
    for lang in LANGS:
        t = TEXT[lang]
        note, query, metric, number_q = fields[lang]
        for i in range(2):
            rng = random.Random(f"formatter-confirm-{lang}-{i}")
            notes = [note.format(rng.randrange(10**7)) for _ in range(30 + 13 * i)]
            pos = rng.randrange(len(notes))
            old = t["old"].format(rng.choice(t["cities"]))

            def render(fact, question):
                body = "\n".join(
                    [
                        t["header"].format(f"F-{i}"),
                        old,
                        *notes[:pos],
                        fact,
                        *notes[pos:],
                        question,
                        "",
                    ]
                )
                return body + f"\n[assistant response, language={lang}]\n"

            for j, city in enumerate(t["cities"]):
                field = city.ljust(
                    max(map(len, t["cities"])), " " if lang == "en" else "　"
                )
                yield (
                    f"{lang}-confirm-{i}-{j}",
                    render(t["facts"][i].format(field), query),
                    t["answer"].format(city),
                    96,
                )
            gold = str(rng.randrange(10, 100)) + "." + str(rng.randrange(10, 100))
            yield (
                f"{lang}-confirm-report-{i}",
                render(metric.format(gold), number_q),
                gold,
                96,
            )


def arm(path, parallel, *, reading_template=False, confirm=False):
    m, uses_ids = load(path)
    if uses_ids:
        raise ValueError("Expected UTF-8 checkpoint")
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    s = Session(m, list(b"warm up on a separate cue"))
    s.generate(96, parallel_chunks=parallel)
    sync(s)
    del s
    rows = []
    inputs = prompts() if not confirm else confirmation_prompts()
    for name, p, gold, budget in inputs:
        if reading_template:
            p = assistant_prompt(p, name.split("-")[0], m.config.chunk**2)
        raw = p.encode()
        ids = list(raw)
        mx.reset_peak_memory()
        t = time.perf_counter()
        s = Session(m, ids)
        sync(s)
        ready = time.perf_counter()
        out = bytes(s.generate(budget, parallel_chunks=parallel))
        sync(s)
        elapsed = time.perf_counter()
        line = out.partition(b"\n")[0]
        rows.append(
            dict(
                case=name,
                output=hashlib.sha256(out).hexdigest(),
                line=line.decode(errors="replace"),
                correct=answer_correct(name, line, gold),
                decode_ms=1000 * (elapsed - ready),
                total_ms=1000 * (elapsed - t),
                peak_mib=mx.get_peak_memory() / 2**20,
            )
        )
        del s
    return dict(
        engine_sha256=hashlib.sha256(Path(photon.__file__).read_bytes()).hexdigest(),
        rows=rows,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )


def suite(output):
    manifest = [
        dict(
            case=k,
            input_tokens=len(p.encode()),
            prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
            gold=g,
            budget=b,
        )
        for k, p, g, b in prompts()
    ]
    runs = []
    # Import the archived engine in a fresh interpreter; the same harness,
    # fixtures and runtime measure both engine revisions.
    with tempfile.TemporaryDirectory() as folder:
        old = Path(folder) / "photon.py"
        old.write_bytes(
            subprocess.check_output(
                ["git", "show", f"{BASE}:Photon-apple/photon.py"], cwd=ROOT
            )
        )
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        for weight in WEIGHTS:
            for layout in ("serial", "parallel"):
                for engine in ("old", "new", "new", "old"):
                    cmd = [
                        sys.executable,
                        "-c",
                        "import sys,json,photon; from compare_reading_update import arm; "
                        "print(json.dumps(arm(sys.argv[1], sys.argv[2]=='parallel')))",
                        str(ROOT / "checkpoints" / weight),
                        layout,
                    ]
                    result = json.loads(
                        subprocess.check_output(
                            cmd, cwd=folder if engine == "old" else ROOT, env=env
                        )
                    )
                    source = old if engine == "old" else ROOT / "photon.py"
                    if (
                        result["engine_sha256"]
                        != hashlib.sha256(source.read_bytes()).hexdigest()
                    ):
                        raise ValueError("Worker imported the wrong engine")
                    runs.append(
                        dict(checkpoint=weight, engine=engine, layout=layout, **result)
                    )
                    print(weight, layout, engine, flush=True)
    summaries = []
    for w in WEIGHTS:
        for layout in ("serial", "parallel"):
            for engine in ("old", "new"):
                pair = [
                    r
                    for r in runs
                    if (r["checkpoint"], r["layout"], r["engine"])
                    == (w, layout, engine)
                ]
                for a, b, record in zip(
                    pair[0]["rows"], pair[1]["rows"], manifest, strict=True
                ):
                    if (a["case"], a["output"]) != (b["case"], b["output"]) or a[
                        "case"
                    ] != record["case"]:
                        raise ValueError("Greedy repeat or case order changed")
                row = dict(checkpoint=w, engine=engine, layout=layout)
                subsets = {
                    "published": [],
                    "fresh": [],
                    "blind": [],
                    "all": list(range(len(manifest))),
                }
                for i, record in enumerate(manifest):
                    key = record["case"]
                    split = (
                        "blind"
                        if "-blind-" in key
                        else "fresh"
                        if "-new-" in key
                        else "published"
                    )
                    subsets[split].append(i)
                for name, subset in subsets.items():
                    ref = pair[0]["rows"]
                    total = sum(manifest[i]["budget"] for i in subset)
                    row[name] = dict(
                        correct=sum(ref[i]["correct"] for i in subset),
                        cases=len(subset),
                        decode_tps=statistics.median(
                            1000
                            * total
                            / sum(r["rows"][i]["decode_ms"] for i in subset)
                            for r in pair
                        ),
                        mean_response_ms=statistics.mean(
                            sum(r["rows"][i]["total_ms"] for i in subset) / len(subset)
                            for r in pair
                        ),
                        peak_mib=max(
                            r["rows"][i]["peak_mib"] for r in pair for i in subset
                        ),
                    )
                summaries.append(row)
    payload = dict(
        hardware=hardware_label(),
        baseline_commit=BASE,
        mode="hier",
        dtype="float16",
        cases=manifest,
        checkpoint_sha256={
            w: hashlib.sha256((ROOT / "checkpoints" / w).read_bytes()).hexdigest()
            for w in WEIGHTS
        },
        execution_order=["old", "new", "new", "old"],
        summaries=summaries,
        runs=runs,
    )
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    )


def compare_template(output):
    runs = []
    for w in WEIGHTS:
        for confirm in (False, True):
            for layout in ("serial", "parallel"):
                for formatted in (False, True):
                    run = arm(
                        ROOT / "checkpoints" / w,
                        layout == "parallel",
                        reading_template=formatted,
                        confirm=confirm,
                    )
                    runs.append(
                        dict(
                            checkpoint=w,
                            confirmation=confirm,
                            layout=layout,
                            formatted=formatted,
                            **run,
                        )
                    )
    data = dict(
        checkpoint_sha256={
            w: hashlib.sha256((ROOT / "checkpoints" / w).read_bytes()).hexdigest()
            for w in WEIGHTS
        },
        confirmation=[
            dict(
                case=k,
                raw_prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                input_tokens=len(p.encode()),
                gold=g,
                budget=b,
            )
            for k, p, g, b in confirmation_prompts()
        ],
        runs=runs,
    )
    output.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--template",
        action="store_true",
        help="Compare reading-template alignment on the same prompt bodies",
    )
    args = parser.parse_args()
    (compare_template if args.template else suite)(args.output)
