"""Build the held-out byte corpus and compare two execution layouts on the same weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import resource
import statistics
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
from benchmark import sync
from photon import Session
from run import load

HERE = Path(__file__).resolve().parent
SOURCE = "66dc7d2f2b79c198ceeef93f21c59f51906a402c"
TEMPLATES = [
    (
        "en",
        "Unit {id} displays {color}. ",
        [
            ("green", "Continue with the normal operating schedule."),
            ("amber", "Wait for the next inspection before starting."),
            ("red", "Stop the equipment and report the fault."),
        ],
    ),
    (
        "ja",
        "端末{id}の表示は{color}です。",
        [
            ("緑色", "通常の運転を続けてください。"),
            ("黄色", "点検が終わるまでお待ちください。"),
            ("赤色", "装置を停止して報告してください。"),
        ],
    ),
    (
        "zh",
        "设备{id}显示{color}。",
        [
            ("绿灯", "请按照正常计划继续运行设备。"),
            ("黄灯", "请等待检查完成后再启动设备。"),
            ("红灯", "请停止设备并报告这次故障。"),
        ],
    ),
]


def fixture():
    rng = random.Random(23)
    train, cases = [], []
    for lang, template, pairs in TEMPLATES:
        for number in range(54):
            for index, (color, answer) in enumerate(pairs):
                prefix = template.format(id=f"{number:03d}", color=color)
                if number < 50:
                    train.append(prefix + answer)
                else:
                    cases.append(
                        (f"{lang}-{number}-{index}", prefix.encode(), answer.encode())
                    )
    text = subprocess.check_output(
        ["git", "show", f"{SOURCE}:README.md"], cwd=HERE
    ).decode()
    paragraphs = sorted(
        {
            p.strip()
            for p in text.split("\n\n")
            if re.match(r"^[A-Z][a-z]", p) and len(p.encode()) >= 128
        }
    )
    rng.shuffle(paragraphs)
    for i, paragraph in enumerate(paragraphs[:12]):
        raw = paragraph.encode()
        offset = 48 + i
        cases.append((f"prose-{i}", raw[:offset], raw[offset : offset + 64]))
    train.extend(paragraphs[12:])
    rng.shuffle(train)
    corpus = "\n".join(train) + "\n"
    assert len(cases) == 48 and all(p + a not in corpus.encode() for _, p, a in cases)
    return corpus, cases


def conditional_bits(model, mode, prefix, target, parallel):
    """Negative log probability of the same gold bytes through the selected layout."""
    s = Session(model, list(prefix), mode)
    chunk = model.config.chunk
    pos = 0
    losses = []
    while pos < len(target):
        if parallel and not (s.group or s.tokens) and len(target) - pos >= chunk**2:
            block = mx.array(list(target[pos : pos + chunk**2])).reshape(chunk, chunk)
            column = 0

            def force(logits):
                nonlocal column
                ids = block[:, column]
                column += 1
                losses.append(
                    nn.losses.cross_entropy(logits.astype(mx.float32), ids).sum()
                )
                return ids

            context = mx.concatenate([s.previous_lower, s.rebuilt[:, :-1]], axis=1)
            s.model.sample_chunks(context, force)
            s._consume_block(block.reshape(1, -1))
            pos += chunk**2
        else:
            token = target[pos]
            losses.append(
                nn.losses.cross_entropy(
                    s.logits.astype(mx.float32), mx.array([token])
                ).sum()
            )
            s.consume(token)
            pos += 1
    return float(mx.stack(losses).sum().item()) / math.log(2)


def evaluate(checkpoint, mode, parallel):
    _, cases = fixture()
    m, uses_ids = load(checkpoint)
    if uses_ids:
        raise ValueError("This evaluation requires UTF-8 byte tokenization")
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    warm = Session(m, list(cases[0][1]), mode)
    warm.generate(64, parallel_chunks=parallel)
    sync(warm)
    del warm
    rows = []
    for name, prefix, gold in cases:
        mx.reset_peak_memory()
        before = time.perf_counter()
        s = Session(m, list(prefix), mode)
        sync(s)
        ready = time.perf_counter()
        out = bytes(s.generate(len(gold), parallel_chunks=parallel))
        sync(s)
        end = time.perf_counter()
        rows.append(
            dict(
                case=name,
                count=len(gold),
                exact=out == gold,
                correct=sum(a == b for a, b in zip(out, gold)),
                output_sha256=hashlib.sha256(out).hexdigest(),
                prefill_ms=(ready - before) * 1000,
                decode_ms=(end - ready) * 1000,
                peak_mlx_mib=mx.get_peak_memory() / 2**20,
            )
        )
        del s
    # Collect process peak before the separate teacher-forced scoring pass.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for row, (_, prefix, gold) in zip(rows, cases):
        row["gold_bits"] = conditional_bits(m, mode, prefix, gold, parallel)
    return dict(
        mode=mode, parallel=parallel, cases=rows, peak_process_rss_mib=peak_rss / 2**20
    )


def hardware_label():
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    return f"{chip}, {ram / 2**30:g} GiB"


def compare(checkpoint, output, training_steps):
    runs = []
    for mode in ("hier", "rec"):
        for layout in ("serial", "parallel", "parallel", "serial"):
            args = [sys.executable, __file__, "arm", str(checkpoint), mode, layout]
            runs.append(json.loads(subprocess.check_output(args)))
    summary = {}
    for mode in ("hier", "rec"):
        arms = [r for r in runs if r["mode"] == mode]
        stats = {}
        for layout, sample in [("serial", [arms[0], arms[3]]), ("parallel", arms[1:3])]:
            first, second = sample
            rows = first["cases"]
            if [r["output_sha256"] for r in rows] != [
                r["output_sha256"] for r in second["cases"]
            ]:
                raise ValueError("Greedy repeat changed")
            groups = {}
            for group in ("en", "ja", "zh", "prose"):
                selected = [r for r in rows if r["case"].startswith(group + "-")]
                size = sum(r["count"] for r in selected)
                groups[group] = dict(
                    exact=sum(r["exact"] for r in selected),
                    cases=len(selected),
                    bytes=size,
                    correct_bytes=sum(r["correct"] for r in selected),
                    bits_per_byte=sum(r["gold_bits"] for r in selected) / size,
                )
            stats[layout] = dict(
                groups=groups,
                decode_tps=statistics.median(
                    sum(r["count"] for r in run["cases"])
                    * 1000
                    / sum(r["decode_ms"] for r in run["cases"])
                    for run in sample
                ),
                peak_mlx_mib=max(
                    r["peak_mlx_mib"] for run in sample for r in run["cases"]
                ),
                peak_process_rss_mib=[run["peak_process_rss_mib"] for run in sample],
            )
        stats["matching_outputs"] = sum(
            a["output_sha256"] == b["output_sha256"]
            for a, b in zip(arms[0]["cases"], arms[1]["cases"])
        )
        summary[mode] = stats
    corpus, _ = fixture()
    output.write_text(
        json.dumps(
            dict(
                hardware=hardware_label(),
                dtype="fp16",
                model="tiny",
                seed=23,
                training=dict(
                    steps=training_steps,
                    length=96,
                    batch=8,
                    corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(),
                ),
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                summary=summary,
                runs=runs,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("corpus")
    prepare.add_argument("path", type=Path)
    suite = commands.add_parser("compare")
    suite.add_argument(
        "--training-steps",
        type=int,
        required=True,
        help="Training steps used for this checkpoint",
    )
    suite.add_argument("checkpoint", type=Path)
    suite.add_argument("output", type=Path)
    arm = commands.add_parser("arm")
    arm.add_argument("checkpoint", type=Path)
    arm.add_argument("mode", choices=("hier", "rec"))
    arm.add_argument("layout", choices=("serial", "parallel"))
    args = parser.parse_args()
    if args.command == "corpus":
        args.path.write_text(fixture()[0], encoding="utf8")
    elif args.command == "arm":
        print(
            json.dumps(evaluate(args.checkpoint, args.mode, args.layout == "parallel"))
        )
    else:
        compare(args.checkpoint, args.output, args.training_steps)
