"""Parallel-layout experiment on multilingual reading, with disjoint train, gate and long cases."""

import argparse
import hashlib
import json
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from benchmark import sync
from compare_trained import hardware_label
from photon import Session
from run import load, save

ROOT = Path(__file__).resolve().parent
BASE_TENSOR_SHA = "a21e42495a85e5185ab95453915b2a8f8d94914ae34df6afb5e1889b3266e377"
LANGS = ("en", "ja", "zh")
BUDGET = 64
# The destination is the only field varied within a counterfactual triplet.
TEXT = {
    "en": {
        "cities": ["Oslo", "Lima", "Bern"],
        "answer": "{} is the final destination.",
        "old": "The provisional itinerary listed {}.",
        "facts": [
            "The signed routing order names {}.",
            "The confirmed destination is {}.",
        ],
        "questions": ["Where is the shipment going?", "What is the final destination?"],
        "gate_q": "To which city should the driver take this load?",
        "long_q": "After reviewing the record, where will the shipment actually go?",
        "header": "Dispatch record {}.",
        "notes": [
            "The crates were sealed at bay {}.",
            "At station {}, the clerk checked the packing list.",
            "Team {} returned the scale to the loading area.",
        ],
        "held": [
            "At bay {}, the crew counted the crates again after the straps were replaced.",
            "Inspection entry {} covers the condition of the cartons. The routing desk recorded its decision separately.",
            "The driver filed receipt {} with the loading supervisor before returning to the vehicle.",
        ],
    },
    "ja": {
        "cities": ["オスロ", "リマ", "ベルン"],
        "answer": "最終目的地は{}です。",
        "old": "仮の日程表には{}と記されていた。",
        "facts": ["署名済みの配送指示書には{}とある。", "確定した配送先は{}である。"],
        "questions": ["荷物はどこに向かいますか。", "最終目的地はどこですか。"],
        "gate_q": "この便の最終的な行き先を一文で教えてください。",
        "long_q": "この記録から判断して、荷物が実際に届く都市を答えてください。",
        "header": "配送記録{}。",
        "notes": [
            "第{}区画で箱を封印した。",
            "担当者は{}番の伝票を照合した。",
            "第{}班は積み込み場所に秤を戻した。",
        ],
        "held": [
            "第{}区画では固定用の帯を交換した後、作業員が箱の数をもう一度調べた。",
            "検査票{}には外箱の状態が記録されている。行き先の決定は別の担当者が記帳した。",
            "運転手は受領書{}を積み込み責任者に提出してから車両に戻った。",
        ],
    },
    "zh": {
        "cities": ["奥斯陆", "利马", "伯尔尼"],
        "answer": "最终目的地是{}。",
        "old": "临时行程表上写着{}。",
        "facts": ["签署的运输单上注明了{}。", "确认的目的地是{}。"],
        "questions": ["货物将运往哪里？", "最终目的地是哪里？"],
        "gate_q": "请用一句话说出这批货物最终要运到的城市。",
        "long_q": "请根据这份记录，写出货物实际要送到的城市。",
        "header": "运输记录{}。",
        "notes": [
            "工人在{}号货台封好了箱子。",
            "职员核对了编号为{}的装箱单。",
            "第{}组把秤送回了装货区。",
        ],
        "held": [
            "在{}号货台更换绑带之后，工作人员又清点了一次箱子。",
            "检查记录{}说明了外箱的状况。目的地由另一位同事单独登记。",
            "司机把编号为{}的收据交给装货主管，然后才回到车上。",
        ],
    },
}


EXTRA = {
    "en": (
        [
            "Mark {} identifies the pallet. The coordinator checked the packaging before signing the inventory.",
            "The guard attached receipt {} to the manifest and closed the loading bay for the night.",
            "Two clerks reviewed record {} together but left its route field untouched.",
        ],
        [
            "Read the log and give the final receiving city.",
            "What city does the approved order specify?",
            "Use the confirmed route to tell the receiving team where the load belongs.",
        ],
    ),
    "ja": (
        [
            "荷札{}を照合した。担当者は箱の包装を確認してから在庫表に署名した。",
            "倉庫の係員が控え{}を台帳に添付し、夜間は搬入口を閉鎖した。",
            "二人で記録{}の受領欄を確認したが、配送先の欄は変更していない。",
        ],
        [
            "伝票の内容を読み、最終的な配送先を示してください。",
            "承認された行き先はどの都市ですか。",
            "記録に基づいて受取担当者に到着地を伝えてください。",
        ],
    ),
    "zh": (
        [
            "托盘标签{}已经核对。协调员在签署清单之前检查了包装。",
            "值班人员把回执{}附在单据上，随后关闭了仓库的装货区。",
            "两名职员一起复核了编号{}的收货记录，但没有修改路线。",
        ],
        [
            "请阅读记录并说明最终的收货城市。",
            "已批准的运输单上写的是哪座城市？",
            "根据已确认的路线，请告诉收货人员这批货应送往哪里。",
        ],
    ),
}


def reading(lang, split, group, city):
    t = TEXT[lang]
    seed = f"{lang}-{split}-{group}" + ("-confirmation" if split == "gate" else "")
    rng = random.Random(seed)
    code = {"train": "T", "extend": "E", "gate": "V3-", "long": "H"}[split] + str(group)
    header = t["header"].format(code)
    old = t["old"].format(rng.choice(t["cities"]))
    field = t["cities"][city].ljust(
        max(map(len, t["cities"])), " " if lang == "en" else "　"
    )
    fact = rng.choice(t["facts"]).format(field)
    if split == "extend":
        question = rng.choice(t["questions"] + EXTRA[lang][1])
    elif split == "train":
        question = rng.choice(t["questions"])
    else:
        question = t[split + "_q"]
    notes = []
    if split == "extend":
        goal = rng.choice([40, 160, 300, 480, 720])
        while sum(len(x.encode()) for x in notes) < goal:
            notes.append(
                rng.choice(t["notes"] + EXTRA[lang][0]).format(rng.randrange(10000))
            )
    elif split == "long":
        # Independent prose and question, at three positions and two length bands.
        target = (2048, 4096)[(group // 3) % 2]
        while sum(len(line.encode()) + 1 for line in notes) < target:
            notes.append(rng.choice(t["held"]).format(rng.randrange(10000)))
    else:
        for _ in range(rng.randrange(4)):
            notes.append(
                rng.choice(t["notes"] if split == "train" else t["held"]).format(
                    rng.randrange(100)
                )
            )
    position = [0, len(notes) // 2, len(notes)][group % 3]
    notes.insert(position, fact)
    prompt = "\n".join([header, old, *notes, question, ""])
    return assistant_prompt(prompt, lang), t["answer"].format(t["cities"][city])


def assistant_prompt(body, lang):
    # A fixed chat role marker prevents unseen question endings from changing the local prefix.
    # The alignment depends only on byte length and is applied to every prompt.
    suffix = f"\n[assistant response, language={lang}]\n"
    return body + " " * (-len((body + suffix).encode()) % 16) + suffix


def train(base, path, steps, extend):
    model, uses_ids = load(base)
    weights = hashlib.sha256()
    for key, value in sorted(tree_flatten(model.parameters())):
        weights.update(key.encode() + b"\0")
        weights.update(np.asarray(value).tobytes())
    if not extend and weights.hexdigest() != BASE_TENSOR_SHA:
        raise ValueError("Expected the 8,000-step base checkpoint")
    if uses_ids:
        raise ValueError("Expected byte weights")
    model.set_dtype(mx.float32)
    seed = 98 if extend else 97
    rng = random.Random(seed)
    mx.random.seed(seed)
    optimizer = optim.Adam(learning_rate=0.0003 if extend else 0.0005)

    def loss(m, ids, mask):
        logits = m(ids)
        xent = nn.losses.cross_entropy(logits, ids)
        return (xent * mask).sum() / mask.sum()

    grad = nn.value_and_grad(model, loss)
    for step in range(steps):
        examples = []
        for _ in range(4):
            lang, group = rng.choice(LANGS), rng.randrange(10**8)
            for city in range(3):
                prompt, answer = reading(
                    lang, "extend" if extend else "train", group, city
                )
                label = TEXT[lang]["cities"][city]
                examples.append((prompt, answer, label))
        length = max(len((p + a + "\n").encode()) for p, a, _ in examples)
        padded = ((length + 127) // 128) * 128 if extend else 448
        ids = np.zeros((len(examples), padded), np.int32)
        mask = np.zeros_like(ids)
        for i, (p, a, label) in enumerate(examples):
            raw = (p + a + "\n").encode()
            ids[i, : len(raw)] = list(raw)
            mask[i, len(p.encode()) : len(raw)] = 1
            label_start = len((p + a.split(label)[0]).encode())
            mask[i, label_start : label_start + len(label.encode())] = 6
        value, grads = grad(model, mx.array(ids), mx.array(mask))
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, value)
        if (step + 1) % 500 == 0:
            print(step + 1, value.item(), flush=True)
    model.set_dtype(mx.float16)
    save(model, path, False)


def cases(split):
    for lang in LANGS:
        for group in range(6):
            for city in range(3):
                prompt, gold = reading(lang, split, group, city)
                yield f"{lang}-{group}-{city}", prompt, gold


def report_cases():
    """Independent transfer cases from real multilingual notes outside both training corpora."""
    snapshot = subprocess.check_output(
        ["git", "show", "0f56151:docs/ROADMAP.md"], cwd=ROOT
    ).decode()
    questions = [
        (
            "7.51",
            [
                "In the 33-request study, what percentage of uncached tokens could perfect retention save?",
                "33件の実測で、完全に保持できた場合に削減できる未キャッシュトークンは何パーセントですか。",
                "在33次实测中，完全保留可节省多少百分比的未缓存令牌？",
            ],
        ),
        (
            "91.2",
            [
                "In the 24-request interim analysis, what percentage of prefill time went to the ten fresh long histories?",
                "24件の途中集計で、新規の長い履歴10件が占めるprefill時間は何パーセントですか。",
                "在24次请求的阶段性统计中，10条新增长历史占预填充时间的百分比是多少？",
            ],
        ),
        (
            "20.49",
            [
                "For the three fresh long baselines with a step of 2,048, how many seconds did prefill take in total?",
                "分割サイズ2,048の新規長履歴3件では、prefillは合計何秒でしたか。",
                "默认分块大小为2,048时，三条新增长历史的预填充累计用时多少秒？",
            ],
        ),
    ]
    for idx, lang in enumerate(LANGS):
        label = ["- 🟢 [Done] ", "日本語：", "简体中文："][idx]
        lines = [
            line.removeprefix(label)
            for line in snapshot.splitlines()
            if line.startswith(label)
        ]
        instructions = [
            "Give the number alone.",
            "数値だけを答えてください。",
            "请只回答数值。",
        ][idx]
        for i, (answer, wording) in enumerate(questions):
            evidence = next(line for line in lines if answer in line)
            distractors = [
                line
                for line in lines
                if answer not in line and len(line.encode()) < 700
            ]
            random.Random(f"report-{lang}-{i}").shuffle(distractors)
            selected = []
            for line in distractors:
                selected.append(line)
                if sum(len(s.encode()) for s in selected) >= 2048 + 1024 * i:
                    break
            selected.insert([0, len(selected) // 2, len(selected)][i], evidence)
            yield (
                f"{lang}-report-{i}",
                assistant_prompt(
                    "\n\n".join([*selected, wording[idx], instructions, ""]), lang
                ),
                answer,
            )


def answer_correct(name, first_line, gold):
    try:
        line = first_line.decode().strip()
    except UnicodeDecodeError:
        return False
    if "-report-" in name:
        return bool(
            re.fullmatch(
                re.escape(gold) + r"(?:%|％|\s*seconds?|\s*s|秒)?[.。]?", line, re.I
            )
        )
    (city,) = [c for c in TEXT[name.split("-")[0]]["cities"] if c in gold]
    return line.casefold().rstrip(".。") in (
        gold.casefold().rstrip(".。"),
        city.casefold(),
    )


def arm(checkpoint, split, mode, layout):
    model, ids_mode = load(checkpoint)
    if ids_mode:
        raise ValueError("Expected byte checkpoint")
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    is_parallel = layout == "parallel"
    prompt = reading("en", "train", 44, 0)[0]
    warm = Session(model, list(prompt.encode()), mode)
    warm.generate(BUDGET, parallel_chunks=is_parallel)
    sync(warm)
    del warm
    rows = []
    prompts = list(cases(split))
    if split == "long":
        prompts.extend(report_cases())
    for name, prompt, gold in prompts:
        raw = prompt.encode()
        mx.reset_peak_memory()
        s = Session(model, list(raw), mode)
        sync(s)
        start = time.perf_counter()
        out = bytes(s.generate(BUDGET, parallel_chunks=is_parallel))
        sync(s)
        duration = time.perf_counter() - start
        line, sep, _ = out.partition(b"\n")
        rows.append(
            dict(
                case=name,
                prompt_sha256=hashlib.sha256(raw).hexdigest(),
                input_tokens=len(raw),
                gold=gold,
                first_line=line.decode(errors="replace"),
                exact_line=bool(sep) and line == gold.encode(),
                correct=answer_correct(name, line, gold),
                output_hex=out.hex(),
                decode_ms=1000 * duration,
                peak_mlx_mib=mx.get_peak_memory() / 2**20,
            )
        )
        del s
    return dict(
        mode=mode,
        layout=layout,
        rows=rows,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )


def launch(checkpoint, split, mode, layout):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "arm", str(checkpoint), split, mode, layout]
        )
    )


def correct(rows, lang):
    return sum(r["exact_line"] for r in rows if r["case"].startswith(lang + "-"))


def gate(checkpoint, output):
    runs = [launch(checkpoint, "gate", mode, "serial") for mode in ("hier", "rec")]
    by_mode = {
        r["mode"]: {lang: correct(r["rows"], lang) for lang in LANGS} for r in runs
    }
    qualified = [mode for mode, counts in by_mode.items() if min(counts.values()) >= 15]
    result = dict(
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        minimum_per_language=15,
        cases_per_language=18,
        correct=by_mode,
        qualified=qualified,
        runs=runs,
    )
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(by_mode, qualified, flush=True)


def compare(checkpoint, gate_file, output):
    check = json.loads(gate_file.read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    expected = [
        (key, hashlib.sha256(prompt.encode()).hexdigest(), gold)
        for key, prompt, gold in cases("gate")
    ]
    for run in check["runs"]:
        actual = [
            (row["case"], row["prompt_sha256"], row["gold"]) for row in run["rows"]
        ]
        if run["layout"] != "serial" or actual != expected:
            raise ValueError("Stale language-quality fixture")
    qualified = [
        r["mode"]
        for r in check["runs"]
        if all(correct(r["rows"], lang) >= 15 for lang in LANGS)
    ]
    if (
        check["checkpoint_sha256"] != digest
        or not qualified
        or qualified != check["qualified"]
    ):
        raise ValueError(
            "A checkpoint with a passing serial language-quality run is required"
        )
    all_runs = []
    summary = {}
    for mode in ("hier", "rec"):
        runs = [
            launch(checkpoint, "long", mode, layout)
            for layout in ("serial", "parallel", "parallel", "serial")
        ]
        all_runs.extend(runs)
        ref, par = runs[:2]
        for trial in runs:
            for a, b in zip(ref["rows"], trial["rows"], strict=True):
                assert (a["case"], a["prompt_sha256"]) == (
                    b["case"],
                    b["prompt_sha256"],
                )
        for a, b in [(ref, runs[3]), (par, runs[2])]:
            assert [r["output_hex"] for r in a["rows"]] == [
                r["output_hex"] for r in b["rows"]
            ]
        stats = {}
        for lang in (*LANGS, "all"):
            selected = [
                [
                    x
                    for x in r["rows"]
                    if lang == "all" or x["case"].startswith(lang + "-")
                ]
                for r in runs
            ]
            stats[lang] = dict(
                cases=len(selected[0]),
                answer_line_matches=sum(
                    bytes.fromhex(a["output_hex"]).partition(b"\n")[0]
                    == bytes.fromhex(b["output_hex"]).partition(b"\n")[0]
                    for a, b in zip(*selected[:2])
                ),
                output_matches=sum(
                    a["output_hex"] == b["output_hex"] for a, b in zip(*selected[:2])
                ),
            )
            for name, indices in [("serial", (0, 3)), ("parallel", (1, 2))]:
                rows = selected[indices[0]]
                stats[lang][name] = dict(
                    correct=sum(x["correct"] for x in rows),
                    dispatch_correct=sum(
                        x["correct"] for x in rows if "-report-" not in x["case"]
                    ),
                    report_correct=sum(
                        x["correct"] for x in rows if "-report-" in x["case"]
                    ),
                    decode_tps=statistics.median(
                        len(rows)
                        * BUDGET
                        * 1000
                        / sum(x["decode_ms"] for x in selected[i])
                        for i in indices
                    ),
                    peak_mlx_mib=max(
                        x["peak_mlx_mib"] for i in indices for x in selected[i]
                    ),
                )
        summary[mode] = stats
    output.write_text(
        json.dumps(
            dict(
                hardware=hardware_label(),
                checkpoint_sha256=digest,
                quality_gate=check["qualified"],
                output_budget=BUDGET,
                input_encoding="utf8 bytes",
                dtype="float16",
                repeats="ABBA",
                summary=summary,
                runs=all_runs,
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    t = subs.add_parser("train")
    t.add_argument("base", type=Path)
    t.add_argument("checkpoint", type=Path)
    t.add_argument(
        "--extend",
        action="store_true",
        help="Continue from the first dispatch checkpoint on longer records",
    )
    t.add_argument("--steps", type=int, default=5000)
    g = subs.add_parser("gate")
    g.add_argument("checkpoint", type=Path)
    g.add_argument("output", type=Path)
    a = subs.add_parser("arm")
    a.add_argument("checkpoint", type=Path)
    a.add_argument("split", choices=("long", "gate"))
    a.add_argument("mode", choices=("hier", "rec"))
    a.add_argument("layout", choices=("serial", "parallel"))
    c = subs.add_parser("compare")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("gate", type=Path)
    c.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.base, args.checkpoint, args.steps, args.extend)
    elif args.command == "gate":
        gate(args.checkpoint, args.output)
    elif args.command == "arm":
        print(
            json.dumps(
                arm(args.checkpoint, args.split, args.mode, args.layout),
                ensure_ascii=False,
            )
        )
    else:
        compare(args.checkpoint, args.gate, args.output)
