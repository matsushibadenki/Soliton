"""Tune PHOTON's paper-indexed decoder on Metal with a shared train-only BPE."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from compare_metal_lm import HERE, Transformer, data, matrix_macs, train
from compare_trained import TEMPLATES, hardware_label
from photon import Config, Photon, Session
from run import load, save

LENGTH = 128
VOCAB = 512


def tokenizer_for(text):
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\s+"), behavior="isolated"),
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(
        [text],
        trainers.BpeTrainer(
            vocab_size=VOCAB,
            min_frequency=2,
            max_token_length=12,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=bpe, clean_up_tokenization_spaces=False
    )


def byte_pieces(tokenizer):
    # Invert the ByteLevel alphabet so a partial UTF-8 character still counts
    # as its original bytes, even when generation stops in the middle of it.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    escaped = [i for i in range(256) if i not in direct]
    inverse = {chr(i): i for i in direct}
    inverse.update({chr(256 + j): i for j, i in enumerate(escaped)})
    return [
        bytes(inverse[c] for c in tokenizer.convert_ids_to_tokens(i))
        for i in range(len(tokenizer))
    ]


def fresh_cases():
    rows = []
    variants = [
        "I checked unit {id}; its display reads {color}. ",
        "確認したところ、端末{id}には{color}が表示されています。",
        "查看设备{id}后，发现显示的是{color}。",
    ]
    for (lang, template, pairs), variant in zip(TEMPLATES, variants):
        for i, (color, answer) in enumerate(pairs):
            for n in (384, 596):
                rows.append(
                    (
                        f"record-{lang}-{n}-{i}",
                        template.format(id=n, color=color),
                        answer,
                    )
                )
            rows.append(
                (f"rephrased-{lang}-{i}", variant.format(id=827, color=color), answer)
            )
    for lang, cases in {
        "en": [
            ("I left my bag in locker 461.\nWhich locker did I use?\n", "461"),
            (
                "Book club moved from Saturday to Tuesday.\nWhich day should I attend?\n",
                "Tuesday",
            ),
            ("My bicycle is called Fern.\nWhat do I call the bicycle?\n", "Fern"),
        ],
        "ja": [
            ("封筒に書いた受付番号は731です。\n受付番号をもう一度教えて。\n", "731"),
            (
                "発表は土曜から水曜に移りました。\n発表は何曜日になりましたか？\n",
                "水曜",
            ),
            ("庭の桜を朝霞と名付けました。\n桜の名前を覚えていますか？\n", "朝霞"),
        ],
        "zh": [
            ("我把书放进编号为942的柜子。\n柜子的编号是多少？\n", "942"),
            ("讲座从周三调到了周五。\n讲座现在是哪一天？\n", "周五"),
            ("我给小猫起名叫松果。\n小猫叫什么名字？\n", "松果"),
        ],
    }.items():
        for i, (q, a) in enumerate(cases):
            rows.append((f"recall-{lang}-{i}", q, a))
    for lang, q, a in [
        ("en", "At the edge of the garden, the child ", "found a small blue stone."),
        ("en", "Before putting away the brush, he ", "rinsed it in clean water."),
        ("ja", "小道の突き当たりには、", "古い郵便局があった。"),
        ("ja", "時計が正午を告げると、", "広場の噴水が動き始めた。"),
        ("zh", "沿着河岸一直往前走，", "就能看见一座木桥。"),
        ("zh", "读完最后一页以后，她", "把书放回了架子上。"),
    ]:
        rows.append((f"prose-{lang}-{len(rows)}", q, a))
    return [(label, q.encode(), a.encode()) for label, q, a in rows]


def evaluate(model, cases, encode, pieces, *, generate=False):
    groups = {}
    exact = 0
    for label, prompt, answer in cases:
        prompt_ids, target = encode(prompt), encode(answer)
        assert b"".join(pieces[t] for t in prompt_ids + target) == prompt + answer
        ids = prompt_ids + target
        block = model.config.chunk**2 if isinstance(model, Photon) else 1
        logits = model(mx.array([ids + [0] * (-len(ids) % block)]))[
            :, len(prompt_ids) : len(ids)
        ]
        bits = nn.losses.cross_entropy(
            logits, mx.array([target]), reduction="sum"
        ).item() / np.log(2)
        group = groups.setdefault(label.split("-")[0], dict(cases=0, bytes=0, bits=0.0))
        group["cases"] += 1
        group["bytes"] += len(answer)
        group["bits"] += bits
        if generate:
            # Score the same byte prefix in every arm. Multiple valid continuations
            # exist for prose and recall, so this measures literal agreement only.
            count = len(target)
            while True:
                ids = greedy(model, prompt_ids, count)
                raw = b"".join(pieces[t] for t in ids)
                if len(raw) >= len(answer) or not answer.startswith(raw):
                    break
                count += len(answer) - len(raw)
            match = raw.startswith(answer)
            group["exact"] = group.get("exact", 0) + int(match)
            exact += match
    return dict(
        bits_per_byte=sum(g["bits"] for g in groups.values())
        / sum(g["bytes"] for g in groups.values()),
        groups=groups,
        **(dict(exact=exact, cases=len(cases)) if generate else {}),
    )


def greedy(model, ids, count, step=None):
    if isinstance(model, Transformer):
        return model.generate(ids, count, step)
    return Session(model, ids).generate(count, parallel_chunks=True)


def benchmark(arms):
    report = {}
    for prompt in [
        "Unit 713 displays green. ",
        "端末713の表示は黄色です。",
        "设备713显示红灯。",
    ]:
        paths = {}
        for name, (model, encode, pieces) in arms.items():
            ids = encode(prompt.encode())
            step = (
                mx.compile(model.cached_step)
                if isinstance(model, Transformer)
                else None
            )
            warm = greedy(model, ids, 64, step)
            count = (
                int(np.searchsorted(np.cumsum([len(pieces[i]) for i in warm]), 64)) + 1
            )
            paths[name] = (model, ids, count, step, warm[:count])
        elapsed = {n: [] for n in paths}
        for repeat in range(7):
            for name in list(paths) if repeat % 2 == 0 else reversed(paths):
                model, ids, count, step, expected = paths[name]
                mx.synchronize()
                tic = time.perf_counter()
                got = greedy(model, ids, count, step)
                ms = (time.perf_counter() - tic) * 1000
                if got != expected:
                    raise ValueError("Greedy timing path changed output")
                if repeat:
                    elapsed[name].append(round(ms, 3))
        report[prompt] = {
            n: dict(output_ids=paths[n][2], trials_ms=v, median_ms=statistics.median(v))
            for n, v in elapsed.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=23)
    a = parser.parse_args()
    if not mx.metal.is_available() or a.steps < 1:
        parser.error("Positive step count and Metal are required")
    mx.set_default_device(mx.gpu)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    raw, dev, prior_test = data()
    text = raw.tobytes().decode()
    tokenizer = tokenizer_for(text)
    pieces = byte_pieces(tokenizer)

    def encode(b):
        return tokenizer.encode(b.decode(), add_special_tokens=False)

    corpus = np.array(encode(raw.tobytes()), dtype=np.int32)
    assert len(pieces) == VOCAB and b"".join(pieces[t] for t in corpus) == raw.tobytes()
    # The legacy prose fixture splits English text by byte offset. Trim incomplete
    # UTF-8 at the outer edges; shift an internal split forward to a character boundary.
    dev_rows = []
    for label, q, ans in dev:
        raw_case = q + ans
        offset = len(q)
        while offset < len(raw_case) and raw_case[offset] & 0xC0 == 0x80:
            offset += 1
        dev_rows.append(
            (
                label,
                raw_case[:offset],
                raw_case[offset:].decode(errors="ignore").encode(),
            )
        )
    starts = np.random.default_rng(a.seed).integers(
        0, len(corpus) - LENGTH + 1, (a.steps, 8), dtype=np.int64
    )
    token_byte_lengths = np.array([len(p) for p in pieces], dtype=np.int64)
    offsets = np.concatenate(([0], token_byte_lengths[corpus].cumsum()))
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        macos=platform.mac_ver()[0],
        seed=a.seed,
        steps=a.steps,
        batch=8,
        length=LENGTH,
        vocab=VOCAB,
        corpus_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        ids_sha256=hashlib.sha256(corpus.astype("<i4").tobytes()).hexdigest(),
        offsets_sha256=hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest(),
        dtype="float32",
        train_tokens=starts.size * LENGTH,
        train_bytes=int((offsets[starts + LENGTH] - offsets[starts]).sum()),
        selection="lowest development target bits per byte in each family",
        runs={},
    )
    winner = {}
    experiments = [
        (
            f"photon-{k}-{alpha}-{lr}",
            Config(vocab=VOCAB, width=w, intermediate=h, chunk=k),
            alpha,
            lr,
            True,
        )
        for k, w, h in [(2, 48, 128), (4, 64, 128)]
        for alpha in (0, 0.3)
        for lr in (0.0003, 0.001)
    ]
    experiments += [
        (
            f"transformer-{lr}",
            Config(vocab=VOCAB, width=56, intermediate=136, depth=2),
            0,
            lr,
            False,
        )
        for lr in (0.0003, 0.001)
    ]
    for name, cfg, alpha, lr, hier in experiments:
        mx.random.seed(a.seed)
        model = Photon(cfg) if hier else Transformer(cfg)
        seconds = train(model, corpus, starts, lr, length=LENGTH, alpha=alpha)
        result = evaluate(model, dev_rows, encode, pieces)
        report["runs"][name] = dict(
            config=asdict(cfg),
            alpha=alpha,
            lr=lr,
            seconds=seconds,
            macs=matrix_macs(cfg, LENGTH, hierarchical=hier, alpha=alpha),
            dev=result,
        )
        family = "photon" if hier else "transformer"
        if family not in winner or result["bits_per_byte"] < winner[family][0]:
            winner[family] = (result["bits_per_byte"], name, model)
        print(name, seconds, round(result["bits_per_byte"], 4), flush=True)
    report["selected"] = {k: item[1] for k, item in winner.items()}
    model = winner["photon"][2]
    save(model, a.output_dir / "photon.safetensors", True)
    tokenizer.save_pretrained(a.output_dir / "tokenizer")
    report["tokenizer_sha256"] = hashlib.sha256(
        (a.output_dir / "tokenizer/tokenizer.json").read_bytes()
    ).hexdigest()
    report["checkpoint_sha256"] = hashlib.sha256(
        (a.output_dir / "photon.safetensors").read_bytes()
    ).hexdigest()
    arms = {k: (item[2], encode, pieces) for k, item in winner.items()}
    old, _ = load(HERE / "checkpoints/matched-metal-byte-lm.safetensors")
    arms["published_byte"] = (old, list, [bytes([i]) for i in range(256)])
    fresh = fresh_cases()
    assert all(q not in raw.tobytes() for _, q, _ in fresh)
    assert not {q for _, q, _ in fresh} & {q for _, q, _ in dev_rows + prior_test}
    report["holdout"] = {
        name: evaluate(m, fresh, enc, pcs, generate=True)
        for name, (m, enc, pcs) in arms.items()
    }
    for m, _, _ in arms.values():
        if isinstance(m, Photon):
            m.greedy_chunks = mx.compile(m.greedy_chunks)
    report["latency_to_64_bytes"] = benchmark(arms)
    (a.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
