"""Compare two versions of the opt-in equipment reader using the same bundled models."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter

import mlx.core as mx
from transformers import AutoTokenizer
from compare_trained import hardware_label
from dialogue import BASE, Dialogue
from equipment_memo import ABSTAIN, ACTIONS, EquipmentReader
from run import byte_pieces, load
from tune_corrections import digest

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "equipment_exceptions.json"
PREVIOUS = "ba6a1622e8280a6c946b20b6e4227c14403b6b95"


def cases():
    for lang, values in json.loads(FIXTURE.read_text()).items():
        go, wait, stop = ACTIONS[lang]
        f = {k: v.format(wait=wait, stop=stop, day="{day}") for k, v in values.items()}

        def when(day):
            return f["when"].format(day=day)

        memo = f["target"] + "\n" + f["other"]
        ask = f["ask"]
        dated = memo + "\n" + f["once"]
        clarify = ABSTAIN[lang]
        for name, parts, expected, distractor in [
            ("footer_device", [memo + "\n" + ask + "\n" + f["other"]], go, stop),
            ("footer_page", [memo + "\n" + ask + "\n" + f["footer"]], go, stop),
            (
                "exception_same_memo",
                [memo + "\n" + f["exception"] + "\n" + ask],
                clarify,
                stop,
            ),
            ("exception_later_turn", [memo, f["exception"], ask], clarify, stop),
            ("free_form", [f["free"]], go, stop),
            ("alternatives", [memo, f["alternatives"], ask], clarify, stop),
            ("valid_date", [dated + "\n" + when("2026-12-17")], wait, stop),
            ("outside_date", [dated + "\n" + when("2026-12-18")], go, stop),
            (
                "other_device",
                [memo + "\n" + f["other_once"] + "\n" + when("2026-12-17")],
                go,
                stop,
            ),
            ("missing_date", [dated + "\n" + ask], clarify, stop),
            ("invalid_date", [dated + "\n" + when("2026-02-30")], clarify, stop),
            ("rescinded", [dated, f["cancel"], when("2026-12-17")], go, stop),
            (
                "orphan_cancellation",
                [memo, f["cancel"], when("2026-12-17")],
                clarify,
                stop,
            ),
            (
                "competing_orders",
                [
                    dated
                    + "\n"
                    + f["once"].replace(wait, go)
                    + "\n"
                    + when("2026-12-17")
                ],
                clarify,
                stop,
            ),
            ("standing_order", [memo + "\n" + f["order"] + "\n" + ask], wait, stop),
        ]:
            yield lang, name, parts, expected, distractor


HANDOVER_FIXTURE = HERE / "equipment_handover.json"
BEFORE_HANDOVER = "4d2207e1f4c6d51674afbf3a4133f1d8f2a7c153"


def handover_cases():
    yield from cases()
    from qualify_equipment_memo import EVAL
    from compare_trained import TEMPLATES

    for lang, f in json.loads(HANDOVER_FIXTURE.read_text()).items():
        go, wait, stop = ACTIONS[lang]
        clarify = ABSTAIN[lang]
        colours = {language: pairs for language, _, pairs in TEMPLATES}[lang]
        form = EVAL[lang][0]
        # Distinct inventory records with interleaved signals precede the
        # queried pair. Both arms receive identical padding and questions.
        rows = [f["intro"]] + [
            form.format(i=150 + i, s=colours[i % 3][0]) for i in range(32)
        ]
        memo = "\n".join(rows + [f["pair"]])
        first = f["question"].format(id="017")
        other = f["question"].format(id="17")

        def ask(text, question):
            return text + "\n" + question

        for name, turns, expected, distractor in [
            ("pair_first", [ask(memo, first)], wait, go),
            ("pair_second", [ask(memo, other)], go, wait),
            ("pair_follow", [memo, first, other], go, wait),
            ("pair_ambiguous", [ask(memo, f["ambiguous"])], clarify, go),
            (
                "pair_exception",
                [ask(memo + "\n" + f["condition"], other)],
                clarify,
                wait,
            ),
            ("pair_uncertain", [ask(f["unconfirmed"], first)], clarify, go),
            (
                "pair_duplicate",
                [ask(f["pair"].replace("017", "17"), other)],
                clarify,
                wait,
            ),
            ("pair_missing", [ask(memo, f["question"].format(id="0017"))], clarify, go),
        ]:
            yield lang, name, turns, expected, distractor
        for index in range(6):
            question = f["question"].format(id=str(150 + index))
            yield (
                lang,
                "long_structured",
                [ask("\n".join(rows), question)],
                ACTIONS[lang][index % 3],
                ACTIONS[lang][(index + 1) % 3],
            )


def compare_readout(reader, model, tok):
    from compare_trained import TEMPLATES
    from equipment_memo import feature
    from qualify_equipment_memo import EVAL
    import numpy as np

    total = matches = 0
    for lang, template, pairs in TEMPLATES:
        for idx in range(12):
            for shade, _ in pairs:
                for form in (template, *EVAL[lang][:2]):
                    clause = form.format(
                        id=str(405 + idx), i=str(405 + idx), color=shade, s=shade
                    ).strip()
                    vector = feature(model, tok, clause)
                    reference = int(np.argmax(np.append(vector, 1) @ reader.weights))
                    matches += reader.classify(shade, clause) == reference
                    total += 1
    return dict(matched=matches, total=total)


def previous_reader(folder, revision):
    source = subprocess.check_output(
        ["git", "show", revision + ":Photon-apple/equipment_memo.py"], cwd=HERE
    )
    path = Path(folder) / "previous.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("previous_equipment_reader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EquipmentReader


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--handover",
        action="store_true",
        help="Include two-device narratives and matched long structured controls",
    )
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats must be positive")
    revision = BEFORE_HANDOVER if args.handover else PREVIOUS
    if not mx.metal.is_available():
        ap.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    result = {}
    with tempfile.TemporaryDirectory() as temp:
        previous = previous_reader(temp, revision)
        for checkpoint in ("dialogue", "indirect"):
            weights = BASE / (checkpoint + ".safetensors")
            model, _ = load(weights)
            model.greedy_chunks = mx.compile(model.greedy_chunks)
            mx.eval(model.parameters())
            if checkpoint == "indirect":
                from temporal_terms import install

                install(
                    model,
                    BASE / "temporal-terms.json",
                    checkpoint=weights,
                    guarded=True,
                    on_mismatch="hold_stale",
                    scope_policy="record_ack",
                )
            head = BASE / (
                "equipment-memo.npz"
                if checkpoint == "dialogue"
                else "equipment-memo-indirect.npz"
            )
            readers = {
                k: cls(model, tok, head, weights, BASE / "tokenizer/tokenizer.json")
                for k, cls in (("previous", previous), ("current", EquipmentReader))
            }
            for reader in readers.values():
                warmup = Dialogue(
                    model, tok, pieces, reuse_prefix=True, equipment_reader=reader
                )
                warmup.respond(
                    "Unit 125 displays amber.\nWhich procedure applies for unit 125?"
                )
            rows = []
            for i, (lang, name, turns, gold, other) in enumerate(
                handover_cases() if args.handover else cases()
            ):
                per_arm = {}
                for repeat in range(args.repeats):
                    for arm in list(readers) if (i + repeat) % 2 else reversed(readers):
                        chat = Dialogue(
                            model,
                            tok,
                            pieces,
                            reuse_prefix=True,
                            equipment_reader=readers[arm],
                        )
                        for turn in turns:
                            mx.synchronize()
                            start = perf_counter()
                            answer, _ = chat.respond(turn)
                            ms = 1000 * (perf_counter() - start)
                        if arm not in per_arm:
                            per_arm[arm] = dict(
                                lang=lang,
                                case=name,
                                arm=arm,
                                expected=gold,
                                answer=answer,
                                correct=answer == gold,
                                wrong_device_action=answer == other and other != gold,
                                clarified=answer == ABSTAIN[lang],
                                needed=gold == ABSTAIN[lang],
                                samples_ms=[],
                            )
                        row = per_arm[arm]
                        if answer != row["answer"]:
                            raise RuntimeError(
                                f"Non-repeatable response for {arm}/{lang}/{name}"
                            )
                        row["samples_ms"].append(round(ms, 3))
                for row in per_arm.values():
                    row["ms"] = median(row["samples_ms"])
                    rows.append(row)
            summary = {}
            for arm in readers:
                sub = [r for r in rows if r["arm"] == arm]
                summary[arm] = dict(
                    total=len(sub),
                    correct=sum(r["correct"] for r in sub),
                    wrong_device_action=sum(r["wrong_device_action"] for r in sub),
                    clarified=sum(r["clarified"] for r in sub),
                    needed=sum(r["needed"] for r in sub),
                    unnecessary=sum(r["clarified"] and not r["needed"] for r in sub),
                    median_ms=median(r["ms"] for r in sub),
                )
                if args.handover:
                    summary[arm]["structured_ms"] = median(
                        r["ms"] for r in sub if r["case"] == "long_structured"
                    )
            print(checkpoint, summary, flush=True)
            result[checkpoint] = dict(
                weights=digest(weights),
                readout=digest(head),
                summary=summary,
                rows=rows,
            )
            if args.handover:
                result[checkpoint]["readout_comparison"] = compare_readout(
                    readers["current"], model, tok
                )
    args.output.write_text(
        json.dumps(
            dict(
                baseline=revision,
                repeats=args.repeats,
                handover_fixture=digest(HANDOVER_FIXTURE) if args.handover else None,
                hardware=hardware_label(),
                fixture=digest(FIXTURE),
                checkpoints=result,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
