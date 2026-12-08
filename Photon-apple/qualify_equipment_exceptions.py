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


def previous_reader(folder):
    source = subprocess.check_output(
        ["git", "show", PREVIOUS + ":Photon-apple/equipment_memo.py"], cwd=HERE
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
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    result = {}
    with tempfile.TemporaryDirectory() as temp:
        previous = previous_reader(temp)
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
            for i, (lang, name, turns, gold, other) in enumerate(cases()):
                for arm in list(readers) if i % 2 else reversed(readers):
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
                    rows.append(
                        dict(
                            lang=lang,
                            case=name,
                            arm=arm,
                            expected=gold,
                            answer=answer,
                            correct=answer == gold,
                            wrong_device_action=answer == other and other != gold,
                            clarified=answer == ABSTAIN[lang],
                            needed=gold == ABSTAIN[lang],
                            ms=round(ms, 3),
                        )
                    )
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
            print(checkpoint, summary, flush=True)
            result[checkpoint] = dict(
                weights=digest(weights),
                readout=digest(head),
                summary=summary,
                rows=rows,
            )
    args.output.write_text(
        json.dumps(
            dict(
                baseline=PREVIOUS,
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
