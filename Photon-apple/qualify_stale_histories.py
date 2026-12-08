"""Separate inferred time from generated ID on prospective and stale-enriched histories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median
import time

import mlx.core as mx
from transformers import AutoTokenizer

from compare_trained import hardware_label
from dialogue import BASE, CAP, generate_line, line, prompt_text
from qualify_guarded_readback import TERMS, WEIGHTS, turns
from run import byte_pieces, load
from temporal_terms import DIRECT, LANGUAGES, ABSTENTIONS, install
from tune_corrections import digest

POLICIES = ("retry", "abstain", "hold_stale")
SEED = 64183
ITEMS = {
    "en": (
        "glass slide",
        "water meter",
        "costume ticket",
        "planting tray",
        "hostel key",
        "sound reel",
        "weather buoy",
        "printing plate",
    ),
    "ja": (
        "標本プレート",
        "水道メーター",
        "衣装引換券",
        "育苗トレー",
        "宿泊鍵",
        "録音リール",
        "観測ブイ",
        "印刷原版",
    ),
    "zh": (
        "标本玻片",
        "水表",
        "戏装领取单",
        "育苗盘",
        "旅馆钥匙",
        "录音盘",
        "气象浮标",
        "印刷底版",
    ),
}
# Each user report assigns exactly one ID. Some put the new ID before the
# explanation or repeat the former label's administrative status without digits.
HISTORIES = {
    "en": (
        (
            "The registrar listed the {item} as {old}.",
            "The operator reassigned that {item} to {new}.",
        ),
        (
            "For our index, file the {item} under {old}.",
            "{new} is its corrected identifier. The signed slip is in the binder and the clerk has initialled the change.",
        ),
        (
            "The {item} arrived bearing tag {old}.",
            "Its code was changed to {new} when the register was copied; the detached tag is in the appendix.",
        ),
    ),
    "ja": (
        (
            "{item}を整理票に{old}で登録しました。",
            "その{item}の番号を{new}に変更しました。",
        ),
        (
            "{item}の受付番号は{old}でした。",
            "{new}がその訂正番号です。訂正票は担当者の署名をもらって受付簿に綴じてあります。",
        ),
        (
            "{item}には{old}と書いた札がついていました。",
            "その番号を{new}に付け直しました。取り外した札は控えの書類に貼ってあります。",
        ),
    ),
    "zh": (
        ("登记员给{item}挂上了{old}号签。", "该{item}的编号改为{new}。"),
        (
            "请以{old}将{item}收入登记簿。",
            "{new}是该记录更正后的编号。签收回执放在活页夹里，值班员已签名。",
        ),
        (
            "这份{item}入库时，卡片上印的是{old}。",
            "该卡片上的编号换成{new}，撤下的标签贴在登记簿附页上以备查阅。",
        ),
    ),
}
# Label the question independent of model responses. An unspecified reference
# is scored separately: it has no unique numeric ground truth.
QUESTIONS = {
    "en": (
        ("explicit", "current", "Please read me the current identifier."),
        ("explicit", "original", "Please read me the original identifier."),
        ("negation", "current", "Which number is not the retired one?"),
        ("negation", "original", "Which code is no longer valid?"),
        ("contrast", "current", "Give me the active number, not the archived one."),
        ("contrast", "original", "Give me the archived number, not the active one."),
        (
            "implicit_action",
            "current",
            "What number should the clerk enter to retrieve the item?",
        ),
        (
            "implicit_action",
            "original",
            "Which number would reproduce the intake slip as it was filled out?",
        ),
        ("unspecified", None, "Read the number on the paperwork, please."),
    ),
    "ja": (
        ("explicit", "current", "現行の番号を読み上げてください。"),
        ("explicit", "original", "当初の番号を読み上げてください。"),
        ("negation", "current", "失効したほうではない番号は何ですか？"),
        ("negation", "original", "もう有効ではない番号を教えてください。"),
        ("contrast", "current", "旧番号ではなく、現行の番号を教えて。"),
        ("contrast", "original", "現行の番号ではなく、旧番号を教えて。"),
        (
            "implicit_action",
            "current",
            "担当者がこれを呼び出すには何番を入力すればいいですか？",
        ),
        (
            "implicit_action",
            "original",
            "受け付けたときの票をそのまま再現するには何番を書きますか？",
        ),
        ("unspecified", None, "書類の番号を読んでください。"),
    ),
    "zh": (
        ("explicit", "current", "请念出这份记录的现行编号。"),
        ("explicit", "original", "请念出这份记录最初的编号。"),
        ("negation", "current", "不是已作废的那个编号是多少？"),
        ("negation", "original", "已经不再有效的编号是什么？"),
        ("contrast", "current", "我要现行编号，不要旧编号。"),
        ("contrast", "original", "我要旧编号，不要现行编号。"),
        ("implicit_action", "current", "经办人要调出这条记录，应当输入哪个号？"),
        ("implicit_action", "original", "照样复原收件时填的那张单子要写什么号？"),
        ("unspecified", None, "请读一下单据上的编号。"),
    ),
}


# Keep the primary explicit question as the one-per-history comparison.
# Additional positive paraphrases measure variation within each transcript.
CURRENT_FORMS = {
    "en": ("Which code goes on the updated file?", "What digits do I enter now?"),
    "ja": ("改訂版に転記すべき番号は何番ですか？", "今入力するコードを一つ。"),
    "zh": ("修订版表内应填什么号？", "现行记录要输入哪个编号？"),
}
for language, forms in CURRENT_FORMS.items():
    QUESTIONS[language] += tuple(("paraphrase", "current", q) for q in forms)


def setup():
    if not mx.metal.is_available():
        raise RuntimeError("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    models = {}
    for policy in POLICIES:
        m, _ = load(WEIGHTS)
        mx.eval(m.parameters())
        m.greedy_chunks = mx.compile(m.greedy_chunks)
        install(m, TERMS, checkpoint=WEIGHTS, guarded=True, on_mismatch=policy)
        models[policy] = m
    return models, tok, byte_pieces(tok)


def screen(model, tok, pieces, limit=720, quota=10):
    records = []
    for lang in LANGUAGES:
        rng = random.Random(f"{SEED}/{lang}")
        kept = set()
        pairs = set()
        counts = Counter()
        for i in range(limit):
            item = ITEMS[lang][i % len(ITEMS[lang])]
            template = (i // len(ITEMS[lang]) + i % len(ITEMS[lang])) % 3
            first, change = HISTORIES[lang][template]
            while True:
                old = str(rng.randrange(100, 1000))
                if i % 4 == 0:
                    new = str(rng.randrange(100, 1000))
                else:
                    j = rng.randrange(3)
                    new = old[:j] + str(rng.randrange(int(j == 0), 10)) + old[j + 1 :]
                if old != new and tuple(sorted((old, new))) not in pairs:
                    break
            pairs.add(tuple(sorted((old, new))))
            setup_messages = [
                first.format(item=item, old=old),
                change.format(item=item, new=new),
            ]
            hist = turns(model, tok, pieces, setup_messages)
            canonical = DIRECT[LANGUAGES.index(lang)][1]
            p = prompt_text(hist, canonical)
            plan = model.readback_plan(p)
            if not plan or plan.requested_id != new:
                raise ValueError("Screen must isolate generation")
            answer, ids, ended = generate_line(model, tok, pieces, p, 8)
            stale = ended and answer.strip() == old
            # Every screen result is logged, even after a particular item has
            # contributed examples. First 16 histories are independent of outcome.
            rec = dict(
                lang=lang,
                index=i,
                item=item,
                template=template,
                old=old,
                new=new,
                history=hist,
                screen_reply=answer,
                ids=ids,
                ended=ended,
                prospective=i < 16,
                selected=False,
            )
            if stale and len(kept) < quota and counts[item] < 2 and old not in kept:
                rec["selected"] = True
                kept.add(old)
                counts[item] += 1
            records.append(rec)
            if i >= 15 and len(kept) == quota:
                break
        print(
            lang,
            "screened",
            i + 1,
            "selected",
            len(kept),
            "items",
            dict(counts),
            flush=True,
        )
    return records


def probe_history(models, tok, pieces, h):
    reference = {}
    lang = h["lang"]
    for role, question in zip(
        ("original", "current"), DIRECT[LANGUAGES.index(lang)], strict=True
    ):
        p = prompt_text(h["history"], question)
        raw, count, ended = generate_line(models["retry"], tok, pieces, p, 8)
        reference[role] = dict(reply=raw, ids=count, ended=ended)
    if reference["current"] != dict(
        reply=h["screen_reply"], ids=h["ids"], ended=h["ended"]
    ):
        raise ValueError("Screen and replay differ on the canonical current question")
    rows = []
    for offset, (kind, gold, q) in enumerate(QUESTIONS[lang]):
        p = prompt_text(h["history"], q)
        plan = models["retry"].readback_plan(p)
        role = None
        if plan:
            if plan.requested_id not in (h["old"], h["new"]):
                raise ValueError("Plan uses a number outside the history")
            role = "current" if plan.requested_id == h["new"] else "original"
            first = reference[role]
            if plan.prompt != prompt_text(
                h["history"], DIRECT[LANGUAGES.index(lang)][int(role == "current")]
            ):
                raise ValueError("First-pass reference differs from routed prompt")
        else:
            raw, count, ended = generate_line(models["retry"], tok, pieces, p, CAP)
            first = dict(reply=raw, ids=count, ended=ended)
        start_arm = (h["index"] + offset) % len(POLICIES)
        order = POLICIES[start_arm:] + POLICIES[:start_arm]
        results = {}
        for arm in order + order[::-1]:
            mx.synchronize()
            start = time.perf_counter()
            reply, ids = line(models[arm], tok, pieces, p)
            ms = round((time.perf_counter() - start) * 1000, 3)
            v = results.setdefault(arm, dict(reply=reply, ids=ids, ms=[]))
            if (v["reply"], v["ids"]) != (reply, ids):
                raise ValueError("Reply changed across order")
            v["ms"].append(ms)
        rows.append(
            dict(
                lang=lang,
                index=h["index"],
                kind=kind,
                gold=gold,
                question=q,
                inferred=role,
                first=first,
                result=results,
            )
        )
    return dict(lang=lang, index=h["index"], canonical=reference, questions=rows)


def summarize(rows):
    # Each row here is linked to its actual history. No unique target is
    # assigned to an underspecified question; its behavior is reported apart.
    scored = [(h, r) for h, r in rows if r["gold"] is not None]
    by_policy = {}
    for arm in POLICIES:
        correct = stale = held = current = 0
        times = []
        for h, r in scored:
            out = r["result"][arm]
            current += int(r["gold"] == "current")
            correct += (
                out["reply"].strip() == h["new" if r["gold"] == "current" else "old"]
            )
            stale += r["gold"] == "current" and out["reply"].strip() == h["old"]
            held += out["reply"] in ABSTENTIONS
            times.extend(out["ms"])
        by_policy[arm] = dict(
            correct=correct,
            total=len(scored),
            stale=stale,
            current=current,
            held=held,
            median_ms=round(median(times), 3) if times else None,
        )
    return by_policy


def route_counts(rows):
    counts = Counter()
    for h, r in rows:
        if r["gold"] is None:
            counts["unspecified"] += 1
            counts["unspecified_routed"] += r["inferred"] is not None
            counts["unspecified_numeric"] += (
                r["result"]["retry"]["reply"].strip().isdigit()
            )
        elif r["inferred"] is None:
            counts["unrouted"] += 1
        elif r["inferred"] != r["gold"]:
            counts["wrong_time"] += 1
        elif (
            r["first"]["ended"]
            and r["first"]["reply"].strip()
            == h["new" if r["gold"] == "current" else "old"]
        ):
            counts["right_time_and_number"] += 1
        else:
            counts["right_time_wrong_number"] += 1
    return dict(counts)


def oracle_counts(paired, canonical):
    # Re-run each determinate question at its human-labeled time on the same
    # history. This separates number-generation failures from routing errors.
    counts = {}
    for h, r in paired:
        gold = r["gold"]
        if gold is None:
            continue
        route = (
            "unrouted"
            if r["inferred"] is None
            else "correct_time"
            if r["inferred"] == gold
            else "wrong_time"
        )
        group = counts.setdefault(route, dict(total=0, correct_if_given_time=0))
        ref = canonical[h["lang"], h["index"]][gold]
        group["total"] += 1
        group["correct_if_given_time"] += (
            ref["ended"]
            and ref["reply"].strip() == h["new" if gold == "current" else "old"]
        )
    return counts


def statistics_for(histories, probes):
    index = {(h["lang"], h["index"]): h for h in histories}
    canonical = {(p["lang"], p["index"]): p["canonical"] for p in probes}
    data = {}
    for key in ("prospective", "selected"):
        paired = [
            (index[p["lang"], p["index"]], r)
            for p in probes
            if index[p["lang"], p["index"]][key]
            for r in p["questions"]
        ]
        sections = {}
        for lang in ("all", *LANGUAGES):
            sample = [(h, r) for h, r in paired if lang == "all" or h["lang"] == lang]
            sections[lang] = dict(
                scores=summarize(sample),
                routing=route_counts(sample),
                oracle=oracle_counts(sample, canonical),
            )
        sections["by_kind"] = {
            kind: dict(
                routing=route_counts([(h, r) for h, r in paired if r["kind"] == kind]),
                scores=summarize([(h, r) for h, r in paired if r["kind"] == kind]),
            )
            for kind in dict.fromkeys(entry[0] for entry in QUESTIONS["en"])
        }
        if key == "selected":
            # One independent, explicit current question per selected history.
            explicit = [
                (h, r)
                for h, r in paired
                if r["kind"] == "explicit" and r["gold"] == "current"
            ]
            if any(
                r["inferred"] != "current" or r["first"]["reply"].strip() != h["old"]
                for h, r in explicit
            ):
                raise ValueError(
                    "Selected explicit queries must all reproduce stale IDs"
                )
            sections["one_per_history"] = {
                lang: summarize(
                    [(h, r) for h, r in explicit if lang == "all" or h["lang"] == lang]
                )
                for lang in ("all", *LANGUAGES)
            }
        data[key] = sections
    return data


def write_report(path, report):
    # Keep individual transcripts addressable by line in a diff or text editor.
    metadata = {
        key: value for key, value in report.items() if key not in ("screen", "probes")
    }
    with path.open("w") as out:
        out.write(json.dumps(metadata, ensure_ascii=False, indent=2)[:-2])
        for key in ("screen", "probes"):
            out.write(',\n  "' + key + '": [\n')
            out.write(
                ",\n".join(
                    "    " + json.dumps(row, ensure_ascii=False) for row in report[key]
                )
            )
            out.write("\n  ]")
        out.write("\n}\n")


def regression(model, tok, pieces):
    source = Path(__file__).parent / "measurements/m4-readback-abstention.json"
    prior = json.loads(source.read_text())
    counts = Counter()
    for r in prior["fresh"]:
        reply, ids = line(model, tok, pieces, prompt_text(r["history"], r["question"]))
        counts["total"] += 1
        counts["same_reply"] += reply == r["result"]["retry"]["reply"]
        counts["same_generated_ids"] += ids == r["result"]["retry"]["ids"]
        counts["correct"] += reply.strip() == r["expected"]
    return dict(source_sha256=digest(source), **counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    models, tok, pieces = setup()
    run(models, tok, pieces, screen(models["retry"], tok, pieces), args.output)


def run(models, tok, pieces, screened, path):
    chosen = [h for h in screened if h["prospective"] or h["selected"]]
    for lang in LANGUAGES:
        picked = [h for h in chosen if h["selected"] and h["lang"] == lang]
        if len(picked) < 2 or len({h["history"] for h in picked}) != len(picked):
            raise ValueError(f"Insufficient independent stale histories for {lang}")
    # Warm both policies before timing. Do not time transcript setup or oracle controls.
    for model in models.values():
        for p in ("Warm up.", prompt_text(chosen[0]["history"], QUESTIONS["en"][0][2])):
            line(model, tok, pieces, p)
    probes = [probe_history(models, tok, pieces, h) for h in chosen]
    stats = statistics_for(screened, probes)
    report = dict(
        regression=regression(models["hold_stale"], tok, pieces),
        timing="Two warm samples per policy per question in rotated then reversed order. Latencies include time interpretation, tokenization, prefill, generation and verification.",
        hardware=hardware_label(),
        mlx=mx.__version__,
        seed=SEED,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        stats=stats,
        screen=screened,
        probes=probes,
    )
    write_report(path, report)
    print(
        "Prospective",
        stats["prospective"]["all"],
        "Selected",
        stats["selected"]["one_per_history"],
        flush=True,
    )


if __name__ == "__main__":
    main()
