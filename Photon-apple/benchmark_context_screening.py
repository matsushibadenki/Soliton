"""Replay long PHOTON comparisons with extra excerpts and repeated identifiers."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from benchmark_context_long_competition import CASES, LAYOUTS, NOTES, samples as prior_samples

EXTRA = {
    "en": (
        "A notice was pinned beside the spare key.",
        "The supply list was signed by a different clerk.",
        "The paper backing was removed from the label.",
        "A parcel trolley was left in the corridor.",
        "Someone replaced the empty water jug.",
        "Two visitors waited near the bulletin board.",
        "A folded cloth was put on the windowsill.",
        "The service invoice was tucked into an envelope.",
        "A map of the district was laid on the table.",
    ),
    "ja": (
        "予備鍵の脇に掲示物を留めた。",
        "別の担当者が備品表に署名した。",
        "ラベルの裏紙を剥がした。",
        "台車を廊下に置いた。",
        "空の水差しを交換した。",
        "掲示板の前に来客が二人いた。",
        "折り畳んだ布を窓辺に置いた。",
        "請求書を封筒に入れた。",
        "地区の地図を机に広げた。",
    ),
    "zh": (
        "备用钥匙旁钉了一张通知。",
        "另一名职员签了用品清单。",
        "标签背面的衬纸已撕掉。",
        "手推车被停放在走廊。",
        "有人替换了空水壶。",
        "两名访客在公告板旁等候。",
        "折好的布放在窗台上。",
        "服务账单装进了信封。",
        "一份街区地图摊在桌上。",
    ),
}
PARAPHRASES = {
    "en": ("Which number goes in the handheld so the package pops onto it?",
           "The carrier gave the clerk a sealed intake slip.",
           "The item's entry can be found on a scanner."),
    "ja": ("荷物を手持ち端末に出すときに打つのは何番ですか？",
           "受領した箱の中に受付票が入っていた。",
           "荷物の登録情報は照会機で表示できる。"),
    "zh": ("随包裹一起送来的那张纸上填的是什么号？",
           "经手人把入库回执从外包装里取了下来。",
           "货品档案可在扫描仪上进行检索。"),
}


def record(notes, evidence, code, mode):
    if mode == "native" and code is not None:
        header = f"Internet Engineering Task Force (IETF)\nRequest for Comments: {code}"
        return "\n\n".join([header, *notes, evidence])
    field = f"\nRecord ID: {code}" if code is not None else ""
    return "\n\n".join([*notes, evidence + field])


def extended_cases():
    for language, variants in CASES.items():
        for mode in ("expanded", "native"):
            extra = EXTRA[language] if mode == "expanded" else ()
            notes = NOTES[language]
            for (question, first, second), (kind, left, right, expected) in zip(variants, LAYOUTS, strict=True):
                pair = revisions("record", (
                    record((*notes[:5], *extra), first, left, mode),
                    record((*notes[1:], *reversed(extra)), second, right, mode),
                ))
                for sources in (pair, pair[::-1]):
                    yield question_case(mode + "-" + kind, language, "record", sources, question, expected)
        question, first, second = PARAPHRASES[language]
        pair = revisions("record", (
            record((*notes[:5], *EXTRA[language]), first, "1274", "native"),
            record((*notes[1:], *reversed(EXTRA[language])), second, "6503", "native"),
        ))
        for sources in (pair, pair[::-1]):
            yield question_case("expanded-native-paraphrase", language, "record", sources,
                                question, "1274" if language == "zh" else "6503")


def background_cases():
    for language, (question, receipt, scanner) in PARAPHRASES.items():
        target, rival = (receipt, scanner) if language == "zh" else (scanner, receipt)
        notes = NOTES[language]
        # Both versions describe the requested event. One may lack a
        # publication number, so dropping the shared evidence would be unsafe.
        for right in ("6503", None):
            kind = "shared-answer" if right else "shared-unlabelled"
            pair = revisions("record", (
                record((*notes[:5], *EXTRA[language], rival), target, "1274", "native"),
                record((*notes[1:], *reversed(EXTRA[language])), target, right, "native"),
            ))
            for sources in (pair, pair[::-1]):
                yield question_case(kind, language, "record", sources, question, None)


def samples(directory):
    return [*prior_samples(directory), *extended_cases()]


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--cohort", choices=("all", "extended", "earlier-long", "background"), default="all")
    parser.add_argument("--language", choices=CASES)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.cohort == "all":
        cases = samples(args.source_dir)
    elif args.cohort == "extended":
        cases = list(extended_cases())
    elif args.cohort == "background":
        cases = list(background_cases())
    else:
        from benchmark_context_long_competition import long_cases

        cases = list(long_cases())
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases)
    else:
        report = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(report, ensure_ascii=False))
