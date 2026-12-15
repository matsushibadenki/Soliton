"""Held-out paired evidence with one supporting revision, two, or neither."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions


# Each subject has two descriptions in the same language as its query.
# The third case pairs two different subjects unrelated to the question.
SUBJECTS = {
    "en": (
        ("Which number describes getting across a river in a car without a bridge?",
         "A ferry carries road vehicles between the two banks.",
         "Automobiles board a boat for the crossing to the opposite shore."),
        ("Which reference covers shrinking the load for a journey by removing moisture from fruit?",
         "The hikers pack dehydrated apple slices to save weight.",
         "Drying the pears makes them lighter to carry on the trail."),
        ("Which number applies to restoring sound from the grooves of a disc?",
         "A turntable plays vinyl records using a stylus.",
         "The needle tracks a rotating record and reproduces the music."),
        ("Which code describes finding the direction of travel without seeing the sun?",
         "A magnetic compass points north even in fog.",
         "The magnetized needle guides navigation on cloudy days."),
    ),
    "ja": (
        ("橋がない川で車ごと対岸へ渡る手段は何番ですか？",
         "フェリーが両岸の間で自動車を運んでいる。", "乗用車を船に載せて向こう岸まで運ぶ。"),
        ("果物の水分を抜いて旅の荷物を軽くする工夫は何番ですか？",
         "登山者は重量を減らすため乾燥リンゴを携帯する。", "梨を干すと山道で持ち歩くときに軽くなる。"),
        ("円盤の溝から音を再現する方法は何番ですか？",
         "ターンテーブルでは針を使ってレコードを再生する。", "回転する音盤を針がなぞり音楽が流れる。"),
        ("太陽が見えないときに進む方角を知る道具は何番ですか？",
         "磁気コンパスは霧の中でも北を示す。", "曇天でも磁石の針を頼りに進路を決められる。"),
    ),
    "zh": (
        ("没有桥时连人带车过河的方式，记录编号是多少？",
         "渡轮在两岸之间运送汽车。", "轿车开上船后随船抵达对岸。"),
        ("去除水果中的水分以减轻行李重量的办法，记录编号是多少？",
         "徒步者携带脱水苹果片以减少负担。", "梨晒干后更轻，适合在山路上随身携带。"),
        ("从圆盘沟槽中还原声音的方式，记录编号是多少？",
         "电唱机利用唱针播放黑胶唱片。", "针尖沿旋转的唱片移动，重现音乐。"),
        ("看不到太阳时辨别前进方向的工具，记录编号是多少？",
         "磁罗盘在雾中仍能指北。", "阴天可以依靠磁针确定航向。"),
    ),
}


def cases():
    for language, topics in SUBJECTS.items():
        for index, (question, first, equivalent) in enumerate(topics):
            distractor = topics[(index + 1) % len(topics)][1]
            unrelated = topics[(index + 2) % len(topics)][1]
            for kind, left, right in (("unique", first, distractor), ("shared", first, equivalent),
                                      ("absent", unrelated, distractor)):
                sources = revisions("sample", (left + "\nRecord ID: 1274", right + "\nRecord ID: 6503"))
                if index % 2:
                    sources.reverse()
                yield question_case(kind, language, "sample", sources, question, "1274" if kind == "unique" else None)


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--previous", type=Path, help="Include the previous probes and cached NOAA cases")
    parser.add_argument("--language", choices=("en", "ja", "zh"))
    parser.add_argument("--without-replay", type=Path, metavar="FIT_JSON",
                        help="Use the training report's pre-replay limits for an in-process ablation")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.without_replay:
        from context_semantic import SHARED_LIMITS
        if args.gateway:
            parser.error("The ablation requires in-process evaluation")
        fit = json.loads(args.without_replay.read_text())
        if fit["withReplay"] != SHARED_LIMITS:
            parser.error("Calibration differs from the active configuration")
        SHARED_LIMITS.update(fit["withoutReplay"])
    samples = list(cases())
    if args.previous:
        from benchmark_context_meaning import hydrology_cases, probe_cases
        samples = [*probe_cases(), *hydrology_cases(args.previous), *samples]
    if args.language:
        samples = [sample for sample in samples if sample[1]["language"] == args.language]
    if args.gateway:
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway,
                                  samples=samples)
    else:
        report = evaluate(reverse=args.reverse, samples=samples)
    print(json.dumps(report, ensure_ascii=False))
