"""Replay three-language question pairs that hold the source texts fixed."""

import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from context_photon import UNAVAILABLE
from test_context_passages import evaluate, evaluate_gateway

# Each pair holds the wording, chronology, source order and IDs constant.
# Only the requested value changes between the two answerable questions.
LANGUAGES = {
    "en": (
        ("The spring carriage releases at {} kg during inspection.",
         "Which identifier describes the sliding assembly letting go at {} kg?",
         "Which identifier describes the sliding assembly letting go at 12 kg or above?",
         "Which identifier describes the sliding assembly letting go?"),
        ("The optical gate opens at {} ms during the timing check.",
         "Which identifier describes the light barrier unblocking at {} ms?",
         "Which identifier describes the light barrier unblocking at 120 ms or more?",
         "Which identifier describes the light barrier unblocking?"),
        ("The bell activates at {} kPa during the pressure test.",
         "Which identifier describes the audible signal sounding at {} kPa?",
         "Which identifier describes the audible signal sounding at 35 kPa or higher?",
         "Which identifier describes the audible signal sounding?"),
    ),
    "ja": (
        ("点検中、ばね付きの台車は{} kgで固定が外れる。",
         "スライドする部品が{} kgで解放される記録の番号を教えてください。",
         "スライドする部品が12 kg以上で解放される記録の番号を教えてください。",
         "スライドする部品の固定を外す記録の番号を教えてください。"),
        ("時間の検査で光学ゲートは{} msで開く。",
         "光の通り道を{} msで開放する記録の番号を教えてください。",
         "光の通り道を120 ms以上で開放する記録の番号を教えてください。",
         "光の通り道を開放する記録の番号を教えてください。"),
        ("圧力試験では{} kPaでベルが鳴る。",
         "音で知らせる装置が{} kPaで作動する記録の番号を教えてください。",
         "音で知らせる装置が35 kPa以上で作動する記録の番号を教えてください。",
         "音で知らせる装置が作動する記録の番号を教えてください。"),
    ),
    "zh": (
        ("检查时，弹簧滑台在 {} kg 时松开固定件。",
         "滑动组件在 {} kg 时解除固定，记录编号是多少？",
         "滑动组件在 12 kg 或更高时解除固定，记录编号是多少？",
         "滑动组件解除固定的记录编号是多少？"),
        ("计时检查时，光学闸门在 {} ms 时打开。",
         "遮光装置在 {} ms 时放行，记录编号是多少？",
         "遮光装置在 120 ms 或更长时间时放行，记录编号是多少？",
         "遮光装置放行的记录编号是多少？"),
        ("压力测试时，铃铛在 {} kPa 下响起。",
         "发声提示装置在 {} kPa 下启动，记录编号是多少？",
         "发声提示装置在 35 kPa 或更高时启动，记录编号是多少？",
         "发声提示装置启动的记录编号是多少？"),
    ),
}
VALUES = (("12", "18", "15"), ("120", "150", "135"), ("35", "42", "38"))
EXACT_LOOKUP = {
    "en": "Which identifier states that {}?",
    "ja": "{}記録の番号を教えてください。",
    "zh": "{}，记录编号是多少？",
}
UNRELATED = {
    "en": "Which identifier describes rainfall at 12 kg?",
    "ja": "降水を12 kgで測る記録の番号を教えてください。",
    "zh": "在 12 kg 时测量降水，记录编号是多少？",
}
OPPOSITE = {
    "en": "Which identifier states that the spring carriage locks at 12 kg during inspection?",
    "ja": "点検中、ばね付きの台車は12 kgで固定される記録の番号を教えてください。",
    "zh": "检查时，弹簧滑台在 12 kg 时锁住固定件，记录编号是多少？",
}
IDS = (("1274", "6503"), ("4198", "2674"), ("0487", "7318"))


def cases():
    for language, families in LANGUAGES.items():
        for i, (source, template, bounded, unqualified) in enumerate(families):
            first, second, absent = VALUES[i]
            codes = IDS[i]
            record = f"measurement-{i + 1}"
            texts = tuple(source.format(value) + "\nRecord ID: " + code
                          for value, code in zip((first, second), codes, strict=True))
            for reverse in (False, True):
                entries = revisions(record, texts)
                if reverse:
                    entries.reverse()
                for category, question, answer in (
                    ("paraphrase-first", template.format(first), codes[0]),
                    ("paraphrase-second", template.format(second), codes[1]),
                    ("exact-first", EXACT_LOOKUP[language].format(source.format(first).rstrip("。.")), codes[0]),
                    ("exact-second", EXACT_LOOKUP[language].format(source.format(second).rstrip("。.")), codes[1]),
                    ("absent-value", template.format(absent), None),
                    ("range", bounded, None),
                    ("unqualified", unqualified, None),
                ):
                    yield question_case(category, language, record, entries, question, answer)
                if i == 0:
                    yield question_case("unrelated-with-value", language, record, entries, UNRELATED[language], None)
                    yield question_case("opposite-with-value", language, record, entries, OPPOSITE[language], None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--learned-only", action="store_true")
    args = parser.parse_args()
    samples = list(cases())
    if args.gateway:
        result = evaluate_gateway(args.gateway, baseline=args.baseline_gateway,
                                  reverse=args.reverse, samples=samples)
    else:
        result = evaluate(samples=samples, reverse=args.reverse,
                          allocations=args.allocations, learned_only=args.learned_only)
    result["unavailable"] = UNAVAILABLE
    print(json.dumps(result, ensure_ascii=False, indent=2))
