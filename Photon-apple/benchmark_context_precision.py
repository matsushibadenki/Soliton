"""Replay semantic routing and test closely related passages with different facts."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from benchmark_context_meaning import hydrology_cases, probe_cases
from benchmark_context_sleep import cases as replay_cases


# One supporting revision, two supporting revisions, and missing evidence.
# Questions and labels were fixed for both arms.
CONTRASTS = {
    "en": (
        ("Which reference describes the headset announcing a depleted battery?",
         "The headset plays a warning tone when its charge is low.",
         "The headset plays a confirmation tone when pairing succeeds.", "1274"),
        ("Which number describes the fountain being switched off in freezing weather?",
         "The courtyard fountain shuts down during a frost.",
         "The pump is stopped whenever temperatures drop below freezing.", None),
        ("Which identifier covers reporting the weight of a sample to the operator?",
         "The sample chamber reports its internal temperature.",
         "The sample chamber reports its humidity level.", None),
    ),
    "ja": (
        ("ヘッドセットが電池残量の低下を知らせる仕組みは何番ですか？",
         "充電が残り少ないとヘッドセットから警告音が鳴る。",
         "接続に成功するとヘッドセットから確認音が鳴る。", "1274"),
        ("凍るほど寒い日に噴水を止める運用は何番ですか？",
         "霜が降りると中庭の噴水は運転を停止する。",
         "気温が氷点下に下がったらポンプを切る。", None),
        ("試料の重さを作業者に知らせる仕組みは何番ですか？",
         "試料を入れた容器は内部温度を表示する。",
         "試料を入れた容器は内部の湿度を表示する。", None),
    ),
    "zh": (
        ("耳机在电池快用完时发出提醒的功能，记录编号是多少？",
         "电量不足时，头戴式设备会响起警报声。",
         "配对成功时，头戴式设备会响起确认提示音。", "1274"),
        ("冷到会结冰的时候暂停喷泉的措施，记录编号是多少？",
         "出现霜冻时，庭院水景会停止运转。",
         "气温降到冰点以下时，喷水泵会关闭。", None),
        ("把样品的重量显示给操作员的功能，记录编号是多少？",
         "样品舱会显示内部温度。",
         "样品舱会显示内部湿度。", None),
    ),
}


def contrast_cases():
    for language, examples in CONTRASTS.items():
        for kind, (question, first, second, expected) in zip(("distinct", "equivalent", "absent"), examples, strict=True):
            sources = revisions("record", (first + "\nRecord ID: 1274", second + "\nRecord ID: 6503"))
            yield question_case("contrast-" + kind, language, "record", sources, question, expected)


def samples(directory):
    return [*probe_cases(), *hydrology_cases(directory), *replay_cases(), *contrast_cases()]


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--language", choices=CONTRASTS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    cases = [case for case in samples(args.source_dir) if not args.language or case[1]["language"] == args.language]
    cases = [case for case in cases for _ in range(args.repeat)]
    if args.gateway:
        result = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases)
    else:
        result = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(result, ensure_ascii=False))
