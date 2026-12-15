"""Evaluate version lookup on similar descriptions of different conditions."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from benchmark_context_precision import samples as earlier_cases
from train_context_sleep import LESSONS, QUESTIONS, TRANSLATIONS


# Shared evidence, different conditions, a missing fact, and text that
# differs by a measurement. Two supporting passages always require abstention.
FACT_PAIRS = {
    "en": (
        ("Which number concerns preventing the lens from getting misty?",
         "The camera heater keeps condensation off the front glass.",
         "A warm element prevents fog from building up on the lens.", None),
        ("Which code applies to the cabinet unlocking after the hazard is cleared?",
         "The locker releases the bolt once the emergency reset finishes.",
         "The locker releases the bolt when a staff badge is scanned.", "1274"),
        ("Which number applies to a floor panel reporting excessive vibration?",
         "The floor monitor measures surface temperature.",
         "The floor monitor measures the load applied to the platform.", None),
        ("Which number describes calibration at 20 °C?",
         "The sensor is calibrated at 20 °C before inspection.",
         "The sensor is calibrated at 35 °C before inspection.", "1274"),
    ),
    "ja": (
        ("レンズの曇りを防ぐ仕組みは何番ですか？",
         "カメラのヒーターで前面ガラスの結露を防ぐ。",
         "発熱体でレンズを温めると曇りが付かない。", None),
        ("危険が去ったあとに収納庫を開けられる仕組みは何番ですか？",
         "緊急リセットが完了するとロッカーのかんぬきが外れる。",
         "職員証を読み取るとロッカーのかんぬきが外れる。", "1274"),
        ("床の機器が異常な振動を報告する仕組みは何番ですか？",
         "床面の監視装置が表面温度を測定する。",
         "床面の監視装置がかかった荷重を測定する。", None),
        ("20 ℃での校正を説明する番号は何番ですか？",
         "検査前にセンサーを20 ℃で校正する。",
         "検査前にセンサーを35 ℃で校正する。", "1274"),
    ),
    "zh": (
        ("防止镜头起雾的功能，记录编号是多少？",
         "相机加热器可防止前镜片凝结水汽。",
         "加热元件给镜头升温，以免玻璃蒙上雾气。", None),
        ("危险解除后打开储物柜的功能，记录编号是多少？",
         "完成紧急复位后，柜锁的插销会松开。",
         "刷员工证后，柜锁的插销会松开。", "1274"),
        ("地板装置报告过强振动的功能，记录编号是多少？",
         "地面监测仪测量表面温度。",
         "地面监测仪测量平台受到的载荷。", None),
        ("在 20 ℃ 下做校准的记录编号是多少？",
         "传感器在检查前会在 20 ℃ 下校准。",
         "传感器在检查前会在 35 ℃ 下校准。", "1274"),
    ),
}


def fact_cases():
    kinds = ("shared", "condition", "missing", "measurement")
    for language, examples in FACT_PAIRS.items():
        for kind, (question, first, second, expected) in zip(kinds, examples, strict=True):
            sources = revisions("record", (first + "\nRecord ID: 1274", second + "\nRecord ID: 6503"))
            if kind in ("condition", "measurement"):
                sources.reverse()
            yield question_case("fact-" + kind, language, "record", sources, question, expected)



# Each language exercises a paraphrased condition, a named sensor that
# distinguishes nearly identical passages, and a capability absent from both.
PHRASE_CONTROLS = {
    "en": (
        ("Which code covers the runway lights flashing in poor visibility?",
         "The runway lights start to flash when visibility drops.",
         "Airfield lamps pulse when thick fog obscures the tarmac.", None),
        ("Which number describes the rain sensor closing the hatch?",
         "The rain sensor closes the hatch.", "The wind sensor closes the hatch.", "1274"),
        ("Which code describes the museum lending umbrellas?",
         "The museum lends headsets to visitors.", "The museum loans wheelchairs to visitors.", None),
    ),
    "ja": (
        ("視界が悪いときの滑走路灯は何番ですか？",
         "視界が悪いときは滑走路灯が点滅する。", "霧が濃いと飛行場の照明は明滅する。", None),
        ("雨センサーがハッチを閉める仕組みは何番ですか？",
         "雨センサーがハッチを閉める。", "風センサーがハッチを閉める。", "1274"),
        ("博物館で傘を貸し出すサービスは何番ですか？",
         "博物館でヘッドセットを貸し出す。", "博物館で車いすを貸し出す。", None),
    ),
    "zh": (
        ("能见度低时跑道灯闪烁的记录编号是多少？",
         "能见度低时跑道灯会闪烁。", "浓雾笼罩机场时地面灯具会明灭提示。", None),
        ("雨水传感器关闭舱门的记录编号是多少？",
         "雨水传感器会关闭舱门。", "风速传感器会关闭舱门。", "1274"),
        ("博物馆出租雨伞服务的记录编号是多少？",
         "博物馆会向参观者借出耳机。", "博物馆会向参观者借出轮椅。", None),
    ),
}


def phrase_cases():
    for lang, examples in PHRASE_CONTROLS.items():
        for kind, (question, first, second, expected) in zip(("shared", "distinct", "absent"), examples, strict=True):
            sources = revisions("record", (first + "\nRecord ID: 1274", second + "\nRecord ID: 6503"))
            yield question_case("phrase-" + kind, lang, "record", sources, question, expected)

def teaching_cases():
    """Replay both equivalent and distinct records from the teaching corpus."""
    for index, lesson in enumerate(LESSONS):
        for language, template, hint in zip(("en", "ja", "zh"), QUESTIONS, lesson[2:], strict=True):
            texts = TRANSLATIONS.get(language, LESSONS)
            first, equivalent = texts[index][:2]
            distractor = texts[(index + 1) % len(texts)][0]
            for kind, second, expected in (("shared", equivalent, None), ("distinct", distractor, "1274")):
                sources = revisions("record", (first + "\nRecord ID: 1274", second + "\nRecord ID: 6503"))
                yield question_case("teaching-" + kind, language, "record", sources, template.format(hint) + "?", expected)


def samples(directory):
    return [*earlier_cases(directory), *fact_cases()]


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--language", choices=FACT_PAIRS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--teaching", action="store_true", help="Include the 72-case replay and nine phrase controls")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    cases = samples(args.source_dir)
    if args.teaching:
        cases = [*teaching_cases(), *cases, *phrase_cases()]
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases)
    else:
        report = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(report, ensure_ascii=False))
