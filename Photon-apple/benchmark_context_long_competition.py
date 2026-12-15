"""Evaluate competing evidence in longer records with local identifier fields."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from benchmark_context_fact_pairs import phrase_cases, samples as regression_cases, teaching_cases


# Controlled long records include unrelated dates and recurring boilerplate.
# Each source contains its own relevant sentence and independent local ID.
NOTES = {
    "en": (
        "The inventory sheet was filed on the office shelf. The clerk checked six storage bins after lunch.",
        "A delivery of stationery arrived at 09:30. Several cardboard boxes were taken upstairs.",
        "The hallway notice listed the room reservation deadline. Staff initialled the attendance sheet.",
        "The countertop was wiped with a damp cloth. A new recycling bin was placed beside the entrance.",
        "Paper replacement forms were kept in the lower drawer. The drawers were counted during the weekly rounds.",
        "The printout used a larger typeface. The second copy was filed with the routine meeting minutes.",
    ),
    "ja": (
        "備品台帳は事務室の棚に保管した。昼休みのあとに収納箱を六つ確認した。",
        "文房具は九時半に配達された。段ボール箱をいくつか上の階へ運んだ。",
        "廊下に部屋の予約期限を掲示した。担当者は出席表に確認印を押した。",
        "作業台を湿らせた布で拭いた。玄関脇に資源回収箱を追加した。",
        "予備の用紙は下の引き出しに置いた。週次の巡回で引き出しの数を確認した。",
        "印刷物の文字を大きくした。二部目は定例会の議事録と一緒に保管した。",
    ),
    "zh": (
        "物品清单归档在办公室的架子上。午休后检查了六个储物箱。",
        "文具在九点半送达。几个纸箱被搬到了楼上。",
        "走廊公布了房间预订期限。工作人员在出勤表上签字。",
        "用湿布擦拭了工作台。入口旁新增了一个回收桶。",
        "备用表格放在底层抽屉。每周巡视时清点了抽屉的数量。",
        "打印件使用更大的字号。第二份与例行会议纪要一起归档。",
    ),
}

CASES = {
    "en": (
        ("Which code covers the pressure monitor sounding an alert when the reading jumps?",
         "The pressure monitor sounds an alert after a surge.",
         "An abrupt pressure rise makes the gauge give a warning."),
        ("Which code describes a flashing light warning of low battery charge?",
         "The flashing light warns of low battery charge.",
         "Blinking LEDs warn that the cells are nearly flat."),
        ("Which number describes getting power from daylight?",
         "A photovoltaic panel converts sunlight into electricity.",
         "Solar cells generate electric power from daylight."),
        ("Which code describes the rain sensor closing the hatch?",
         "The rain sensor closes the hatch.",
         "The wind sensor closes the hatch."),
        ("Which code describes the latch unlocking when a visitor taps a card?",
         "The latch unlocks when a visitor taps a card.",
         "The latch locks when the door is pushed shut."),
        ("Which number covers the cabinet flashing when a door stays open?",
         "The cabinet flashes when a door stays open.",
         "The cabinet flashes when charging completes."),
    ),
    "ja": (
        ("値が急上昇したときに圧力監視装置が警報を鳴らす仕組みは何番ですか？",
         "圧力監視装置が値の急上昇で警報を鳴らす。",
         "圧力が急に上がると計器から警告音が出る。"),
        ("電池残量が少ないことをランプの点滅で知らせる仕組みは何番ですか？",
         "ランプの点滅で電池残量が少ないことを知らせる。",
         "電池が切れかけると発光素子が明滅する。"),
        ("日光から電力を得る仕組みは何番ですか？",
         "太陽電池パネルは光を電気に変換する。",
         "日差しを利用して発電する。"),
        ("雨センサーがハッチを閉める仕組みは何番ですか？",
         "雨センサーがハッチを閉める。",
         "風センサーがハッチを閉める。"),
        ("来訪者がカードをかざすとラッチを解除する仕組みは何番ですか？",
         "来訪者がカードをかざすとラッチを解除する。",
         "扉が閉まるとラッチを固定する。"),
        ("扉を開けたままにすると収納庫が点滅する仕組みは何番ですか？",
         "扉を開けたままにすると収納庫が点滅する。",
         "充電が完了すると収納庫が点滅する。"),
    ),
    "zh": (
        ("读数猛增时压力监测器发出警报的记录编号是多少？",
         "压力监测器在读数猛增时发出警报。",
         "压力突然上升时仪表会发出警告声。"),
        ("电池电量低时闪灯提醒的记录编号是多少？",
         "电池电量低时闪灯提醒。",
         "电芯快没电时，发光二极管会闪烁示警。"),
        ("用阳光发电的记录编号是多少？",
         "光伏板把阳光转化为电能。",
         "太阳能电池借助日照产生电力。"),
        ("雨水传感器关闭舱门的记录编号是多少？",
         "雨水传感器会关闭舱门。",
         "风速传感器会关闭舱门。"),
        ("访客刷卡时门闩解锁的记录编号是多少？",
         "访客刷卡时门闩解锁。",
         "门关紧时门闩锁定。"),
        ("储物柜在门一直打开时闪烁的记录编号是多少？",
         "储物柜在门一直打开时闪烁。",
         "储物柜在充电完成时闪烁。"),
    ),
}

LAYOUTS = (
    ("shared", "1274", "6503", None),
    ("shared-unlabelled", "1274", None, None),
    ("semantic-shared-unlabelled", None, "6503", None),
    ("different-condition", "1274", "6503", "1274"),
    ("unrelated-unlabelled", "1274", None, "1274"),
    ("target-unlabelled", None, "6503", None),
)


def record(notes, evidence, code, position):
    passage = evidence + ("\nRecord ID: " + code if code is not None else "")
    return "\n\n".join([*notes[:position], passage, *notes[position:]])


def long_cases():
    for language, examples in CASES.items():
        for i, ((question, first, second), (kind, left, right, expected)) in enumerate(zip(examples, LAYOUTS, strict=True)):
            for swapped in (False, True):
                left_notes, right_notes = NOTES[language][:5], NOTES[language][1:]
                sources = revisions("record", (
                    record(left_notes, first, left, i % 5),
                    record(right_notes, second, right, 4 - i % 5),
                ))
                if swapped:
                    sources.reverse()
                yield question_case("long-" + kind, language, "record", sources, question, expected)


def samples(directory):
    return [*teaching_cases(), *regression_cases(directory), *phrase_cases(), *long_cases()]


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--language", choices=CASES)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    cases = list(long_cases()) if args.long_only else samples(args.source_dir)
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        report = evaluate_gateway(args.gateway, baseline=args.baseline_gateway, reverse=args.reverse, samples=cases)
    else:
        report = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(report, ensure_ascii=False))
