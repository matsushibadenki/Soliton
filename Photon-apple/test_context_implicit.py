"""Replay indirect questions with variable source order, placement and formatting."""
import argparse
import json
import random
import re
import resource
import time
import unittest

import mlx.core as mx

from context_photon import Engine, UNAVAILABLE, prepare, revision_scope


# 'paper' and 'desk' express purpose. 'left'/'right' name an artifact;
# their chronological positions are swapped in the second replay.
QUESTIONS = {
    "en": (
        ("paper", "Which identifier should I write to reproduce the signed intake receipt?"),
        ("paper", "Which code goes onto the facsimile of the check-in card?"),
        ("desk", "What number should I enter to pull up that catalog entry?"),
        ("desk", "Which number will display the corresponding row?"),
        ("left", "What identifier is on the Harbor Seal slip?"),
        ("right", "Could you give me the code listed on the Juniper Ledger?"),
        ("missing", "Which code is listed on the Harbor Seal slip?"),
        ("conflict", "Which identifier belongs to the Juniper Ledger?"),
        ("shared-heading", "Which code is written on the Crossdock Sheet?"),
        ("no-purpose", "What number should I write on my sticky note?"),
        ("competing-purpose", "What identifier would open the entry and reproduce the intake slip?"),
        ("incidental", "The Harbor Seal slip has a stamp. Which code should I write on my note?"),
    ),
    "ja": (
        ("paper", "受領時の控えを忠実に再現するには何番を使いますか？"),
        ("paper", "受付票の写しにはどの番号を書きますか？"),
        ("desk", "登録内容を端末で呼び出すには何番を入力しますか？"),
        ("desk", "対象の項目を画面に表示するには何番が必要ですか？"),
        ("left", "潮見荷札に載っている識別番号は何番ですか？"),
        ("right", "白樺控えに記載された番号を教えてください。"),
        ("missing", "潮見荷札にある番号を転記してください。"),
        ("conflict", "白樺控えに記載された番号を確認するには何番ですか？"),
        ("shared-heading", "積替明細に載っている番号を教えて。"),
        ("no-purpose", "付箋には何番を書けばいいですか？"),
        ("competing-purpose", "受付票を再現して記録を開くには何番を使いますか？"),
        ("incidental", "潮見荷札には押印がある。メモには何番を書くのですか？"),
    ),
    "zh": (
        ("paper", "照录签收时填写的凭条应填什么号？"),
        ("paper", "在受理回执的副本上应写哪个编号？"),
        ("desk", "检索系统中的档案要输入什么号？"),
        ("desk", "显示对应的条目应该填哪个编号？"),
        ("left", "海棠托运联上的识别编号是多少？"),
        ("right", "请抄下青松签收账上的编号。"),
        ("missing", "海棠托运联上写的是什么编号？"),
        ("conflict", "青松签收账上的编号是多少？"),
        ("shared-heading", "中转清单上写的是什么编号？"),
        ("no-purpose", "便签上应该记哪个编号？"),
        ("competing-purpose", "要打开条目并还原受理单，该填什么号？"),
        ("incidental", "海棠托运联上盖了章。便签上该写什么号？"),
    ),
}
DOCUMENTS = {
    "en": (
        ("Harbor Seal slip", "Juniper Ledger", "Crossdock Sheet", "Clerk notes"),
        ("Record ID: {code}", "| Registration code | {code} |", "Assigned code is {code}."),
        (
            "Dispatch handoff: sleeve left in rack C, binder secured.",
            "2025-04-18 | vehicle | crate | inspection",
            "> Gate check: no damage found; seal lifted for inspection.",
            "equipment code: 4881; scale reading 1042.25",
            "attachment not sent; customer acknowledged by phone.",
            "- pallets: eight; staging rack: north wall; status amber",
            "staff asked for a second signature on the storage sheet.",
            "invoice subtotal: 3518.80; contact on duty confirmed.",
        ),
    ),
    "ja": (
        ("潮見荷札", "白樺控え", "積替明細", "担当者メモ"),
        ("識別番号：{code}", "| 登録番号 | {code} |", "割り当て番号は{code}です。"),
        (
            "搬入の受付を保留し、ラベルの貼付位置を別紙に記載。",
            "2025/04/18　荷受け時の設備点検、封緘に異常なし。",
            "> 作業担当から書類の差し替え要否について照会あり。",
            "設備番号：4881。計量結果は1042.25 kg。",
            "添付書類は翌営業日に配送担当へ回付予定。",
            "- 置き場は北側の棚。横持ち用資材の補充を依頼。",
            "記載の署名は書類の裏面にも残すよう伝達した。",
            "請求額3518円。夜間連絡は当番に引き継いだ。",
        ),
    ),
    "zh": (
        ("海棠托运联", "青松签收账", "中转清单", "值班备注"),
        ("记录编号：{code}", "| 登记号 | {code} |", "登记编号为{code}。"),
        (
            "经办人把封套放进北侧架，等交班时再核验。",
            "2025-04-18 | 运输设备 | 出库记录 | 核查",
            "> 拆封检查后复原包装，外观无异常。",
            "设备编号：4881；称重结果为1042.25公斤。",
            "附件尚未转交，经电话确认可延后补发。",
            "- 货盘共八个；临时摆放位置仍需复核。",
            "交班时请检查纸质签名，正文由当班人员补录。",
            "发票小计3518.80元，夜间联系人已有回复。",
        ),
    ),
}


def cases(*, clean=False):
    rng = random.Random(9021)
    for language, prompts in QUESTIONS.items():
        titles, forms, notes = DOCUMENTS[language]

        def passage(title, value, style):
            filler = []
            size = 0
            while size < 1500:
                for note in rng.sample(notes, len(notes)):
                    filler.append(re.sub(r"[0-9]", "X", note) if clean else note)
                    size += len(note.encode()) + 1
                    if size >= 1500:
                        break
            pos = (0, len(filler) // 2, len(filler) - 1)[style % 3]
            heading = (f"## {title}", f"【{title}】", f"[{title}]", f"Document: {title}")[style % 4]
            if value is None:
                field = ""
            elif isinstance(value, tuple):
                field = "\n".join(forms[style % 3].format(code=code) for code in value)
            else:
                field = forms[style % 3].format(code=value)
            return "\n".join([*filler[:pos], heading, field, *filler[pos:]])

        for index, (category, question) in enumerate(prompts):
            for swapped in (False, True):
                old, new, middle, outside, other = [f"{x:04d}" for x in rng.sample(range(1, 1000), 5)]
                first, last = (1, 0) if swapped else (0, 1)
                title = [titles[first], titles[last]]
                values = [old, new]
                if category == "shared-heading":
                    title = [titles[2]] * 2
                if category == "missing":
                    values[first] = None
                if category == "conflict":
                    values[last] = (values[last], other)
                record = "transit-A"
                sources = [
                    {"record": record, "revision": 6, "text": passage(title[0], values[0], index)},
                    {"record": record, "revision": 43, "text": passage(title[1], values[1], index + 1)},
                    {"record": record, "revision": 18, "text": passage(titles[0], middle, index + 2)},
                    {"record": "transit-B", "revision": 99, "text": passage(titles[1], outside, index)},
                ]
                rng.shuffle(sources)
                expected = {"paper": old, "desk": new, "left": (old, new)[first], "right": (old, new)[last]}
                yield category, {
                    "record": record, "language": language, "question": question, "sources": sources,
                }, expected.get(category, UNAVAILABLE[language])


def evaluate(*, reverse=False, clean=False):
    engine = Engine()
    samples = list(cases(clean=clean))
    for _, case, _ in samples[:4]:
        request = prepare(json.dumps(case, ensure_ascii=False))
        engine.answer(request, engine.encoder.sections(request), guarded=True)
    rows = []
    for index in (reversed(range(len(samples))) if reverse else range(len(samples))):
        category, case, expected = samples[index]
        payload = json.dumps(case, ensure_ascii=False)
        mx.reset_peak_memory()
        started = time.perf_counter_ns()
        request = prepare(payload)
        sections = engine.encoder.sections(request)
        answer = engine.answer(request, sections, guarded=True)
        elapsed = time.perf_counter_ns() - started
        rows.append({
            "case": index, "language": case["language"], "category": category, "expected": expected,
            "answer": answer, "inputBytes": engine.count(sections),
            "elapsedMs": round(elapsed / 1e6, 4), "mlxPeakBytes": mx.get_peak_memory(),
        })
    return {"cases": rows, "rssPeakBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


class IndirectRevisionTests(unittest.TestCase):
    def test_indirect_and_evidence_linked_lookup(self):
        for row in evaluate()["cases"]:
            with self.subTest(case=row["case"], language=row["language"], category=row["category"]):
                self.assertEqual(row["answer"], row["expected"])

    def test_no_explicit_revision_cue(self):
        for _, case, _ in cases():
            with self.subTest(question=case["question"]):
                self.assertIsNone(revision_scope(case["question"], case["language"]))

    def test_named_section_cannot_borrow_a_neighboring_identifier(self):
        engine = Engine.__new__(Engine)
        payload = {
            "record": "A", "question": "Which code is on the Alder Dispatch Note?",
            "sources": [
                {"record": "A", "revision": 8, "text": (
                    "## Alder Dispatch Note\nRecord ID: 2025-03-07\n"
                    "[Other notes]\nRecord ID: 0172"
                )},
                {"record": "A", "revision": 33, "text": "Document: Dispatch Summary\nRecord ID: 0918"},
            ],
        }
        request = prepare(json.dumps(payload))
        self.assertEqual(engine.answer(request, [], guarded=True), UNAVAILABLE["en"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(evaluate(reverse=args.reverse, clean=args.clean), ensure_ascii=False))
    else:
        unittest.main()
