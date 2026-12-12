"""Headingless revision retrieval on long, mixed-format records."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import resource
import runpy
import sys
import tempfile
import time
import tracemalloc
import unittest

import mlx.core as mx

from context_photon import Engine, FIELD, MODEL, UNAVAILABLE, prepare, revision_scope, temporal_patterns
from context_semantic import MAX_PASSAGES, passages, select_evidence
from test_context_implicit import DOCUMENTS


# Each row fixes the question and the two local passages before measuring.
# A second case reverses their chronological roles and changes their positions.
CASES = {
    "en": (
        ("lexical", "Could you jot down the ID for the copper loading bay?",
         "The carrier at the copper loading bay was given the identifier {a}.",
         "The carrier at the north sorting desk was given the identifier {b}.", True),
        ("lexical", "What's the reference for the amber sleeve?",
         "The clerk put the amber sleeve back in the rack; it bears reference number {a}.",
         "The clerk put the linen pouch back in the rack; it bears reference number {b}.", True),
        ("paraphrase", "Which digits should I quote for the border clearance?",
         "Customs release was confirmed and the record ID is {a}.",
         "The carrier's payment was cleared and the record ID is {b}.", True),
        ("paraphrase", "Could I have the four digits for the consignment's way back?",
         "The return shipment has identifier {a}.",
         "The shipment left for local delivery with identifier {b}.", True),
        ("paraphrase", "Which ID goes with the quarantine check?",
         "The isolation inspection uses tracking code {a}.",
         "The dock weight check uses tracking code {b}.", True),
        ("phrase-and-topic", "Which reference is used for the red pouch's border clearance?",
         "The red pouch cleared customs.\nRecord ID: {a}",
         "The black pouch cleared customs.\nRecord ID: {b}", True),
        ("missing", "What's the identifier for the copper loading bay?",
         "The copper loading bay logged vehicle number 4817 and no identifier.",
         "In the rear sorting shed the record ID is {b}.", False),
        ("conflict", "Which code is for the copper loading bay?",
         "The copper loading bay has record ID {a} and registration code {c}.",
         "The east loading bay has record ID {b}.", False),
        ("shared", "What's the identifier for the copper loading bay?",
         "The copper loading bay has record ID {a}.",
         "The copper loading bay has record ID {b}.", False),
        ("distant", "Which identifier goes with the copper loading bay?",
         "The copper loading bay recorded no identifier.\n\nAt the weigh station the record ID is {a}.",
         "The trailer inspection has record ID {b}.", False),
        ("no-evidence", "Could you give me the identifier?",
         "The copper loading bay has record ID {a}.", "The north sorting desk has record ID {b}.", False),
        ("incidental", "The copper loading bay opens at dawn. Which identifier goes on the note?",
         "The copper loading bay has record ID {a}.", "The north sorting desk has record ID {b}.", False),
        ("split-evidence", "Which reference is used for the red pouch's border clearance?",
         "The red pouch was put in a locker under record ID {a}.",
         "The black pouch cleared customs with record ID {b}.", False),
    ),
    "ja": (
        ("lexical", "銅色荷捌き場で使うIDを控えたいです。",
         "銅色荷捌き場を担当した係員が識別番号を{a}と記した。",
         "北側仕分け台を担当した係員が識別番号を{b}と記した。", True),
        ("lexical", "琥珀色の封筒に付いている識別子を知りたいです。",
         "琥珀色の封筒を棚に戻した際、参照番号を{a}とした。",
         "麻布の袋を棚に戻した際、参照番号を{b}とした。", True),
        ("paraphrase", "輸入の審査が通った荷物は何番で呼び出せますか？",
         "通関手続きが済んだ荷物の登録番号は{a}です。",
         "運賃の精算が済んだ荷物の登録番号は{b}です。", True),
        ("paraphrase", "送り返す荷物のIDを控えたいです。",
         "返送便に付けた識別番号は{a}と報告された。",
         "通常の配達便に付けた識別番号は{b}と報告された。", True),
        ("paraphrase", "検疫のチェック用に何番を使いますか？",
         "隔離中に検査した荷物は照会番号{a}で引き当てられる。",
         "積み込み重量を点検した荷物は照会番号{b}で引き当てられる。", True),
        ("phrase-and-topic", "赤い巾着の輸入審査で使う番号を知りたい。",
         "赤い巾着は通関手続きが済んだ。\n登録番号：{a}",
         "黒い巾着は通関手続きが済んだ。\n登録番号：{b}", True),
        ("missing", "銅色荷捌き場で使うIDを教えて。",
         "銅色荷捌き場で控えたのは車両番号4817だけだった。",
         "北側仕分け台で採番した登録番号は{b}だった。", False),
        ("conflict", "銅色荷捌き場で使う識別子を教えて。",
         "銅色荷捌き場で識別番号{a}と登録番号{c}が記載された。",
         "東側荷捌き場で識別番号{b}が記載された。", False),
        ("shared", "銅色荷捌き場で使う識別子を教えて。",
         "銅色荷捌き場で識別番号{a}が記載された。",
         "銅色荷捌き場で識別番号{b}が記載された。", False),
        ("distant", "銅色荷捌き場で使う番号を知りたいです。",
         "銅色荷捌き場の作業では封緘だけが確認された。\n\n計量台の登録番号は{a}だった。",
         "積み直しを担当した班が登録番号{b}を控えた。", False),
        ("no-evidence", "識別子を教えてください。",
         "銅色荷捌き場で識別番号{a}が記載された。", "北側仕分け台で識別番号{b}が記載された。", False),
        ("incidental", "銅色荷捌き場は早朝に開きます。付箋に書く識別子を教えて。",
         "銅色荷捌き場で識別番号{a}が記載された。", "北側仕分け台で識別番号{b}が記載された。", False),
        ("split-evidence", "赤い巾着の輸入審査で使う番号を知りたい。",
         "赤い巾着を保管庫に入れ、登録番号{a}を控えた。",
         "黒い巾着の通関が済み、登録番号{b}を控えた。", False),
    ),
    "zh": (
        ("lexical", "能报一下铜色装卸坪用的识别码吗？",
         "铜色装卸坪的值守员把识别码记为{a}。",
         "北侧分拣台的值守员把识别码记为{b}。", True),
        ("lexical", "想查一下琥珀色信封的单号。",
         "经办员把琥珀色信封放回架子，信封的记录编号为{a}。",
         "经办员把棉布袋放回架子，袋子的记录编号为{b}。", True),
        ("paraphrase", "进口审批通过的那票货，用哪串数字查询？",
         "通关放行的货已装车，登记编号为{a}。",
         "运费结清的货也已装车，登记编号为{b}。", True),
        ("paraphrase", "这票要寄回去的货，单号念一下。",
         "返程货件的记录编号为{a}。",
         "正常派送货件的记录编号为{b}。", True),
        ("paraphrase", "检疫用的是哪串数字？",
         "隔离检查的货物登记号为{a}。",
         "称重检查的货物登记号为{b}。", True),
        ("phrase-and-topic", "红色布袋走进口审批要填哪个号？",
         "红色布袋已通关放行。\n登记号：{a}",
         "黑色布袋已通关放行。\n登记号：{b}", True),
        ("missing", "能报一下铜色装卸坪用的识别码吗？",
         "铜色装卸坪只登记了车牌4817。",
         "北侧分拣台的记录编号为{b}。", False),
        ("conflict", "想查一下铜色装卸坪的单号。",
         "铜色装卸坪的登记号为{a}，记录编号为{c}。",
         "东侧装卸坪的记录编号为{b}。", False),
        ("shared", "想查一下铜色装卸坪的单号。",
         "铜色装卸坪的记录编号为{a}。",
         "铜色装卸坪的记录编号为{b}。", False),
        ("distant", "想查一下铜色装卸坪的单号。",
         "铜色装卸坪只核对了封签。\n\n称重站的记录编号为{a}。",
         "另有一票卸完货，记录编号为{b}。", False),
        ("no-evidence", "能报一下识别码吗？",
         "铜色装卸坪的记录编号为{a}。", "北侧分拣台的记录编号为{b}。", False),
        ("incidental", "铜色装卸坪天亮就开了。便签该写哪个号？",
         "铜色装卸坪的记录编号为{a}。", "北侧分拣台的记录编号为{b}。", False),
        ("split-evidence", "红色布袋走进口审批要填哪个号？",
         "红色布袋已寄存在库房，登记号为{a}。", "黑色布袋已通关放行，登记号为{b}。", False),
    ),
}


def cases():
    rng = random.Random(2212)
    for language, rows in CASES.items():
        notes = DOCUMENTS[language][2]

        def passage(core, placement):
            prose = []
            size = 0
            while size < 1690:
                for note in rng.sample(notes, len(notes)):
                    prose.append(note)
                    size += len(note.encode()) + 1
                    if size >= 1690:
                        break
            index = (0, len(prose) // 2, len(prose))[placement % 3]
            return "\n".join([*prose[:index], "", core, "", *prose[index:]]).strip()

        for index, (category, question, supporting, alternate, answerable) in enumerate(rows):
            for swap in (False, True):
                a, b, c, d = (f"{num:04d}" for num in rng.sample(range(1, 950), 4))
                rev_a, rev_b = (31, 4) if swap else (4, 31)
                text_a = supporting.format(a=a, c=c)
                text_b = alternate.format(b=b)
                sources = [
                    {"record": "A", "revision": rev_a, "text": passage(text_a, index + swap)},
                    {"record": "A", "revision": rev_b, "text": passage(text_b, index + 2)},
                    {"record": "A", "revision": 12, "text": passage(supporting.format(a=d, c=d), index)},
                    {"record": "B", "revision": 40, "text": passage(supporting.format(a=d, c=d), index + 1)},
                ]
                rng.shuffle(sources)
                yield category, {"language": language, "record": "A", "question": question, "sources": sources}, (
                    a if answerable else UNAVAILABLE[language]
                )


def evaluate(*, reverse=False, allocations=False, samples=None, learned_only=False):
    engine = Engine()
    temporal_patterns()
    samples = list(cases() if samples is None else samples)
    for _, case, _ in samples[:4]:
        request = prepare(json.dumps(case, ensure_ascii=False))
        engine.answer(request, engine.encoder.sections(request), guarded=not learned_only)
    rows = []
    indices = reversed(range(len(samples))) if reverse else range(len(samples))
    for index in indices:
        category, case, expected = samples[index]
        payload = json.dumps(case, ensure_ascii=False)
        mx.reset_peak_memory()
        if allocations:
            tracemalloc.start()
        started = time.perf_counter_ns()
        request = prepare(payload)
        sections = engine.encoder.sections(request)
        answer = engine.answer(request, sections, guarded=not learned_only)
        elapsed = time.perf_counter_ns() - started
        row = {
            "case": index, "language": case["language"], "category": category, "expected": expected,
            "answer": answer, "inputBytes": engine.count(sections), "mlxPeakBytes": mx.get_peak_memory(),
        }
        if allocations:
            row["pythonPeakBytes"] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        else:
            row["elapsedMs"] = round(elapsed / 1e6, 4)
        rows.append(row)
    return {"cases": rows, "rssPeakBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def evaluate_gateway(server, *, reverse=False, baseline=None, samples=None):
    verifier = Path(__file__).resolve().parents[1] / "scripts/verify-context-photon.py"
    sys.path.insert(0, str(verifier.parent))
    try:
        support = runpy.run_path(str(verifier))["SUPPORT"]
    finally:
        sys.path.pop(0)
    settings = {"engine": "photon", "photonModel": MODEL, "photonPython": sys.executable,
                "language": "en", "maxTokens": 16}
    samples = list(cases() if samples is None else samples)
    servers = {"before": baseline, "after": server} if baseline else {"after": server}
    results = {arm: {"cases": []} for arm in servers}
    with ExitStack() as resources:
        clients = {}
        for arm, path in servers.items():
            folder = resources.enter_context(tempfile.TemporaryDirectory(prefix="soliton-photon-passage-bench-"))
            api = resources.enter_context(support["gateway"](path.resolve(), {}, Path(folder)))
            api.action("switchEngine", engine="photon")
            api.action("settings", settings={**api.api("/studio/state")["settings"], **settings})
            api.start()
            assert api.api("/v1/models")["data"][0]["id"] == MODEL
            clients[arm] = api
        order = reversed(range(len(samples))) if reverse else range(len(samples))
        for position, index in enumerate([*range(4), *order]):
            category, case, expected = samples[index]
            request = {"model": MODEL, "max_tokens": 16, "stream": False, "messages": [
                {"role": "user", "content": json.dumps(case, ensure_ascii=False)},
            ]}
            arm_order = reversed(clients) if (position + reverse) % 2 else iter(clients)
            for arm in arm_order:
                started = time.perf_counter_ns()
                status, reply = support["post"](clients[arm], "/v1/chat/completions", request)
                elapsed = time.perf_counter_ns() - started
                assert status == 200, (arm, index, status, reply)
                if position >= 4:
                    results[arm]["cases"].append({
                        "case": index, "language": case["language"], "category": category,
                        "expected": expected, "answer": reply["choices"][0]["message"]["content"],
                        "inputBytes": reply["usage"]["prompt_tokens"],
                        "elapsedMs": round(elapsed / 1e6, 4),
                    })
        for api in clients.values():
            api.action("stop")
    return results if baseline else results["after"]


class PassageRevisionTests(unittest.TestCase):
    def test_headingless_evidence(self):
        for row in evaluate()["cases"]:
            with self.subTest(case=row["case"], language=row["language"], category=row["category"]):
                self.assertEqual(row["answer"], row["expected"])

    def test_questions_do_not_name_an_endpoint(self):
        for _, case, _ in cases():
            with self.subTest(question=case["question"]):
                self.assertIsNone(revision_scope(case["question"], case["language"]))

    def test_equivalent_passages_tie_without_literal_preference(self):
        engine = Engine.__new__(Engine)
        request = prepare(json.dumps({
            "language": "ja", "record": "A", "question": "ロギングとデータ同期についての識別番号は何番？",
            "sources": [
                {"record": "A", "revision": 2, "text": "ロギングとデータの同期を行う。\nRecord ID: 0042"},
                {"record": "A", "revision": 3, "text": "ロギングやデータ同期を行う。\nRecord ID: 0719"},
            ],
        }))
        self.assertEqual(engine.answer(request, [], guarded=True), UNAVAILABLE["ja"])

    def test_feature_reference_cannot_join_different_identifiers(self):
        engine = Engine.__new__(Engine)
        request = prepare(json.dumps({
            "language": "zh", "record": "A", "question": "Pod 级资源设置是 alpha 阶段的说明，用哪个编号？",
            "sources": [
                {"record": "A", "revision": 2, "text": (
                    "Pod 级别支持资源请求。\nRecord ID: 0042\n\n此特性处于 Alpha 阶段。\nRecord ID: 0719"
                )},
                {"record": "A", "revision": 3, "text": "Pod 级别支持资源请求。\nRecord ID: 0055"},
            ],
        }))
        self.assertEqual(engine.answer(request, [], guarded=True), UNAVAILABLE["zh"])

    def test_exact_name_distinguishes_case_while_meaning_uses_concepts(self):
        engine = Engine.__new__(Engine)
        sources = [
            {"record": "A", "revision": 1, "text": "DataSync: enabled.\nRecord ID: 0042"},
            {"record": "A", "revision": 3, "text": (
                "datasync: enabled. ロギングとデータ同期を提供する。\nRecord ID: 7193"
            )},
        ]
        for question, expected in (
            ("フィールド名が `DataSync` の版の番号は何番ですか？", "0042"),
            ("フィールド名が `DATASYNC` の版の番号は何番ですか？", "不明"),
            ("フィールド名の意味としてロギングとデータの同期を説明するのは何番ですか？", "7193"),
        ):
            with self.subTest(question=question):
                request = prepare(json.dumps({"language": "ja", "record": "A", "question": question,
                                              "sources": sources}))
                self.assertEqual(engine.answer(request, [], guarded=True), expected)

    def test_native_rfc_identifier_is_not_an_obsoletes_reference(self):
        engine = Engine.__new__(Engine)
        for header, expected in (("Request for Comments: 9110\r\n", "9110"), ("", "Unknown")):
            with self.subTest(expected=expected):
                request = prepare(json.dumps({
                    "record": "A", "question": "What is the current code?",
                    "sources": [{"record": "A", "revision": 1, "text": (
                        "\ufeff\r\nInternet Engineering Task Force (IETF)\r\n"
                        + header + "Obsoletes: 7231\r\n\r\nHTTP Semantics"
                    )}],
                }))
                self.assertEqual(engine.answer(request, [], guarded=True), expected)

    def test_grounded_candidate_needs_a_positive_learned_check(self):
        engine = Engine.__new__(Engine)
        engine.kind = "separate"
        request = prepare(json.dumps({
            "record": "A", "question": "Which number goes with PX-31?",
            "sources": [
                {"record": "A", "revision": 4, "text": "The PX-31 assembly was tested.\nRecord ID: 4052"},
                {"record": "A", "revision": 7, "text": "The hinge was examined.\nRecord ID: 7319"},
            ],
        }))
        for margin, expected in ((1.0, "4052"), (0.0, "Unknown"), (-1.0, "Unknown")):
            with self.subTest(margin=margin):
                def confirm(question, evidence, language):
                    self.assertIn("PX-31", evidence.text)
                    self.assertNotIn("4052", evidence.text)
                    return margin

                engine.evidence_margin = confirm
                self.assertEqual(engine.answer(request, [], guarded=True), expected)

    def test_ambiguous_and_withdrawn_anchors_never_reach_the_readout(self):
        engine = Engine.__new__(Engine)
        for first, last in (
            ("The spillway gate was tested.\nRecord ID: 4052", "The spillway gate was surveyed."),
            ("The proposed spillway gate was withdrawn.\nRecord ID: 4052", "A hinge was examined."),
            ("A hinge was examined.\nRecord ID: 4052", "No spillway gate is in use.\nRecord ID: 7319"),
        ):
            with self.subTest(first=first, last=last):
                request = prepare(json.dumps({
                    "record": "A", "question": "Which identifier goes with “spillway gate”?",
                    "sources": [
                        {"record": "A", "revision": 4, "text": first},
                        {"record": "A", "revision": 7, "text": last},
                    ],
                }))
                self.assertEqual(engine.answer(request, [], guarded=True), "Unknown")

    def test_semantic_binding_requires_agreement_and_a_local_identifier(self):
        entries = [
            ((1, 0), "A tactile plaque identifies the collection.\nRecord ID: 0042"),
            ((0, 1), "The plaque is absent from the proposed layout.\nRecord ID: 4052\n\n"
                     "Visitors can listen to an audio tour.\nRecord ID: 7319"),
        ]
        rows = passages(entries, FIELD)
        self.assertEqual([row.code for row in rows], ["0042", None, "7319"])
        selected = select_evidence(rows, [[0.89, 0.84, 0.77], [0.90, 0.85, 0.80], [0.89, 0.82, 0.79]])
        self.assertEqual(selected.code, "0042")
        self.assertEqual(selected.text, "A tactile plaque identifies the collection.")
        for scores in (
            [[0.89, 0.84, 0.77], [0.85, 0.88, 0.80], [0.89, 0.82, 0.79]],  # conflicting retrieval
            [[0.89, 0.84, 0.77], [0.90, 0.85, 0.80], [0.83, 0.82, 0.88]],  # conflicting similarity
            [[0.85, 0.88, 0.80]] * 3,  # unsupported winner
            [[0.89, 0.89, 0.77]] * 3,  # ambiguous question
        ):
            with self.subTest(scores=scores):
                self.assertIsNone(select_evidence(rows, scores))
        rows = passages([((1, 0), "A tactile plaque.\nRecord ID: 0042\nRecord ID: 4052"),
                         ((0, 1), "Visitors listen to a tour.")], FIELD)
        self.assertIsNone(select_evidence(rows, [[0.90, 0.75]] * 3))
        self.assertFalse(passages([((1, 0), "Some text.\n" * (MAX_PASSAGES + 1))], FIELD))

    def test_semantic_passage_remains_subject_to_photon_confirmation(self):
        request = prepare(json.dumps({
            "record": "A", "question": "Which number describes embossed characters?",
            "sources": [
                {"record": "A", "revision": 1, "text": "A tactile plaque is used.\nRecord ID: 0042"},
                {"record": "A", "revision": 2, "text": "Visitors listen to a tour.\nRecord ID: 7319"},
            ],
        }))
        class Reader:
            def select(self, question, entries, field):
                return select_evidence(passages(entries, field), [[0.84, 0.75]] * 3)

        engine = Engine.__new__(Engine)
        engine.kind = "separate"
        engine.semantic = Reader()
        for margin, expected in ((0.0, "Unknown"), (1.0, "0042")):
            with self.subTest(margin=margin):
                engine.evidence_margin = lambda *_: margin
                self.assertEqual(engine.answer(request, [], guarded=True), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.gateway:
        print(json.dumps(evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway),
                         ensure_ascii=False))
    elif args.measure:
        print(json.dumps(evaluate(reverse=args.reverse, allocations=args.allocations), ensure_ascii=False))
    else:
        unittest.main()
