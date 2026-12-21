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
from types import SimpleNamespace
import unittest

import mlx.core as mx

from context_passages import GroundedEvidence, native_ids
from context_photon import Engine, FIELD, MODEL, UNAVAILABLE, prepare, revision_scope, temporal_patterns
from context_semantic import DENSE_PASSAGES, SHARED_LIMITS, Passage, SemanticReader, passages, select_evidence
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


def evaluate(*, reverse=False, allocations=False, samples=None, learned_only=False,
             allow_invalid=False, observe_evidence=False, warmups=4, worker_evidence=False):
    if worker_evidence:
        from context_worker import response_ranges
    engine = Engine()
    temporal_patterns()
    samples = list(cases() if samples is None else samples)
    def answer(payload, on_evidence=None, selected_sources=None):
        try:
            request = prepare(payload, selected_sources=selected_sources)
        except ValueError:
            if not allow_invalid:
                raise
            return None, None
        sections = engine.encoder.sections(request)
        return engine.answer(request, sections, guarded=not learned_only, on_evidence=on_evidence), engine.count(sections)

    for _, case, _ in samples[:warmups]:
        answer(json.dumps(case, ensure_ascii=False))
    rows = []
    indices = reversed(range(len(samples))) if reverse else range(len(samples))
    for index in indices:
        category, case, expected = samples[index]
        payload = json.dumps(case, ensure_ascii=False)
        evidence = []
        mx.reset_peak_memory()
        if allocations:
            tracemalloc.start()
        started = time.perf_counter_ns()
        selected_sources = [] if worker_evidence else None
        callback = evidence.append if observe_evidence or worker_evidence else None
        response, count = answer(payload, callback, selected_sources)
        elapsed = time.perf_counter_ns() - started
        row = {
            "case": index, "language": case["language"], "category": category, "expected": expected,
            "answer": response, "inputBytes": count, "mlxPeakBytes": mx.get_peak_memory(),
        }
        if allocations:
            row["pythonPeakBytes"] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        else:
            row["elapsedMs"] = round(elapsed / 1e6, 4)
        if observe_evidence:
            row["evidence"] = [item.text for item in evidence]
            row["evidenceLocations"] = [span for item in evidence for span in getattr(item, "locations", ())]
        if worker_evidence:
            row["workerEvidence"] = response_ranges(response, evidence, selected_sources)
        rows.append(row)
    return {"cases": rows, "rssPeakBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def evaluate_gateway(server, *, reverse=False, baseline=None, samples=None, warmups=4, allow_invalid=False):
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
        warmups = min(warmups, len(samples))
        for position, index in enumerate([*range(warmups), *order]):
            category, case, expected = samples[index]
            request = {"model": MODEL, "max_tokens": 16, "stream": False, "messages": [
                {"role": "user", "content": json.dumps(case, ensure_ascii=False)},
            ]}
            arm_order = reversed(clients) if (position + reverse) % 2 else iter(clients)
            for arm in arm_order:
                started = time.perf_counter_ns()
                status, reply = support["post"](clients[arm], "/v1/chat/completions", request)
                elapsed = time.perf_counter_ns() - started
                assert status == 200 or (allow_invalid and status == 422), (arm, index, status, reply)
                if position >= warmups:
                    results[arm]["cases"].append({
                        "case": index, "language": case["language"], "category": category,
                        "expected": expected,
                        "answer": reply["choices"][0]["message"]["content"] if status == 200 else None,
                        "inputBytes": reply["usage"]["prompt_tokens"] if status == 200 else None,
                        "elapsedMs": round(elapsed / 1e6, 4),
                    })
        for api in clients.values():
            api.action("stop")
    return results if baseline else results["after"]


class PassageRevisionTests(unittest.TestCase):
    def test_exact_table_lookup_does_not_join_neighboring_cells(self):
        from context_passages import evidence_anchors, exact_table_codes

        title = "Federal Reserve Board - Money Stock Measures - H.6"
        other_title = "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - H.4.1"
        table = ("<table><thead><tr><th>Row</th><th>Group A</th><th>Group B</th></tr></thead>"
                 "<tr><td>Example</td><td>27.8</td><td>18.7</td></tr></table>")
        first = title + "\n\n" + table
        second = other_title + "\n\n" + table.replace("27.8", "17.8")
        entries = [((1, 0), first), ((0, 1), second)]
        question = "which publication identifier lists `group a | 27.8`"
        self.assertEqual(exact_table_codes(question, evidence_anchors(question), entries, FIELD), {"H.6"})
        wrong = question.replace("group a", "group b")
        self.assertEqual(exact_table_codes(wrong, evidence_anchors(wrong), entries, FIELD), set())
        shared = [entries[0], ((0, 1), other_title + "\n\n" + table)]
        self.assertEqual(exact_table_codes(question, evidence_anchors(question), shared, FIELD), set())
        incomplete = [entries[0], ((0, 1), other_title + "\n\n<table><tr>")]
        self.assertEqual(exact_table_codes(question, evidence_anchors(question), incomplete, FIELD), set())
        self.assertIsNone(exact_table_codes(question + " during June", evidence_anchors(question), entries, FIELD))

    def test_table_anchors_preserve_atomic_labels_and_values(self):
        from context_passages import evidence_anchors, exact_table_codes

        title = "Federal Reserve Board - Money Stock Measures - H.6"
        other = "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - H.4.1"
        table = ("<table><thead><tr><th>Month</th><th>Seasonally adjusted</th>"
                 "<th>Not seasonally adjusted</th></tr></thead>"
                 "<tr><td>August</td><td>27.8</td><td>18.7</td></tr></table>")
        entries = [((1, 0), title + "\n\n" + table), ((0, 1), other + "\n\n" + table.replace("27.8", "17.8"))]
        qualified = "which publication identifier lists `august` under `seasonally adjusted` with `27.8`"
        opposite = qualified.replace("27.8", "18.7")
        embedded = "which publication identifier lists `seasonally adjusted | 18.7`"
        self.assertEqual(exact_table_codes(qualified, evidence_anchors(qualified), entries, FIELD), {"H.6"})
        self.assertEqual(exact_table_codes(opposite, evidence_anchors(opposite), entries, FIELD), set())
        self.assertEqual(exact_table_codes(embedded, evidence_anchors(embedded), entries, FIELD), set())

    def test_quoted_table_lookup_keeps_short_column_names(self):
        from context_passages import evidence_anchors, exact_table_codes

        title = "Federal Reserve Board - Money Stock Measures - H.6"
        other = "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - H.4.1"
        table = ("<table><thead><tr><th>Row</th><th>M1</th><th>M2</th></tr></thead>"
                 "<tr><td>August</td><td>27.8</td><td>18.7</td></tr></table>")
        entries = [((1, 0), title + "\n\n" + table), ((0, 1), other + "\n\n" + table.replace("27.8", "17.8"))]
        question = "which publication identifier lists `august` for `m1` with `27.8`"
        wrong = question.replace("m1", "m2")
        self.assertEqual(exact_table_codes(question, evidence_anchors(question), entries, FIELD), {"H.6"})
        self.assertEqual(exact_table_codes(wrong, evidence_anchors(wrong), entries, FIELD), set())

    def test_addressed_table_lookup_separates_labels_from_revision_scope(self):
        from context_photon import Engine

        first = "Federal Reserve Board - Money Stock Measures - H.6"
        second = "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - H.4.1"
        table = ("<table><thead><tr><th>Row</th><th>Current value</th></tr></thead>"
                 "<tr><td>Example</td><td>27.8</td></tr></table>")
        entries = [((1, 0), first + "\n\n" + table), ((0, 1), second + "\n\n" + table.replace("27.8", "17.8"))]
        engine = Engine.__new__(Engine)
        question = "Which publication identifier lists 27.8 in row Example under column Current value?"
        self.assertEqual(engine.answer((question, entries, "en"), [], guarded=True), "H.6")
        reversed_address = "Which publication identifier lists 27.8 in row Current value under column Example?"
        self.assertEqual(engine.answer((reversed_address, entries, "en"), [], guarded=True), "Unknown")
        duplicated = [((1, 0), first + "\n\n" + table + table), entries[1]]
        self.assertEqual(engine.answer((question, duplicated, "en"), [], guarded=True), "Unknown")
        quoted = "Which publication identifier lists `Current value | 27.8`?"
        self.assertEqual(engine.answer((quoted, entries, "en"), [], guarded=True), "H.6")
        self.assertEqual(engine.answer(("Give me the current identifier.", entries, "en"), [], guarded=True), "H.4.1")

    def test_linked_note_query_binds_label_and_note_separately(self):
        from context_photon import Engine

        first = "Federal Reserve Board - Money Stock Measures - H.6\n\n"
        second = "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - H.4.1\n\n"
        table = (
            '<table><thead><tr><th>Row</th><th>Value</th></tr></thead><tbody>'
            '<tr><th>Blue <a href="#n"><sup>a</sup></a></th><td>27.8</td></tr>'
            '<tr><th>Red</th><td>17.8</td></tr></tbody></table>'
        )
        source = first + table + '<li id="n">Red is included in the seasonal assortment.</li>'
        rival = second + table.replace(' href="#n"', "")
        engine = Engine.__new__(Engine)
        wrong = "Which publication identifier links `Red` to `seasonal assortment` in a footnote?"
        question = "Which table has a footnote for Blue mentioning seasonal assortment?"
        self.assertEqual(engine.answer((wrong, [((1, 0), source), ((0, 1), rival)], "en"), [], guarded=True), "Unknown")
        self.assertEqual(engine.answer((question, [((1, 0), source), ((0, 1), rival)], "en"), [], guarded=True), "H.6")
        self.assertEqual(
            engine.answer((question, [((1, 0), source), ((0, 1), second + table)], "en"), [], guarded=True),
            "Unknown",
        )

    def test_original_table_rejects_a_span_across_body_groups(self):
        from context_tables import structured_facts

        source = "Federal Reserve Board - Money Stock Measures - H.6\n\n"
        head = "<table><thead><tr><th>Name</th><th>Amount</th></tr></thead>"
        bodies = (
            '<tbody><tr><th rowspan="2">Alpha</th><td>10.0</td></tr></tbody>'
            "<tbody><tr><th>Beta</th><td>12.0</td></tr></tbody></table>"
        )
        self.assertEqual(structured_facts(source + head + bodies), ())
        facts = structured_facts(source + head + bodies.replace(' rowspan="2"', ""))
        self.assertEqual([fact.fields for fact in facts], [("Alpha", "Amount", "10.0"), ("Beta", "Amount", "12.0")])

    def test_prepare_keeps_oversized_non_table_input_out_of_model(self):
        from context_photon import Encoder

        def payload(text):
            return json.dumps({"question": "Which publication?", "record": "r", "sources": [
                {"record": "r", "revision": 1, "text": text},
            ]})

        row = "<table><thead><tr><th>Name</th><th>Amount</th></tr></thead></table>"
        source = "Federal Reserve Board - Money Stock Measures - H.6\n\n" + (" " * 3000) + row
        evidence = prepare(payload(source))
        encoder = Encoder.__new__(Encoder)
        encoder.block = 16
        self.assertEqual(len(encoder.sections(evidence)), 1)
        with self.assertRaises(ValueError):
            prepare(payload("a" * 3000))

    def test_explicit_line_wrap_definition_preserves_ambiguity(self):
        from context_passages import annex_wrap_evidence

        question = "which publication identifier explains the line break opportunities"
        claim = "The algorithm supplies positions that are suitable for wrapping lines."
        first = "Unicode® Standard Annex #14\n\n" + claim
        other = "Unicode® Standard Annex #29\n\n"
        pair = (((1, 0), first), ((0, 1), other + "For line boundaries, see [UAX14]."))
        self.assertEqual(annex_wrap_evidence(question, pair, FIELD).code, "UAX #14")
        shared = (((1, 0), first), ((0, 1), other + claim))
        self.assertEqual(annex_wrap_evidence(question, shared, FIELD), set())
        missing = (((1, 0), first.replace("#14", "#")), pair[1])
        self.assertEqual(annex_wrap_evidence(question, missing, FIELD), set())
        self.assertIsNone(annex_wrap_evidence(question + " after a hyphen", pair, FIELD))

    def test_nist_publication_number_is_bound_to_the_cover(self):
        number = "NIST AI 600-1"
        series = "NIST Trustworthy and Responsible AI"
        title = "Generative Artificial Intelligence Profile"
        reference = "\n\nRelated publications\nNIST AI 100-1"
        cover = f"{series}\r\n{number}\r\n{title}"
        self.assertEqual(native_ids(cover + reference), {number})
        self.assertEqual(native_ids("NIST AI 100-1\nFramework\n"), {"NIST AI 100-1"})
        self.assertIsNone(native_ids(title + reference))
        self.assertEqual(native_ids(f"{series}\n{title}\n{number}"), set())
        self.assertEqual(native_ids(f"{number} (draft)\n{title}"), set())
        rows = passages([((1, 1), cover + reference)], FIELD)
        self.assertTrue(any(row.text == title and row.code == number for row in rows))
        self.assertFalse(any(row.text.startswith("NIST AI ") for row in rows))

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
        self.assertEqual(len(passages([((1, 0), "Some text.\n" * (DENSE_PASSAGES + 1))], FIELD)), DENSE_PASSAGES + 1)

    def test_semantic_reader_defers_assets_until_they_are_needed(self):
        with tempfile.TemporaryDirectory() as empty:
            reader = SemanticReader(empty)
            rows = [Passage(0, "a labelled source", "0012")]
            self.assertEqual(reader.compare("query", rows), ([], None))
            rows.append(Passage(1, "another labelled source", "7319"))
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
                reader.compare("query", rows)

    def test_offline_replay_protects_previously_accepted_pairs(self):
        from train_context_sleep import fit

        examples = [(lang, kind, score, answer) for lang in SHARED_LIMITS
                    for kind, score, answer in (("unique", 0.8, "0001"), ("shared", 0.86, None),
                                                ("shared", 0.94, None))]
        self.assertEqual(fit(examples)["ja"], 0.83)
        examples.append(("ja", "replay", 0.88, "7193"))
        self.assertEqual(fit(examples), {"en": 0.83, "ja": 0.91, "zh": 0.83})
        examples.append(("ja", "replay", 0.96, "1357"))
        with self.assertRaises(ValueError):
            fit(examples)

    def test_shared_passage_veto_uses_source_script_and_preserves_existing_guards(self):
        scores = [[0.88, 0.80]] * 3
        for script, texts in (("en", ("A cinema", "A movie theater")),
                              ("ja", ("映画を上映する", "映画が見られる")),
                              ("zh", ("电影院", "放映电影的场所"))):
            with self.subTest(script=script):
                rows = [Passage(0, texts[0], "0012"), Passage(1, texts[1], "7823")]
                cutoff = SHARED_LIMITS[script]
                self.assertIsNone(select_evidence(rows, scores, cutoff))
                self.assertEqual(select_evidence(rows, scores, cutoff - 0.001).code, "0012")
                self.assertIsNone(select_evidence(rows, [[0.85, 0.85]] * 3, 0.1))
                self.assertIsNone(select_evidence(rows, [[0.89, 0.81], [0.80, 0.88], [0.80, 0.88]], 0.1))
        mixed = [Passage(0, "A theater", "0012"), Passage(1, "上映する", "7823")]
        self.assertEqual(select_evidence(mixed, scores, 0.97).code, "0012")

    def test_han_query_must_add_evidence_to_a_related_pair(self):
        rows = [Passage(0, "样品舱显示温度", "0012"), Passage(1, "样品舱显示湿度", "7319")]
        question = "显示样品重量的功能，记录编号是多少？"
        for scores, expected in (
            ([[0.85, 0.82], [0.84, 0.81], [0.85, 0.82]], None),
            ([[0.86, 0.81], [0.84, 0.81], [0.85, 0.82]], "0012"),
            ([[0.87, 0.84], [0.87, 0.84], [0.89, 0.86]], "0012"),
        ):
            with self.subTest(scores=scores):
                result = select_evidence(rows, scores, 0.865, question=question)
                self.assertEqual(result.code if result else None, expected)

    def test_semantic_cache_reuses_only_an_equal_batch(self):
        import numpy as np

        class Session:
            calls = 0

            def run(self, _, feed):
                self.calls += 1
                return [np.ones((*feed["input_ids"].shape, 4), dtype=np.float32)]

        reader = SemanticReader(".")
        reader.tokenizer = SimpleNamespace(encode_batch=lambda batch: [
            SimpleNamespace(ids=[1, 2], attention_mask=[1, 1]) for _ in batch
        ])
        reader.session = Session()
        first = Passage(0, "first passage", "0012")
        other = Passage(1, "other passage", "7319")
        relabelled = Passage(other.revision, other.text, "0001")
        scores = reader.compare("Which code applies?", [first, other])
        self.assertEqual(reader.compare("Which code applies?", [first, relabelled]), scores)
        self.assertEqual(reader.session.calls, 1)
        reader.compare("Which code describes the hinge?", [first, other])
        reader.compare("Which code applies?", [other, first])
        self.assertEqual(reader.session.calls, 3)

    def test_matching_temperature_can_break_a_semantic_tie(self):
        left = Passage(0, "The unit was calibrated at −5 °C.", "0042")
        right = Passage(1, "The unit was calibrated at 25 °C.", "7193")
        question = "Which code describes calibration at -5.0 ℃?"
        scores = [[0.86, 0.86]] * 3
        self.assertEqual(select_evidence([left, right], scores, 0.97, question=question).code, "0042")
        for rival, lookup in (
            (right, "Which code describes calibration at 70 °C?"),
            (Passage(1, "The unit was calibrated at 25 °F.", "7193"), question),
            (Passage(1, "The chamber is heated at 25 °C.", "7193"), question),
            (Passage(1, "The unit was calibrated at −5.0 °C.", "7193"), question),
        ):
            with self.subTest(rival=rival, lookup=lookup):
                self.assertIsNone(select_evidence([left, rival], scores, 0.97, question=lookup))
        for lookup in ("Which code describes calibration at -5 °C or higher?",
                       "Which code describes calibration at -5 °C or 25 °C?"):
            self.assertIsNone(select_evidence([left, right], [[0.90, 0.84]] * 3, 0.82, question=lookup))
        missing = Passage(0, left.text, None)
        self.assertIsNone(select_evidence([missing, right], [[0.86, 0.90]] * 3, 0.97, question=question))
        self.assertIsNone(select_evidence([left, right], [[0.80, 0.80]] * 3, 0.97, question=question))

    def test_close_japanese_pair_requires_consistent_retrieval_leads(self):
        rows = [Passage(0, "ポンプは霜が降りると停止する。", "0012"),
                Passage(1, "氷点下になると噴水を止める。", "7823")]
        scores = [[0.856, 0.840], [0.870, 0.851], [0.915, 0.870]]
        self.assertIsNone(select_evidence(rows, scores, 0.886, question="凍る日に止める仕組みは何番？"))
        self.assertEqual(select_evidence(rows, [[0.89, 0.79]] * 3, 0.885,
                                         question="新しい条件を記載した記録番号は？").code, "0012")

    def test_english_pair_override_needs_explicit_conditions(self):
        rows = [Passage(0, "The lamp flashes when charge is low.", "0012"),
                Passage(1, "The lamp flashes when pairing finishes.", "7823")]
        question = "Which number applies to a low-battery warning?"
        scores = [[0.88, 0.83], [0.90, 0.85], [0.91, 0.84]]
        self.assertEqual(select_evidence(rows, scores, 0.89, question=question).code, "0012")
        equivalents = [Passage(0, "An orchard uses bees for pollination.", "0012"),
                       Passage(1, "Insects carry pollen to the blossom.", "7823")]
        self.assertIsNone(select_evidence(equivalents, scores, 0.89,
                                          question="Which code describes flowers visited by insects?"))

    def test_phrase_match_checks_for_equivalent_short_passages_with_and_without_semantic_review(self):
        request = prepare(json.dumps({
            "record": "A", "question": "Which code describes power from the sun?",
            "sources": [
                {"record": "A", "revision": 1, "text": "Panels make electricity from sunlight.\nRecord ID: 0042"},
                {"record": "A", "revision": 2, "text": "Solar cells produce power from the sun.\nRecord ID: 7193"},
            ],
        }))
        reader = SemanticReader(".")
        reader.compare = lambda *_: ([[0.86, 0.90]] * 3, 0.91)
        engine = Engine.__new__(Engine)
        engine.kind = "separate"
        self.assertEqual(engine.answer(request, [], guarded=True), "Unknown")
        engine.semantic = reader
        self.assertEqual(engine.answer(request, [], guarded=True), "Unknown")
        reader.compare = lambda *_: ([[0.75, 0.90]] * 3, 0.74)
        self.assertEqual(engine.answer(request, [], guarded=True), "7193")

    def test_japanese_phrase_review_requires_rival_support_near_threshold(self):
        reader = SemanticReader(".")
        entries = [
            ((1, 0), "白色光を分ける。\nRecord ID: 0042"),
            ((0, 1), "虹の色に分ける。\nRecord ID: 7193"),
        ]
        question = "光を虹色に分ける仕組みは何番ですか？"
        for rival_score, expected in ((0.889, None), (0.870, "7193")):
            with self.subTest(rival_score=rival_score):
                reader.compare = lambda *_: ([[0.83, 0.88], [0.85, 0.89], [rival_score, 0.92]], 0.879)
                self.assertEqual(reader.review_phrase(question, entries, FIELD, "7193"), expected)

    def test_parallel_measurements_require_the_claim_and_a_unique_bound_identifier(self):
        from context_semantic import exact_measurement_evidence

        left = "The spring carriage releases at 12 kg during inspection.\nRecord ID: 1274"
        right = "The spring carriage releases at 18 kg during inspection.\nRecord ID: 6503"
        template = "which identifier states that the spring carriage releases at {} during inspection"
        for left_text, right_text, question, expected in (
            (left, right, template.format("12.0 kg"), "1274"),
            (left, right, template.format("18 kg"), "6503"),
            (left, right, template.format("12 kg or above"), None),
            (left, right, template.format("15 kg"), None),
            (left, right, template.format("12 kg").replace("releases", "locks"), None),
            (left, right.replace("18 kg", "18 ms"), template.format("12 kg"), None),
            (left, right.replace("18 kg", "12.0 kg"), template.format("12 kg"), None),
            (left, right.split("\n")[0], template.format("18 kg"), None),
            (left, right + "\n\nAdditional inspection.", template.format("12 kg"), None),
        ):
            with self.subTest(question=question, right=right_text):
                evidence = exact_measurement_evidence(question, [((1, 0), left_text), ((0, 1), right_text)], FIELD)
                self.assertEqual(evidence.code if evidence else None, expected)

    def test_measurement_claims_do_not_require_the_semantic_encoder(self):
        from benchmark_context_measurements import cases as measurement_cases

        engine = object.__new__(Engine)
        engine.semantic = None
        engine.kind = "separate"
        engine.evidence_margin = lambda *_: 1
        for category, case, expected in measurement_cases():
            with self.subTest(category=category, language=case["language"], question=case["question"]):
                request = prepare(json.dumps(case, ensure_ascii=False))
                evidence = []
                answer = engine.answer(request, [], guarded=True, on_evidence=evidence.append)
                if expected != UNAVAILABLE[case["language"]]:
                    self.assertEqual(answer, expected)
                    source = next(source for source in case["sources"] if source["text"].endswith(" " + expected))
                    self.assertEqual([(item.text, item.code) for item in evidence],
                                     [(source["text"].splitlines()[0], expected)])
                else:
                    self.assertEqual(answer, UNAVAILABLE[case["language"]])
                    self.assertEqual(evidence, [])

    def test_measurement_action_and_negation_bind_to_the_right_source(self):
        from benchmark_context_holdout import holdout
        from benchmark_context_public_actions import public_actions
        from benchmark_context_public_conditions import public_conditions

        engine = Engine()
        engine.semantic = None
        for (category, case, expected), _, source_language, source in [
            *holdout(), *public_actions(), *public_conditions(),
        ]:
            with self.subTest(category=category, language=case["language"], source_language=source_language):
                question = prepare(json.dumps(case, ensure_ascii=False))
                evidence = []
                answer = engine.answer(question, engine.encoder.sections(question), guarded=True,
                                       on_evidence=evidence.append)
                self.assertEqual(answer, expected)
                statement = source.get("claim", source["text"].splitlines()[0]) if source else None
                self.assertEqual([item.text for item in evidence], [statement] if statement else [])

    def test_action_parser_does_not_treat_an_actor_as_the_affected_object(self):
        from context_semantic import measured_claim

        self.assertIsNone(measured_claim("The clay press releases at 18 kPa."))
        self.assertIsNone(measured_claim("The vent valve opens at 172 kPa/h."))
        self.assertIsNone(measured_claim("The vent valve does not open or close at 172 kPa."))
        self.assertIsNone(measured_claim("The vent valve closes at 172 kPa if pressure goes up."))
        self.assertIsNone(measured_claim("The optical gate opens at 120 MS."))
        self.assertIsNone(measured_claim("The optical gate opens at 120-150 ms."))
        self.assertIsNone(measured_claim("The stormwater sampler collects at 2 min intervals after the lower threshold "
                                         "after the higher threshold."))

    def test_measured_claim_does_not_approve_an_unparsed_competitor(self):
        from context_semantic import measured_claim_evidence

        q = "Which identifier describes the optical gate opening at 0.120 s?"
        left = ((1, 0), "The optical gate opens at 120 ms.\nRecord ID: 1274")
        right = ((0, 1), "The optical gate clears its beam at 120 ms.\nRecord ID: 6503")
        self.assertEqual(measured_claim_evidence(q, [left, right], FIELD), set())

    def test_measured_claim_uses_exact_conversion_within_each_dimension(self):
        from context_semantic import measured_claim

        measurements = (
            ("spring carriage releases", "12 kg", "12000 g", "12 Pa"),
            ("optical gate opens", "120 ms", "0.120 s", "120 g"),
            ("bell activates", "35 kPa", "35000 Pa", "35 kg"),
        )
        for action, original, converted, wrong_dimension in measurements:
            with self.subTest(action=action):
                claim = measured_claim(f"The {action} at {original}.")
                self.assertIsNotNone(claim)
                self.assertEqual(claim, measured_claim(f"The {action} at {converted}."))
                self.assertNotEqual(claim, measured_claim(f"The {action} at {wrong_dimension}."))

    def test_raw_sampling_answers_cover_every_expected_byte_range(self):
        from benchmark_context_raw_sampling import raw_sampling_cases
        from benchmark_context_roadmap import source_locations

        engine = Engine()
        engine.semantic = None
        for (category, case, expected), _, _, source in raw_sampling_cases():
            with self.subTest(category=category, language=case["language"]):
                request = prepare(json.dumps(case, ensure_ascii=False))
                evidence = []
                self.assertEqual(engine.answer(request, engine.encoder.sections(request), guarded=True,
                                               on_evidence=evidence.append), expected)
                if source is None:
                    self.assertEqual(evidence, [])
                    continue
                self.assertEqual(len(evidence), 1)
                locations = source_locations(case, evidence[0].locations)
                self.assertTrue(all(span["revision"] == source["revision"] for span in locations))
                data = source["text"].encode()
                self.assertEqual(tuple(data[span["startByte"]:span["endByte"]].decode() for span in locations),
                                 source["snippets"])

    def test_joined_measurements_require_a_single_complete_record(self):
        from context_semantic import measured_claim_evidence

        entries = [
            ((1, 0), "The optical gate opens at 120 ms.\nThe bell activates at 35 kPa.\nRecord ID: 8143"),
            ((0, 1), "The optical gate opens at 150 ms.\nThe bell activates at 42 kPa.\nRecord ID: 6021"),
        ]
        question = "Which identifier describes the light barrier unblocking at 0.120 s and the audible signal sounding at {} Pa?"
        found = measured_claim_evidence(question.format(35000), entries, FIELD)
        self.assertEqual(found.code, "8143")
        self.assertEqual(len(found.locations), 2)
        self.assertEqual(measured_claim_evidence(question.format(42000), entries, FIELD), set())
        self.assertEqual(measured_claim_evidence(question.format(35000), [entries[0], entries[0]], FIELD), set())

    def test_raw_sampling_binds_the_interval_to_the_stated_discharge(self):
        from benchmark_context_raw_sampling import read_excerpt
        from context_semantic import measured_claim_evidence

        changed = read_excerpt("staged").replace("56 ft3/s", "58 ft3/s")
        entries = [
            ((1, 0), changed + "Record ID: 2234"),
            ((0, 1), read_excerpt("fixed") + "Record ID: 9910"),
        ]
        question = ("Which identifier describes the runoff sampler collecting at 420 s intervals "
                    "after the higher threshold at a discharge of {} ft³/s?")
        self.assertEqual(measured_claim_evidence(question.format(56), entries, FIELD), set())
        found = measured_claim_evidence(question.format(58), entries, FIELD)
        self.assertEqual(found.code, "2234")
        self.assertEqual(len(found.locations), 2)

    def test_condition_evidence_keeps_byte_offsets_in_a_multi_action_record(self):
        from benchmark_context_public_conditions import public_conditions
        from benchmark_context_roadmap import evidence_location

        (_, case, expected), _, _, source = next(item for item in public_conditions()
                                                  if item[0][0] == "switch-action")
        # The same record can put separate clauses on one line. The reported
        # range must still point to the switched interval rather than the record label.
        selected = next(item for item in case["sources"] if item["revision"] == source["revision"])
        lines = selected["text"].splitlines()
        selected["text"] = "; ".join(lines[:-1]) + "\n" + lines[-1]
        request = prepare(json.dumps(case, ensure_ascii=False))
        engine = Engine()
        engine.semantic = None
        evidence = []
        self.assertEqual(engine.answer(request, engine.encoder.sections(request), guarded=True,
                                       on_evidence=evidence.append), expected)
        location = evidence_location(case, [item.text for item in evidence])
        self.assertEqual(location["revision"], source["revision"])
        self.assertEqual(selected["text"].encode()[location["startByte"]:location["endByte"]].decode(), source["claim"])

    def test_an_event_condition_does_not_implicitly_choose_a_revision(self):
        from benchmark_context_fact_pairs import fact_cases

        engine = Engine.__new__(Engine)
        for category, case, _ in fact_cases():
            if category == "fact-condition":
                with self.subTest(language=case["language"]):
                    request = prepare(json.dumps(case, ensure_ascii=False))
                    self.assertEqual(engine.answer(request, [], guarded=True), UNAVAILABLE[case["language"]])

    def test_phrase_review_keeps_distinguishing_facts_in_near_duplicates(self):
        reader = SemanticReader(".")
        entries = [
            ((1, 0), "The rain sensor closes the hatch.\nRecord ID: 1274"),
            ((0, 1), "The wind sensor closes the hatch.\nRecord ID: 6503"),
        ]
        question = "Which code describes the rain sensor closing the hatch?"
        reader.compare = lambda *_: ([[0.90, 0.87], [0.93, 0.90], [0.97, 0.94]], 0.96)
        self.assertEqual(reader.review_phrase(question, entries, FIELD, "1274"), "1274")
        reader.compare = lambda *_: ([[0.90, 0.87], [0.93, 0.90], [0.97, 0.96]], 0.96)
        self.assertIsNone(reader.review_phrase(question, entries, FIELD, "1274"))
        temperatures = [
            ((1, 0), "The unit is calibrated at 20 °C.\nRecord ID: 1274"),
            ((0, 1), "The unit is calibrated at 35 °C.\nRecord ID: 6503"),
        ]
        self.assertEqual(reader.review_phrase("Which code is for calibration at 20 °C?",
                                               temperatures, FIELD, "1274"), "1274")
        self.assertIsNone(reader.review_phrase("Which code is for calibration at 35 °C?",
                                               temperatures, FIELD, "1274"))

    def test_long_record_competition_keeps_unlabelled_rivals(self):
        rows = [Passage(0, "The pressure monitor sounds an alert after a surge.", "1274"),
                Passage(0, "The spare forms are in the drawer.", None),
                Passage(1, "An abrupt pressure rise makes the gauge give a warning.", None),
                Passage(1, "A box arrived at noon.", None)]
        scores = [[0.91, 0.78, 0.86, 0.77]] * 3
        similarity = ((1., 0.76, 0.92, 0.77), (0.76, 1., 0.74, 0.81),
                      (0.92, 0.74, 1., 0.76), (0.77, 0.81, 0.76, 1.))
        question = "Which code describes the pressure monitor's alert?"
        self.assertIsNone(select_evidence(rows, scores, similarity, question=question))

        scores = [[0.91, 0.78, 0.76, 0.77]] * 3
        evidence = select_evidence(rows, scores, similarity, question=question)
        self.assertEqual(evidence.code, "1274")

    def test_long_phrase_review_distinguishes_explicit_opposite_lock_actions(self):
        reader = SemanticReader(".")
        scores = [[0.93, 0.88, 0.77]] * 3
        similarity = ((1., 0.94, 0.80), (0.94, 1., 0.79), (0.80, 0.79, 1.))

        def compare(_, rows):
            self.assertEqual(len(rows), 3)
            self.assertEqual(sum(row.revision == rows[0].revision for row in rows), 1)
            return scores, similarity

        reader.compare = compare
        question = "Which number describes the latch unlocking when a visitor taps a card?"
        first = "The latch unlocks when a visitor taps a card.\nRecord ID: 1274\n\nThe ledger is on the desk."
        for rival, expected in (("The latch locks when the door is pushed shut.", "1274"),
                               ("A visitor can tap a card to unlock the latch.", None)):
            with self.subTest(rival=rival):
                entries = [((1, 0), first), ((0, 1), rival + "\n\nThe first box was put away.")]
                self.assertEqual(reader.review_phrase(question, entries, FIELD, "1274"), expected)

    def test_screening_reads_late_passages_in_bounded_batches(self):
        import numpy as np

        from context_semantic import SCREEN_BATCH_ROWS

        reader = SemanticReader(".")
        requested_batches = []
        question = "Which number describes the target mechanism?"
        late = Passage(0, "The target mechanism appears here.", "1274")
        other = Passage(1, "Another mechanism is described here.", None)
        first = [Passage(0, f"Background note {i}.", "1274") for i in range(30)] + [late]
        second = [Passage(1, f"Additional note {i}.", None) for i in range(30)] + [other]

        def encode(batch):
            requested_batches.append(batch)
            vectors = []
            for item in batch:
                if "target mechanism" in item:
                    vectors.append((1., 0.))
                elif "Another mechanism" in item:
                    vectors.append((0.6, 0.8))
                else:
                    vectors.append((int(item.split("note ")[1].rstrip(".")) / 100, 0.))
            return np.array(vectors)

        reader._encode = encode
        shortlist, _ = reader._shortlist(question, (first, second))
        self.assertGreater(len(requested_batches), 1)
        self.assertTrue(all(len(batch) <= SCREEN_BATCH_ROWS + 2 for batch in requested_batches))
        self.assertIn(late, shortlist)
        self.assertIn(other, shortlist)

    def test_repeated_code_keeps_distinct_local_passages_for_review(self):
        rows = [
            Passage(0, "The inventory is stored in the office.", "1274"),
            Passage(0, "The pressure gauge signals an abrupt rise.", "1274"),
            Passage(1, "A sharp pressure rise triggers a warning.", None),
        ]
        reader = SemanticReader(".")

        def shortlist(_, groups, *, batch_rows):
            from context_semantic import PHRASE_BATCH_ROWS

            self.assertEqual(batch_rows, PHRASE_BATCH_ROWS)
            self.assertEqual(groups[0], rows[:2])
            self.assertEqual(groups[1], rows[2:])
            return rows[1:], (b"snapshot", {})

        reader._shortlist = shortlist
        reader.compare = lambda *_, **__: ([[0.90, 0.86]] * 3, 0.93)
        self.assertIsNone(reader._review_long_phrase("Which code describes the pressure warning?", rows, [0, 1], "1274"))
        reader.compare = lambda *_, **__: ([], None)
        self.assertIsNone(reader._review_long_phrase("Which code describes the pressure warning?", rows, [0, 1], "1274"))

    def test_long_phrase_guard_preserves_a_named_subject(self):
        from context_semantic import competing_revision

        rows = [Passage(0, "河边磨坊的值守员登记了状态。", "1274"),
                Passage(1, "山顶仓库的值守员登记了状态。", "6503"),
                Passage(1, "办公室保留了备份。", None)]
        similarity = ((1., 0.94, 0.80), (0.94, 1., 0.81), (0.80, 0.81, 1.))
        question = "河边磨坊用的编号是多少？"
        self.assertFalse(competing_revision(rows, [[0.93, 0.86, 0.80]] * 3,
                                             similarity, question, 0, phrase_match=True))
        self.assertTrue(competing_revision(rows, [[0.90, 0.86, 0.80]] * 3,
                                            similarity, question, 0, phrase_match=True))

    def test_semantic_passage_remains_subject_to_photon_confirmation(self):
        from context_worker import response_ranges

        excerpt = "A tactile plaque is used."
        prefix = "案内。\n"
        sources = [
            {"record": "A", "revision": 1, "text": prefix + excerpt + "\nRecord ID: 0042"},
            {"record": "A", "revision": 2, "text": "Visitors listen to a tour.\nRecord ID: 7319"},
        ]

        class Reader:
            def select(self, question, entries, field):
                rows = passages(entries, field)
                scores = [0.84 if row.text == excerpt else 0.75 for row in rows]
                return select_evidence(rows, [scores] * 3)

        engine = Engine.__new__(Engine)
        engine.kind = "separate"
        engine.semantic = Reader()
        for ordered in (sources, sources[::-1]):
            selected = []
            request = prepare(json.dumps({
                "record": "A", "question": "Which number describes embossed characters?", "sources": ordered,
            }), selected_sources=selected)
            for margin, expected in ((0.0, "Unknown"), (1.0, "0042")):
                with self.subTest(margin=margin, first=ordered[0]["revision"]):
                    evidence = []
                    engine.evidence_margin = lambda *_: margin
                    result = engine.answer(request, [], guarded=True, on_evidence=evidence.append)
                    self.assertEqual(result, expected)
                    ranges = response_ranges(result, evidence, selected)
                    if margin:
                        self.assertEqual(len(ranges), 1)
                        position = ranges[0]
                        self.assertEqual(position["revision"], 1)
                        raw = sources[0]["text"].encode()
                        self.assertEqual(raw[position["startByte"]:position["endByte"]].decode(), excerpt)
                        self.assertEqual(position["startByte"], len(prefix.encode()))
                    else:
                        self.assertEqual(ranges, [])

    def test_semantic_location_does_not_guess_after_normalization_or_repetition(self):
        first = "Internet Engineering Task Force (IETF)                     RFC 5123\n\nAbstract\n"
        body = "Ｐlaque is present.\n"
        rows = passages([((1, 1), first + body)], FIELD, bodies=[body])
        normalized = next(row for row in rows if row.text == "Plaque is present")
        self.assertIsNone(normalized.evidence().source_index)
        evidence = GroundedEvidence("same.", "0042", source_index=0)
        self.assertEqual(evidence.locate_verbatim([((1, 1), "same. same.")]).locations, ())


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
