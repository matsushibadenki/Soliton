"""Compare unmodified publication table blocks and a matched compact suite."""

import argparse
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_bts import bts_cases
from benchmark_context_exact import question_case, revisions
from benchmark_context_federal import compact, samples as federal_cases
from benchmark_context_jats import SOURCES as JATS, example, prepare_source, samples as jats_cases

FEDERAL = {
    "January H.6": ("h6.html", "h6/20240123/", "1be46d50adcdb8f1be1f94bb353e3627bf880a8370805d3cac8b596a95b23fae"),
    "February H.6": ("h6-feb.html", "h6/20240227/", "6afe4f33487563ad7a0fc584b86705bb4968a2d12a12f8043b1cc2b10a0e796b"),
    "H.4.1": ("h41.html", "h41/20240118/", "d07703f4e2cafc3fbe0916a3018242ac3266ec99bdee571dc27397570ffbb3be"),
    "Compact H.4.1": ("h41-25.html", "h41/20240125/", "75600aec204abe709fc0b6a1e91576f485fa3802ee33eeb7b1105abd1d3a0463"),
}
TABLE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)


def download(directory, *, fetch):
    result = {}
    for series, (name, route, digest) in FEDERAL.items():
        path = directory / name
        if fetch and not path.exists():
            with urlopen(f"https://www.federalreserve.gov/releases/{route}", timeout=25) as response:
                path.write_bytes(response.read(2_000_000))
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected archive snapshot for {name}")
        source = data.decode("utf-8")
        heading = re.search(r"<title>(.*?)</title>", source, re.S)[1]
        result[series] = (" ".join(unescape(heading).split()), source)
    return result


def original_sources(federal):
    result = {}
    for series in ("January H.6", "February H.6", "H.4.1"):
        heading, source = federal[series]
        tables = list(TABLE.finditer(source))
        if series.endswith("H.6"):
            # Keep all three publisher table blocks and their intervening notes.
            end = source.index("</ol>", tables[2].end()) + len("</ol>")
            body = source[tables[0].start():end]
        else:
            # The first data table uses numeric footnote markers. Keep the
            # original separate notes table without manufacturing HTML links.
            body = tables[1][0] + "\n" + tables[3][0]
        result[series] = heading + "\n\n" + body
    return result


def original_jats(directory, *, fetch):
    result = {}
    for code, (filename, _, _) in JATS.items():
        compact_source = prepare_source(code, directory, fetch)
        title = compact_source.split("\n\n", 1)[0]
        raw = (directory / filename).read_text()
        marked = example(raw, "1974-75" if code == "JATS 1.3d1" else 'rid="TF1-150"')
        table = TABLE.search(marked)[0]
        notes = re.search(r"<table-wrap-foot>.*?</table-wrap-foot>", marked, re.S)
        result[code] = title + "\n\n" + table + (notes[0] if notes else "")
    return result


def original_group_cases(jats):
    pair = (jats["JATS 1.3d1"], jats["JATS 1.4"])
    wording = {
        "en": "Which document reports 2,986 for Preschool Teachers as Public in 1974-75?",
        "ja": "1974-75のPreschoolのTeachersで、Publicが2,986になるのはどの資料ですか？",
        "zh": "在1974-75期间，Preschool的Teachers中Public记为2,986，这出自哪份文档？",
    }
    for language, question in wording.items():
        entries = revisions("original-jats", pair)
        yield question_case("original-jats-group", language, "original-jats", entries, question, "JATS 1.3d1")
        yield question_case("original-jats-other-group", language, "original-jats", entries,
                            question.replace("Preschool", "Primary"), None)


def compact_inputs(federal, directory, *, fetch):
    result = {}
    for label in ("January H.6", "Compact H.4.1"):
        heading, source = federal[label]
        tables = list(TABLE.finditer(source))
        first = tables[0 if label == "January H.6" else 1][0]
        head, body = first.split("</thead>", 1)
        row = re.search(r"<tr\b[^>]*>.*?</tr>", body, re.S | re.I)[0]
        fragment = head + "</thead><tbody>" + row + "</tbody></table>"
        if label == "January H.6":
            fragment += "".join(re.search(rf'<li id="t1tg1f{n}">.*?</li>', source, re.S)[0] for n in (4, 8))
            code = "H.6"
        else:
            fragment += "<li>Face value of the securities.</li>"
            code = "H.4.1"
        result[code] = heading + "\n\n" + compact(fragment)
    jats = {code: prepare_source(code, directory, fetch) for code in ("JATS 1.3d1", "JATS 1.4")}
    return [*bts_cases(), *federal_cases(result), *jats_cases(jats)]


QUESTIONS = {
    "en": (
        "What release puts narrow money at 20,280.9 for September 2022 with seasonal effects removed?",
        "Which report logs 20,248.0 of narrow money before seasonal adjustment in September 2022?",
        "What publication shows 21,525.1 for broad money once seasonal effects are stripped out in September 2022?",
        "September 2022 balances banks keep at the Fed were 3,131.4. Which release proves that?",
        "Which release reports 3,131.4 for September 2022 reserve balances before seasonal adjustment?",
        "What release has narrow money at 20,280.9 in August 2022 with seasonal effects removed?",
        "Where is the proof? Which release lists unadjusted narrow money at 20,280.9 in September 2022?",
        "Could you cite the release whose footnote mentions the main settlement accounts for reserve balances?",
        "Which release explains in a footnote that nonborrowed reserves come from deducting central bank lending?",
        "Which report's footnote describes where monetary base is held, in main settlement accounts?",
        "Which report shows broad money or narrow money at 20,280.9 for September 2022?",
        "Which release links `Total ($M) borrowings` to `emergency lending facilities` in a footnote?",
    ),
    "ja": (
        "2022年9月に季節性を除いた狭義通貨が20,280.9になるのはどの公表資料ですか？",
        "季節調整前の狭義通貨が2022年9月に20,248.0だったことを示す公表資料の番号は何ですか？",
        "2022年9月の季節調整済みの広義通貨が21,525.1と分かるのはどの資料ですか？",
        "2022年9月の準備預金残高3,131.4の根拠はどの公表資料ですか？",
        "2022年9月の季節調整前の準備預金残高3,131.4はどの公表資料で確認できますか？",
        "2022年8月の季節調整済みの狭義通貨20,280.9が載るのはどの公表資料ですか？",
        "2022年9月の季節調整前の狭義通貨が20,280.9と分かる資料の番号を知りたいです。",
        "準備預金残高について主決済口座と超過残高に触れる脚注があるのはどの資料ですか？",
        "非借入準備は借入を差し引くと説明する脚注はどの公表資料にありますか？",
        "基礎貨幣を主決済口座で保有すると説明する脚注はどの公表資料ですか？",
        "2022年9月の狭義通貨または広義通貨の20,280.9が載る資料の番号は何ですか？",
        "`Total ($M) borrowings` の脚注に `emergency lending facilities` とある刊行物の識別番号は何ですか？",
    ),
    "zh": (
        "剔除季节影响后，2022年9月的狭义货币为20,280.9。这是哪份发布？",
        "哪份统计报告显示2022年9月未经季节调整的狭义货币是20,248.0？",
        "去掉季节因素影响以后，广义货币在2022年9月是21,525.1。依据是哪份报告？",
        "2022年9月的准备金余额为3,131.4，哪份发布可以作为依据？",
        "哪份发布记载了2022年9月未季调的准备金余额为3,131.4？",
        "2022年8月经季节调整的狭义货币达到20,280.9，这个数字出自哪份报告？",
        "哪份报告里的原始序列把2022年9月的狭义货币记为20,280.9？",
        "哪份报告的脚注说准备金余额存放在主结算账户和超额余额账户里？",
        "哪份发布的附注说非借入准备金是扣除央行借款之后得出的？",
        "哪份发布的脚注说基础货币存在主结算账户里？",
        "哪份报告说2022年9月的广义货币或者狭义货币是20,280.9？",
        "把 `Total ($M) borrowings` 与脚注中的 `emergency lending facilities` 关联起来的出版物编号是多少？",
    ),
}


WRONG_YEAR = {
    "en": "Which release lists September narrow money of 20,280.9 after seasonal adjustment in 2023?",
    "ja": "2023年に季節調整後の狭義通貨が20,280.9となるのはどの資料ですか？",
    "zh": "哪份报告记载2023年经季节调整的狭义货币是20,280.9？",
}


def original_cases(sources):
    january, february, rival = (sources[label] for label in ("January H.6", "February H.6", "H.4.1"))
    duplicate = rival.split("\n\n", 1)[0] + "\n\n" + january.split("\n\n", 1)[1]
    malformed = rival + "\n<table><tbody>"
    stripped = re.sub(r'<li id="t1tg1f4">.*?</li>', '', january, count=1, flags=re.S)
    for language, questions in QUESTIONS.items():
        for category, pair, index, expected in (
            ("original-adjusted-m1", (january, rival), 0, "H.6"),
            ("original-adjusted-m1-reversed", (rival, january), 0, "H.6"),
            ("original-unadjusted-m1", (january, rival), 1, "H.6"),
            ("original-adjusted-m2", (january, rival), 2, "H.6"),
            ("original-shared-value-across-releases", (january, february), 3, None),
            ("original-explicit-column", (january, rival), 4, "H.6"),
            ("original-wrong-month", (january, rival), 5, None),
            ("original-wrong-adjustment", (january, rival), 6, None),
            ("original-accounts-footnote", (january, rival), 7, "H.6"),
            ("original-shared-footnote", (january, february), 7, None),
            ("original-dangling-footnote", (stripped, rival), 7, None),
            ("original-nonborrowed-footnote", (january, rival), 8, "H.6"),
            ("original-wrong-note-subject", (january, rival), 9, None),
            ("original-alternative-subjects", (january, rival), 10, None),
            ("original-nonlocal-cross-reference", (january, rival), 11, "H.6"),
            ("original-shared-coordinate", (january, duplicate), 0, None),
            ("original-truncated-rival", (january, malformed), 0, None),
        ):
            yield question_case(category, language, "original-table", revisions("original-table", pair),
                                questions[index], expected)
        yield question_case("original-wrong-year", language, "original-table",
                            revisions("original-table", (january, rival)), WRONG_YEAR[language], None)


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cohort", choices=("both", "original", "compact"), default="both")
    parser.add_argument("--language", choices=QUESTIONS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    args.source_dir.mkdir(parents=True, exist_ok=True)
    federal = download(args.source_dir, fetch=args.fetch)
    cases = []
    if args.cohort != "compact":
        cases.extend(original_cases(original_sources(federal)))
        cases.extend(original_group_cases(original_jats(args.source_dir, fetch=args.fetch)))
    if args.cohort != "original":
        cases.extend(compact_inputs(federal, args.source_dir, fetch=args.fetch))
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        result = evaluate_gateway(args.gateway, baseline=args.baseline_gateway, warmups=0,
                                  samples=cases, reverse=args.reverse, allow_invalid=True)
    else:
        result = evaluate(samples=cases, reverse=args.reverse, allow_invalid=True)
    print(json.dumps(result, ensure_ascii=False))
