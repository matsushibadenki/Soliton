"""Evaluate real Federal Reserve tables with merged headers and footnotes."""
import argparse
import hashlib
from html import escape, unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_exact import question_case, revisions
from benchmark_context_native_public import ambiguity_cases, samples as native_cases
from benchmark_context_screening import background_cases, extended_cases
from benchmark_context_unicode import samples as unicode_cases

RELEASES = {
    "H.6": ("h6", "20240123", "7df12e11c2e90ecfc7e4320a57eb5fa45fb3f8ca7daaba5dfb65a01f8d1bbca3", "t1tg1a1"),
    "H.4.1": ("h41", "20240125", "0c8c9e1038c409ad008cd801d32a0c58643f6bb96888d8315a204865b6658a71", "t1h1c1"),
}
QUESTIONS = {
    "en": (
        "Which publication identifier lists `Aug. 2022` with `Seasonally adjusted | M1 | 20,479.7`?",
        "Which publication identifier lists `Reserve Bank credit` under `Change from week ended | Jan 17, 2024`?",
        "Which publication identifier links `Reserve balances` to `master accounts` in a footnote?",
        "Which publication identifier links a row to `Face value of the securities`?",
        "Which publication identifier lists `Not seasonally adjusted | M1 | 20,479.7`?",
        "Give me the current identifier.",
    ),
    "ja": (
        "`Aug. 2022` の `Seasonally adjusted | M1 | 20,479.7` が載る刊行物の識別番号は何ですか？",
        "`Change from week ended | Jan 17, 2024` 欄に `Reserve Bank credit` が載る刊行物の識別番号は何ですか？",
        "`Reserve balances` の脚注に `master accounts` とある刊行物の識別番号は何ですか？",
        "`Face value of the securities` の脚注が表の行に紐付く刊行物の識別番号は何ですか？",
        "`Not seasonally adjusted | M1 | 20,479.7` が載る刊行物の識別番号は何ですか？",
        "現行版の識別番号を転記してください。",
    ),
    "zh": (
        "列出 `Aug. 2022` 的 `Seasonally adjusted | M1 | 20,479.7` 的出版物编号是多少？",
        "在 `Change from week ended | Jan 17, 2024` 栏列出 `Reserve Bank credit` 的出版物编号是多少？",
        "把 `Reserve balances` 与脚注中的 `master accounts` 关联起来的出版物编号是多少？",
        "将脚注 `Face value of the securities` 与表格中的一行关联起来的出版物编号是多少？",
        "列出 `Not seasonally adjusted | M1 | 20,479.7` 的出版物编号是多少？",
        "请抄录现行版本的编号。",
    ),
}


class CompactTable(HTMLParser):
    """Remove presentation attributes while preserving actual spans and footnote links."""

    TAGS = {"table", "thead", "tbody", "tr", "td", "th", "a", "sup", "li"}

    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.parts.append(" ")
        if tag in self.TAGS:
            allowed = {"rowspan", "colspan"} if tag in ("th", "td") else {"href"} if tag == "a" else {"id"} if tag == "li" else set()
            kept = "".join(f' {k}="{escape(v, quote=True)}"' for k, v in attrs if k in allowed and v is not None)
            self.parts.append(f"<{tag}{kept}>")

    def handle_endtag(self, tag):
        if tag in self.TAGS:
            self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        self.parts.append(escape(data))


def compact(fragment):
    parser = CompactTable()
    parser.feed(fragment)
    return re.sub(r">\s+<", "><", " ".join("".join(parser.parts).split()))


def prepare_release(series, directory, fetch):
    key, date, digest, marker = RELEASES[series]
    path = directory / f"{key}.html"
    if fetch and not path.exists():
        with urlopen(f"https://www.federalreserve.gov/releases/{key}/{date}/", timeout=20) as response:
            path.write_bytes(response.read(3_000_000))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {path.name}")
    source = data.decode("utf-8")
    title = " ".join(unescape(re.search(r"<title>(.*?)</title>", source, re.S)[1]).split())
    table = next(m[0] for m in re.finditer(r"<table\b[^>]*>.*?</table>", source, re.S | re.I) if marker in m[0])
    head, body = table.split("</thead>", 1)
    row = re.search(r"<tr\b[^>]*>.*?</tr>", body, re.S | re.I)[0]
    table = compact(head + "</thead><tbody>" + row + "</tbody></table>")
    if series == "H.6":
        notes = [re.search(rf'<li id="t1tg1f{number}">.*?</li>', source, re.S)[0] for number in (4, 8)]
    else:
        note = re.search(r">Face value of the securities\.<", source)[0][1:-1]
        notes = [f"<li>{note}</li>"]
    excerpt = title + "\n\n" + table + "\n" + "\n".join(compact(note) for note in notes)
    if len(excerpt.encode()) > 2048:
        raise ValueError("Release excerpt exceeds the per-source limit")
    return excerpt


def samples(texts):
    money, balances = texts["H.6"], texts["H.4.1"]
    shared = balances.split("\n\n", 1)[0] + "\n\n" + money.split("\n\n", 1)[1]
    missing = money.replace(" - H.6 - ", " - [omitted] - ", 1)
    duplicate = money + '\n<li id="t1tg1f4">The alternate definition was withdrawn.</li>'
    for language, questions in QUESTIONS.items():
        merged, changes, linked, unlinked, wrong_column, scope = questions
        for category, pair, question, expected in (
            ("fed-merged-column", (money, balances), merged, "H.6"),
            ("fed-merged-change", (money, balances), changes, "H.4.1"),
            ("fed-linked-note", (money, balances), linked, "H.6"),
            ("fed-unlinked-note", (money, balances), unlinked, None),
            ("fed-wrong-column", (money, balances), wrong_column, None),
            ("fed-shared-cell", (money, shared), merged, None),
            ("fed-missing-number", (missing, balances), merged, None),
            ("fed-duplicate-note-id", (duplicate, balances), linked, None),
            ("fed-scoped", (money, balances), scope, "H.4.1"),
        ):
            record = "federal-release"
            yield question_case(category, language, record, revisions(record, pair), question, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--native-source-dir", type=Path)
    parser.add_argument("--unicode-source-dir", type=Path)
    parser.add_argument("--language", choices=QUESTIONS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    excerpts = args.source_dir / "federal-excerpts.json"
    if args.prepare:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        sources = {series: prepare_release(series, args.source_dir, args.fetch) for series in RELEASES}
        excerpts.write_text(json.dumps(sources, ensure_ascii=False))
    else:
        from test_context_passages import evaluate, evaluate_gateway

        cases = []
        if args.native_source_dir:
            native = json.loads((args.native_source_dir / "native-public-excerpts.json").read_text())
            cases.extend((*extended_cases(), *background_cases(), *native_cases(native), *ambiguity_cases(native)))
        if args.unicode_source_dir:
            cases.extend(unicode_cases(json.loads((args.unicode_source_dir / "unicode-excerpts.json").read_text())))
        cases.extend(samples(json.loads(excerpts.read_text())))
        if args.language:
            cases = [case for case in cases if case[1]["language"] == args.language]
        if args.gateway:
            result = evaluate_gateway(
                args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases, warmups=0
            )
        else:
            result = evaluate(reverse=args.reverse, samples=cases)
        print(json.dumps(result, ensure_ascii=False))
