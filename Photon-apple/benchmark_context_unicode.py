"""Evaluate structured excerpts from two pinned Unicode Standard Annexes."""
import argparse
import hashlib
from html import unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_exact import question_case, revisions
from benchmark_context_native_public import ambiguity_cases, samples as native_cases
from benchmark_context_screening import background_cases, extended_cases

ANNEXES = {
    14: (53, "ca2761909a11f8e7589704ebf71e863ef9834046333f7ae6605c93a3e2dcb879",
         ("Table1",)),
    29: (45, "4579c185bd45feac761de590d874aca71788e339b35179318a4c43412fd4f9e4",
         ("Table_Boundary_Symbols", "Table_Word_Break_Property_Values")),
}
QUESTIONS = {
    "en": (
        "Which publication identifier discusses `WJ | Word Joiner`?",
        "Which publication identifier explains `→ | Treat whatever on the left side`?",
        "Which publication identifier uses `UAX41` as a technical rule?",
        "Give me the current identifier.",
        "Which publication identifier describes finding positions for wrapping lines?",
    ),
    "ja": (
        "`WJ | Word Joiner` を扱う刊行物の識別番号は何ですか？",
        "`→ | Treat whatever on the left side` を説明する刊行物の識別番号は何ですか？",
        "`UAX41` を技術規則として使う刊行物の識別番号は何ですか？",
        "現行版の番号を転記してください。",
        "表示するときに行を折り返せる位置を求める刊行物の識別番号は何ですか？",
    ),
    "zh": (
        "讨论 `WJ | Word Joiner` 的出版物编号是多少？",
        "解释 `→ | Treat whatever on the left side` 的出版物编号是多少？",
        "把 `UAX41` 当作技术规则的出版物编号是多少？",
        "请抄录现行版本的编号。",
        "解释如何寻找适合换行位置的出版物编号是多少？",
    ),
}


def plain(fragment):
    return " ".join(unescape(re.sub(r"<[^>]+>", "", fragment)).split())


def table(source, name):
    marker = re.search(rf'\bname="{name}"', source)
    fragment = source[marker.start():]
    caption = plain(fragment[fragment.index(">") + 1:fragment.index("</p>")].split("</a>")[0])
    contents = re.search(r"<table\b[^>]*>(.*?)</table>", fragment, re.S)[1]
    yield caption
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", contents, re.S):
        # Some pinned table cells use an implicit closing tag.
        cells = [plain(cell) for cell in re.split(r"<t[dh]\b[^>]*>", row)[1:]]
        if len(cells) >= 2 and all(cells):
            yield "| " + " | ".join(cells) + " |"


def prepare_annex(number, directory, fetch):
    revision, digest, tables = ANNEXES[number]
    path = directory / f"tr{number}-{revision}.html"
    if fetch and not path.exists():
        with urlopen(f"https://www.unicode.org/reports/tr{number}/{path.name}", timeout=25) as response:
            path.write_bytes(response.read(2_000_000))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {path.name}")
    source = data.decode("utf-8")
    cover = re.search(r'<h2 class="uaxtitle">(.*?)</h2>\s*<h1>(.*?)</h1>', source, re.S)
    summary = re.search(r'class="summary">Summary</h4>\s*<p>(.*?)</p>', source, re.S)
    references = re.search(r'name="References"[^>]*>.*?</h2>\s*<p>(.*?)</p>', source, re.S)
    opening = "\n".join(map(plain, cover.groups())) + "\n\n" + plain(summary[1])
    ending = "\n\nReferences\n" + plain(references[1])
    excerpt = opening
    # Preserve complete table rows under the per-source byte limit.
    for name in tables:
        for line in table(source, name):
            if len((excerpt + "\n" + line + ending).encode()) > 2048:
                return excerpt + ending
            excerpt += "\n" + line
    return excerpt + ending


def samples(texts):
    line, text = texts["14"], texts["29"]
    row = next(item for item in line.splitlines() if item.startswith("| WJ |"))
    other_header = text.split("\n\n", 1)[0]
    copied = other_header + "\n\n" + row + "\n\nReferences" + text.split("\n\nReferences", 1)[1]
    unnumbered = line.replace("Annex #14", "Annex #", 1)
    for language, queries in QUESTIONS.items():
        joiner, arrow, reference, current, wrap = queries
        for category, pair, question, expected in (
            ("uax-table-class", (line, text), joiner, "UAX #14"),
            ("uax-table-symbol", (line, text), arrow, "UAX #29"),
            ("uax-reference-only", (line, text), reference, None),
            ("uax-shared-table", (line, copied), joiner, None),
            ("uax-missing-number", (unnumbered, text), joiner, None),
            ("uax-scope", (line, text), current, "UAX #29"),
            ("uax-paraphrase", (line, text), wrap, "UAX #14"),
        ):
            sources = revisions("unicode-annex", pair)
            yield question_case(category, language, "unicode-annex", sources, question, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--existing-source-dir", type=Path)
    parser.add_argument("--language", choices=QUESTIONS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    excerpts = args.source_dir / "unicode-excerpts.json"
    if args.prepare:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        texts = {str(number): prepare_annex(number, args.source_dir, args.fetch) for number in ANNEXES}
        excerpts.write_text(json.dumps(texts, ensure_ascii=False))
    else:
        from test_context_passages import evaluate, evaluate_gateway

        cases = list(samples(json.loads(excerpts.read_text())))
        if args.existing_source_dir:
            sources = json.loads((args.existing_source_dir / "native-public-excerpts.json").read_text())
            cases = [*extended_cases(), *background_cases(), *native_cases(sources),
                     *ambiguity_cases(sources), *cases]
        if args.language:
            cases = [case for case in cases if case[1]["language"] == args.language]
        if args.gateway:
            results = evaluate_gateway(
                args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases, warmups=0
            )
        else:
            results = evaluate(reverse=args.reverse, samples=cases)
        print(json.dumps(results, ensure_ascii=False))
