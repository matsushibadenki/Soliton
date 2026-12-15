"""Evaluate complex tables and note references in NLM's published JATS examples."""
import argparse
import hashlib
from html import escape, unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_exact import question_case, revisions
from benchmark_context_federal import CompactTable, samples as federal_cases
from benchmark_context_native_public import ambiguity_cases, samples as native_cases
from benchmark_context_screening import background_cases, extended_cases
from benchmark_context_unicode import samples as unicode_cases

SOURCES = {
    "JATS 1.3d1": (
        "jats13d1.html", "https://jats.nlm.nih.gov/articleauthoring/tag-library/1.3d1/chapter/tag-tables.html",
        "77fe1b01f32542e3aed415877957815987b889884049e4540a6d803ef95b7a7d",
    ),
    "JATS 1.4": (
        "jats14.html", "https://jats.nlm.nih.gov/publishing/tag-library/1.4/element/table-wrap-foot.html",
        "b3dff4a3b99f0aaa71e9ce35eb5b2f0c059578e30babef1f763f5a8134f3cbaa",
    ),
}
QUESTIONS = {
    "en": (
        "Which publication identifier lists `Preschool | Teachers | 1974-75 | Public | 2,986`?",
        "Which publication identifier lists `Red | Price | $5.25`?",
        "Which publication identifier links `Institutional care | Day hospital | 151/597` to `Data not available for 1 trial` in a footnote?",
        "Which publication identifier lists `Primary | Teachers | 1974-75 | Public | 2,986`?",
        "Which publication identifier links `Institutional care | Control | 159/584` to `Data not available for 1 trial` in a footnote?",
        "Give me the current identifier.",
    ),
    "ja": (
        "`Preschool | Teachers | 1974-75 | Public | 2,986` が載る刊行物の識別番号は何ですか？",
        "`Red | Price | $5.25` が載る刊行物の識別番号は何ですか？",
        "`Institutional care | Day hospital | 151/597` の脚注に `Data not available for 1 trial` とある刊行物の識別番号は何ですか？",
        "`Primary | Teachers | 1974-75 | Public | 2,986` が載る刊行物の識別番号は何ですか？",
        "`Institutional care | Control | 159/584` の脚注に `Data not available for 1 trial` とある刊行物の識別番号は何ですか？",
        "現行版の識別番号を転記してください。",
    ),
    "zh": (
        "列出 `Preschool | Teachers | 1974-75 | Public | 2,986` 的出版物编号是多少？",
        "列出 `Red | Price | $5.25` 的出版物编号是多少？",
        "把 `Institutional care | Day hospital | 151/597` 与脚注中的 `Data not available for 1 trial` 关联起来的出版物编号是多少？",
        "列出 `Primary | Teachers | 1974-75 | Public | 2,986` 的出版物编号是多少？",
        "把 `Institutional care | Control | 159/584` 与脚注中的 `Data not available for 1 trial` 关联起来的出版物编号是多少？",
        "请抄录现行版本的编号。",
    ),
}


class CompactJats(CompactTable):
    TAGS = CompactTable.TAGS | {"fn", "xref"}

    def handle_starttag(self, tag, attrs):
        if tag in ("fn", "xref"):
            allowed = {"id"} if tag == "fn" else {"ref-type", "rid"}
            kept = "".join(f' {k}="{escape(v, quote=True)}"' for k, v in attrs if k in allowed and v is not None)
            self.parts.append(f"<{tag}{kept}>")
        else:
            super().handle_starttag(tag, attrs)


def example(source, marker):
    markup = next(span for span in re.findall(r"<pre(?:\s[^>]*)?>(.*?)</pre>", source, re.S) if marker in span)
    return unescape(re.sub(r"<[^>]+>", "", markup))


def compact(fragment):
    parser = CompactJats()
    parser.feed(fragment)
    return re.sub(r">\s+<", "><", " ".join("".join(parser.parts).split()))


def prepare_source(code, directory, fetch):
    filename, url, digest = SOURCES[code]
    path = directory / filename
    if fetch and not path.exists():
        with urlopen(url, timeout=25) as response:
            path.write_bytes(response.read(2_000_000))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {filename}")
    source = data.decode("utf-8")
    header = re.search(r'<h[12] class="headname">(.*?)</h[12]>', source, re.S)[1]
    title = " ".join(re.sub(r"<[^>]+>", " ", header).split())
    if code == "JATS 1.3d1":
        vertical = re.search(r"<table\b[^>]*>.*?</table>", example(source, 'rowspan="3"&gt;Green'), re.S)[0]
        horizontal = example(source, "1974-75")
        # Keep the actual two heading rows and the complete Preschool and Primary groups.
        rows = re.findall(r"<tr>.*?</tr>", horizontal, re.S)[:10]
        fragment = vertical + "<table>" + "".join(rows) + "</table>"
    else:
        notes = example(source, 'rid="TF1-150"')
        fragment = re.search(r"<table\b[^>]*>.*?</table>", notes, re.S)[0]
        fragment += re.search(r"<table-wrap-foot>.*?</table-wrap-foot>", notes, re.S)[0]
    result = title + "\n\n" + compact(fragment)
    if len(result.encode()) > 2048:
        raise ValueError("JATS excerpt exceeds the source limit")
    return result


def samples(texts):
    author, publishing = texts["JATS 1.3d1"], texts["JATS 1.4"]
    shared = author.split("\n\n", 1)[0] + "\n\n" + publishing.split("\n\n", 1)[1]
    missing = publishing.replace("Version 1.4 ", "Version [omitted] ", 1)
    unlinked = publishing.replace(' rid="TF1-150"', "", 1)
    duplicate = publishing + '\n<fn id="TF1-150">Another note.</fn>'
    for language, questions in QUESTIONS.items():
        group, rowspan, footnote, wrong_group, wrong_note, scope = questions
        for category, pair, question, expected in (
            ("jats-colspan-group", (author, publishing), group, "JATS 1.3d1"),
            ("jats-rowspan", (author, publishing), rowspan, "JATS 1.3d1"),
            ("jats-linked-footnote", (author, publishing), footnote, "JATS 1.4"),
            ("jats-wrong-group", (author, publishing), wrong_group, None),
            ("jats-wrong-footnote-cell", (author, publishing), wrong_note, None),
            ("jats-unlinked-footnote", (author, unlinked), footnote, None),
            ("jats-duplicate-id", (author, duplicate), footnote, None),
            ("jats-missing-number", (author, missing), footnote, None),
            ("jats-shared-footnote", (shared, publishing), footnote, None),
            ("jats-scoped", (author, publishing), scope, "JATS 1.4"),
        ):
            record = "jats-library"
            yield question_case(category, language, record, revisions(record, pair), question, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--native-source-dir", type=Path)
    parser.add_argument("--unicode-source-dir", type=Path)
    parser.add_argument("--federal-source-dir", type=Path)
    parser.add_argument("--language", choices=QUESTIONS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    excerpts = args.source_dir / "jats-excerpts.json"
    if args.prepare:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        excerpts.write_text(json.dumps({code: prepare_source(code, args.source_dir, args.fetch)
                                        for code in SOURCES}, ensure_ascii=False))
    else:
        from test_context_passages import evaluate, evaluate_gateway

        cases = []
        if args.native_source_dir:
            native = json.loads((args.native_source_dir / "native-public-excerpts.json").read_text())
            cases.extend((*extended_cases(), *background_cases(), *native_cases(native), *ambiguity_cases(native)))
        if args.unicode_source_dir:
            cases.extend(unicode_cases(json.loads((args.unicode_source_dir / "unicode-excerpts.json").read_text())))
        if args.federal_source_dir:
            cases.extend(federal_cases(json.loads((args.federal_source_dir / "federal-excerpts.json").read_text())))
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
