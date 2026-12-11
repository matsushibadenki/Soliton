"""Measure public-document revision retrieval across software and accessibility."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from benchmark_context_public import cases as software_cases, read_pages


PAGES = {
    ("en", 20): ("https://www.w3.org/TR/2008/REC-WCAG20-20081211/",
                 "3a438f1a4aa7b6a0848ce9dcd8cc0388577b6109c3bace7c68bd44df159d19c3"),
    ("en", 21): ("https://www.w3.org/TR/2018/REC-WCAG21-20180605/",
                 "a8793e95937866bacd03d9b421e4e889bc7811b84d0ddec6ed8c790f8e7f67dd"),
    ("ja", 20): ("https://waic.jp/translations/WCAG20/",
                 "916280c3b923812e77bf129a21d6134c833994e2e6fc092e65171ec7b3c497a8"),
    ("ja", 21): ("https://waic.jp/translations/WCAG21/",
                 "143f5f086f6ff2c5cecaa7df922c42bcf69f34d57d6b00f4196f975367376810"),
    ("zh", 20): ("https://www.w3.org/Translations/WCAG20-zh/",
                 "0263605288624f3b849ede91cdb5d535ca11ec90c656e7161d0fab77b8a1635f"),
    ("zh", 21): ("https://www.w3.org/Translations/WCAG21-zh/",
                 "266100215c647e3f1e793bbf875eb6986166410aa577a48bae1f29604a6baa29"),
}
QUESTIONS = {
    "en": (
        ("Which ID covers keeping the page usable when the phone is held upright or sideways?", 21),
        ("Which identifier covers a one-finger alternative to a move that takes several fingers?", 21),
        ("What number describes how to undo an action after you lift your finger?", 21),
        ("Which code explains operating the page with a keyboard?", None),
        ("Which reference specifies an automatic translation of recorded speech?", None),
    ),
    "ja": (
        ("スマホを縦に持っても横に寝かせても画面を操作できる要件は何番ですか？", 21),
        ("複数本の指を使う動きを指一本でもできるようにする決まりは何番ですか？", 21),
        ("指を離したあとで操作を取り消せるという説明は何番ですか？", 21),
        ("キーボードでページを操作するための要件は何番ですか？", None),
        ("録音された発話を自動翻訳する要件は何番ですか？", None),
    ),
    "zh": (
        ("手机竖着或横着拿都能操作页面的条款，应该填哪个编号？", 21),
        ("要用几根手指的手势也能改为一根手指完成，记录编号是多少？", 21),
        ("手指松开之后还可以撤销这个动作，条款编号是多少？", 21),
        ("介绍键盘操作网页功能的条款编号是多少？", None),
        ("哪条规定要求自动翻译录制的讲话？请报编号。", None),
    ),
}
# Noncontiguous criteria are clipped at an excerpt boundary and carry version
# labels for the experimental engine's four-digit identifier contract.
SECTIONS = {
    20: ("keyboard-operation-keyboard-operable", "content-structure-separation-sequence",
         "content-structure-separation-programmatic", "visual-audio-contrast-without-color"),
    21: ("keyboard", "orientation", "pointer-gestures", "pointer-cancellation"),
}
SENTENCE = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+(?=[A-Z])")


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.tag = None
        self.parts = []
        self.sc_heading = False

    def handle_starttag(self, tag, attrs):
        if tag == "strong" and dict(attrs).get("class") == "sc-handle":
            self.sc_heading = True
        if self.tag is None and tag in ("p", "dd"):
            self.tag = tag
            self.parts = []

    def handle_endtag(self, tag):
        if tag == "strong":
            self.sc_heading = False
        if tag == self.tag:
            text = " ".join("".join(self.parts).split())
            if len(text) >= 20:
                self.blocks.append(text)
            self.tag = None

    def handle_data(self, data):
        if self.tag and not self.sc_heading:
            self.parts.append(data)


def wcag_passage(source, version):
    parts = []
    for identifier in SECTIONS[version]:
        marker = re.search(rf'\bid=["\']{identifier}["\']', source)
        fragment = source[marker.end():]
        if version == 20:
            start = fragment.index(">") + 1
            end = re.search(r'<div\b[^>]*\bclass=["\']sc["\']|<h[234]\b', fragment[start:])
        else:
            start = re.search(r"</h[234]>", fragment).end()
            end = re.search(r"<h[234]\b", fragment[start:])
        parser = Paragraphs()
        parser.feed(fragment[start:start + end.start()] if end else fragment[start:])
        labels = [f"{line}\nRecord ID: {version:04d}" for block in parser.blocks for line in SENTENCE.split(block)]
        trimmed = []
        used = 0
        for line in labels:
            if line.startswith(("Understanding ", "How to Meet ", "達成方法", "理解", "如何满足")):
                continue
            size = len(line.encode()) + 2
            if used + size <= 500:
                trimmed.append(line)
                used += size
        parts.extend(trimmed)
    return "\n\n".join(parts)


def accessibility_cases(directory, fetch=False):
    unknown = {"en": "Unknown", "ja": "不明", "zh": "未知"}
    for lang, prompts in QUESTIONS.items():
        sources = []
        for version in SECTIONS:
            url, expected_hash = PAGES[lang, version]
            path = directory / f"wcag-{lang}-{version}.html"
            if fetch and not path.exists():
                with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as response:
                    path.write_bytes(response.read(2_500_000))
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected_hash:
                raise ValueError(f"Unexpected source digest for {path.name}")
            text = wcag_passage(data.decode(), version)
            if not 500 <= len(text.encode()) <= 2048:
                raise ValueError(f"Unexpected excerpt length for {path.name}")
            sources.append({"record": "wcag", "revision": version, "text": text})
        for index, (question, version) in enumerate(prompts):
            yield "wcag", {
                "record": "wcag", "language": lang, "question": question,
                "sources": sources[::-1] if index % 2 else sources,
            }, f"{version:04d}" if version else unknown[lang]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.fetch:
        args.source_dir.mkdir(parents=True, exist_ok=True)
    samples = [*software_cases(read_pages(args.source_dir, fetch=args.fetch)),
               *accessibility_cases(args.source_dir, fetch=args.fetch)]
    from test_context_passages import evaluate, evaluate_gateway
    if args.gateway:
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=samples)
    else:
        report = evaluate(reverse=args.reverse, allocations=args.allocations, samples=samples)
    print(json.dumps(report, ensure_ascii=False))
