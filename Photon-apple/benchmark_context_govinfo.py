"""Compare explicit revision lookup on Federal Register originals and corrections."""

import argparse
import hashlib
import html
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns
import tracemalloc
from urllib.request import urlopen

from context_photon import UNAVAILABLE, Engine, prepare

PUBLICATIONS = {
    "2024-12864": ("06-24", "b2654c043275994acc3ad31821f58c865721b43091f664e932436d52c0330c43",
                   ("RIN ", "DATES:")),
    "2024-16240": ("07-29", "aded6b43a4bf240ce55289462e15af1f79a89caac25ae65305c8a68b7e5f4445",
                   ("RIN ", "DATES:", "In final rule FR Doc. 2024-12864")),
    "2024-28072": ("12-05", "a22c4bd0f261cef91098c3cf6b394d6700a3c8f7582fbc6b990c5193cd181811",
                   ("RIN ", "DATES:", "$2,967")),
    "2024-31238": ("12-30", "cec2087898cf2b21c43c27db3b0c8b089d60b029446c63748e9fe85659943da5",
                   ("RIN ", "DATES:", "2024-28072, appearing")),
}
PAIRS = (("2024-12864", "2024-16240"), ("2024-28072", "2024-31238"))
QUESTIONS = {
    "en": ("What is the original document identifier?", "Give me the current document identifier.",
           "Give me both the original and current document identifiers."),
    "ja": ("最初の版の文書識別番号を教えてください。", "現行版の文書識別番号を教えてください。",
           "最初の版と現行版の識別番号を両方教えてください。"),
    "zh": ("请抄录初版的文档编号。", "现行版的文档编号是多少？", "请同时列出初版和现行版的文档编号。"),
}
MAX_DOWNLOAD = 3_000_000
DOC_LINE = re.compile(r"^\[FR Doc No: .+\]$", re.MULTILINE)


def metadata(number):
    date, digest, _ = PUBLICATIONS[number]
    return {"url": f"https://www.govinfo.gov/content/pkg/FR-2024-{date}/html/{number}.htm",
            "preTextSha256": digest}


def excerpts(directory, fetch):
    texts = {}
    for number, (_, digest, markers) in PUBLICATIONS.items():
        path = directory / (number + ".htm")
        if fetch and not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with urlopen(metadata(number)["url"], timeout=25) as response:
                raw = response.read(MAX_DOWNLOAD + 1)
            if len(raw) > MAX_DOWNLOAD:
                raise ValueError(f"GovInfo response is too large for {number}")
        else:
            raw = path.read_bytes()
        source = raw.decode("utf-8", errors="replace")
        markup = re.search(r"<pre>(.*?)</pre>", source, re.DOTALL)
        if markup is None:
            raise ValueError(f"Missing GovInfo text block for {number}")
        plain = html.unescape(re.sub(r"</?(?:a|span)\b[^>]*>", "", markup[1])).replace("\0", "")
        if hashlib.sha256(plain.encode()).hexdigest() != digest:
            raise ValueError(f"Unexpected GovInfo text digest for {number}")
        if fetch and not path.exists():
            path.write_bytes(raw)
        header, *paragraphs = re.split(r"\n[ \t]*\n+", plain.strip())
        body = [next(paragraph for paragraph in paragraphs if marker in paragraph).strip() for marker in markers]
        texts[number] = "\n\n".join((header, *body))
    return texts


def cases(texts):
    for language, (original, current, both) in QUESTIONS.items():
        unknown = UNAVAILABLE[language]
        for first, last in PAIRS:
            earlier, later = texts[first], texts[last]
            opening, _, body = later.partition("\n\n")
            cases_for_pair = (
                ("original", original, earlier, later, first),
                ("correction", current, earlier, later, last),
                ("missing-number", current, earlier, DOC_LINE.sub("", opening) + "\n\n" + body, unknown),
                ("conflicting-numbers", current, earlier, opening + f"\n[FR Doc No: {first}]\n\n" + body, unknown),
                ("malformed-number", current, earlier, opening.replace(last, last + "-1") + "\n\n" + body, unknown),
                ("body-number-only", current, earlier,
                 DOC_LINE.sub("", opening) + f"\n\n{body}\n\n[FR Doc No: {last}]", unknown),
                ("cover-only", current, earlier, opening.splitlines()[0], unknown),
                ("missing-publisher", current, earlier,
                 "\n".join(line for line in opening.splitlines() if "Publishing Office" not in line), unknown),
                ("line-endings", current, earlier, "\ufeff" + later.replace("\n", "\r\n"), last),
                ("ambiguous-scope", both, earlier, later, unknown),
            )
            for index, (category, question, left, right, expected) in enumerate(cases_for_pair):
                sources = [
                    {"record": first, "revision": 4, "text": left},
                    {"record": first, "revision": 19, "text": right},
                ]
                if index % 2:
                    sources.reverse()
                yield category, {"record": first, "question": question, "sources": sources,
                                 "language": language}, expected


def measure(samples):
    engine = Engine()

    def answer(case):
        request = prepare(json.dumps(case, ensure_ascii=False))
        return engine.answer(request, engine.encoder.sections(request), guarded=True)

    # Warm the existing worker path once. Source reuse is off for every call.
    answer(samples[0][1])
    rows = []
    for category, case, expected in samples:
        times = []
        for _ in range(9):
            started = perf_counter_ns()
            result = answer(case)
            times.append((perf_counter_ns() - started) / 1e6)
        tracemalloc.start()
        try:
            answer(case)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        rows.append({"category": category, "language": case["language"], "record": case["record"],
                     "expected": expected, "answer": result, "medianMs": median(times),
                     "pythonPeakBytes": peak})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.baseline_gateway and not args.gateway:
        parser.error("--baseline-gateway requires --gateway")
    texts = excerpts(args.directory, args.fetch)
    samples = list(cases(texts))
    result = {"sources": {number: metadata(number) for number in texts}, "cases": measure(samples)}
    if args.gateway:
        from test_context_passages import evaluate_gateway

        result["authenticatedHttp"] = [
            evaluate_gateway(args.gateway, baseline=args.baseline_gateway, samples=samples, reverse=reverse)
            for reverse in (False, True)
        ]
    print(json.dumps(result, ensure_ascii=False, indent=2))
