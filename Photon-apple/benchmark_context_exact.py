"""Compare exact field names, authentic RFC metadata and the frozen readout."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from benchmark_context_public import cases as software_cases, read_pages
from benchmark_context_semantic import accessibility_cases


RFC_SHA256 = {
    4646: "24d7619d08e78959e763558b523d04ad4b5fb275a415992db6dd305129d72384",
    5646: "5d9515f053163c80e7294a84d18217dc83471acc7caa9773da2ac40deeec8228",
    7231: "a83d026937f6f7929a0e53f8a9bfec4104285f0f89d6dbabd3927c4208a715b2",
    9110: "21c1cdce6ab0e5509b04d84a28000836c7a087cf786efe6f04877ebfff47232a",
}
UNKNOWN = {"en": "Unknown", "ja": "不明", "zh": "未知"}
NATIVE_QUESTIONS = {
    "en": (
        "What is the original code?",
        "Give me the current identifier.",
        "Which identifier uses the exact field name `STD`?",
        "Which code uses the exact field name `BCP`?",
    ),
    "ja": (
        "最初の版の識別番号を教えてください。",
        "現行版の番号を転記してください。",
        "フィールド名 `STD` と表記した版の識別番号は何ですか？",
        "`BCP` というフィールド名を使う版の番号を教えてください。",
    ),
    "zh": (
        "第一版的记录编号是多少？",
        "请抄录现行版本的编号。",
        "字段名拼写为 `STD` 的文档编号是多少？",
        "使用字段名 `BCP` 的版本编号是多少？",
    ),
}
EXACT_QUESTIONS = {
    "en": (
        "Which identifier uses the exact field name `DataSync`?",
        "Which identifier uses the exact field name `DATASYNC`?",
        "Which identifier describes the equivalent meaning of logging and data synchronization?",
    ),
    "ja": (
        "フィールド名を `DataSync` と表記する版は何番ですか？",
        "フィールド名を `DATASYNC` と表記する版は何番ですか？",
        "ロギングとデータの同期という同じ意味の説明は何番ですか？",
    ),
    "zh": (
        "字段名拼写为 `DataSync` 的记录编号是多少？",
        "字段名拼写为 `DATASYNC` 的记录编号是多少？",
        "表达日志记录和数据同步这一含义的记录编号是多少？",
    ),
}
PROBE = {
    "en": (
        "Which code belongs to the paperwork that came with the parcel?",
        "What number goes in the handheld so the package pops onto it?",
        "Which identifier should I write on the team memo?",
    ),
    "ja": (
        "荷物に同封されてきた紙に載っていたのは何番ですか？",
        "荷物を手持ち端末に出すときに打つのは何番ですか？",
        "班のメモに書く識別番号は何番ですか？",
    ),
    "zh": (
        "随包裹一起送来的那张纸上填的是什么号？",
        "想在手持机上调出这件货，该按哪个号？",
        "请告诉我该在班组便签上记的编号。",
    ),
}
PROBE_SOURCES = {
    "en": ("The carrier gave the clerk a sealed intake slip.", "The item's entry can be found on a scanner."),
    "ja": ("受領した箱の中に受付票が入っていた。", "荷物の登録情報は照会機で表示できる。"),
    "zh": ("经手人把入库回执从外包装里取了下来。", "货品档案可在扫描仪上进行检索。"),
}


def rfc_source(number, directory, fetch):
    path = directory / f"rfc{number}.txt"
    url = f"https://www.rfc-editor.org/rfc/{path.name}"
    if fetch and not path.exists():
        with urlopen(url, timeout=20) as response:
            path.write_bytes(response.read(1_000_000))
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != RFC_SHA256[number]:
        raise ValueError(f"Unexpected digest for {path.name}")
    # Keep the original metadata block and abstract. The excerpt ends at a
    # newline before the normal request's per-source byte limit.
    return body[:1870].decode("utf-8", errors="ignore").rsplit("\n", 1)[0]


def revisions(record, texts):
    return [
        {"record": record, "revision": order, "text": text}
        for order, text in enumerate(texts, 1)
    ]


def question_case(category, language, record, sources, question, expected):
    return category, {
        "language": language, "record": record, "question": question, "sources": sources,
    }, expected or UNKNOWN[language]


def native_cases(directory, fetch):
    texts = {number: rfc_source(number, directory, fetch) for number in RFC_SHA256}
    for lang, questions in NATIVE_QUESTIONS.items():
        for index, (question, expected) in enumerate(zip(questions, ("7231", "9110", "9110", None), strict=True)):
            pair = (7231, 9110) if index != 3 else (4646, 5646)
            sources = revisions("rfc", [texts[number] for number in pair])
            yield question_case("native", lang, "rfc", sources[::-1] if index % 2 else sources, question, expected)


def exact_cases():
    sources = revisions("fields", [
        "DataSync: enabled.\nRecord ID: 0042\n\nLogging and data synchronization are supported.\nRecord ID: 0042",
        "datasync: enabled.\nRecord ID: 7193\n\nLogging and data synchronization are supported.\nRecord ID: 7193",
    ])
    for lang, questions in EXACT_QUESTIONS.items():
        for question, expected in zip(questions, ("0042", None, None), strict=True):
            yield question_case("literal", lang, "fields", sources, question, expected)


def probe_cases():
    for lang, questions in PROBE.items():
        paper, terminal = PROBE_SOURCES[lang]
        for index, (question, expected) in enumerate(zip(questions, ("0042", "7193", None), strict=True)):
            sources = revisions("parcel", [paper + "\nRecord ID: 0042", terminal + "\nRecord ID: 7193"])
            yield question_case("probe", lang, "parcel", sources[::-1] if index % 2 else sources, question, expected)
        sources = revisions("parcel", [paper, terminal + "\nRecord ID: 7193"])
        yield question_case("probe", lang, "parcel", sources, questions[0], None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    parser.add_argument("--probe", choices=("guarded", "learned"))
    args = parser.parse_args()
    if args.fetch:
        args.source_dir.mkdir(parents=True, exist_ok=True)
    if args.probe:
        samples = list(probe_cases())
    else:
        samples = [*software_cases(read_pages(args.source_dir, fetch=args.fetch)),
                   *accessibility_cases(args.source_dir, fetch=args.fetch),
                   *native_cases(args.source_dir, args.fetch), *exact_cases()]
    from test_context_passages import evaluate, evaluate_gateway
    if args.gateway:
        if args.probe == "learned":
            parser.error("The unguarded readout is evaluated in-process only")
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=samples)
    else:
        report = evaluate(reverse=args.reverse, allocations=args.allocations, samples=samples,
                          learned_only=args.probe == "learned")
    print(json.dumps(report, ensure_ascii=False))
