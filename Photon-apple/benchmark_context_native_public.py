"""Compare genuine numbered RFC and NIST AI publication excerpts in three languages."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_exact import question_case, revisions, rfc_source

NIST_PDFS = {
    "100-1": ("7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1", 5, 3),
    "600-1": ("6e73620ab6b64e90ef2c04bf0e0d6246185a2f4b1b13cab0df494496cff89b6a", 9, 5),
}

QUESTIONS = {
    "en": (
        "Which identifier describes the `payload of messages`?",
        "Which code describes a `stateless application-level protocol`?",
        "Give me the current identifier.",
        "Which publication identifier calls AI systems `socio-technical`?",
        "Which publication identifier defines `Confabulation`?",
        "What is the original identifier?",
        "What publication number is on the document defining `Confabulation`?",
        "Which publication identifier discusses `core protocol elements`?",
        "Which publication number discusses `socio-technical` systems?",
        "Which publication identifier explains why a generator can confidently make things up?",
        "Which publication identifier explains the two schemes used in web links?",
    ),
    "ja": (
        "`payload of messages` を説明している文書の識別番号は何ですか？",
        "`stateless application-level protocol` を説明している文書の識別番号は何ですか？",
        "現行版の番号を転記してください。",
        "AIシステムを `socio-technical` と説明する刊行物の識別番号は何ですか？",
        "`Confabulation` を定義している刊行物の識別番号は何ですか？",
        "最初の版の識別番号を教えてください。",
        "`Confabulation` の定義がある刊行物の識別番号を教えてください。",
        "`core protocol elements` を扱う刊行物の識別番号は何ですか？",
        "`socio-technical` なシステムを扱う刊行物の識別番号は何ですか？",
        "もっともらしい作り話を生成する現象を説明する刊行物の識別番号は何ですか？",
        "ウェブアドレスに使われる二つの方式を説明する刊行物の識別番号は何ですか？",
    ),
    "zh": (
        "解释 `payload of messages` 的文档编号是多少？",
        "解释 `stateless application-level protocol` 的文档编号是多少？",
        "请抄录现行版本的编号。",
        "将 AI 系统描述为 `socio-technical` 的出版物编号是多少？",
        "定义 `Confabulation` 的出版物编号是多少？",
        "第一版的记录编号是多少？",
        "请告诉我定义 `Confabulation` 的出版物编号。",
        "讨论 `core protocol elements` 的出版物编号是多少？",
        "讨论 `socio-technical` 系统的出版物编号是多少？",
        "解释模型一本正经地编造答案这种现象的出版物编号是多少？",
        "说明网页链接使用的两种方案的出版物编号是多少？",
    ),
}


def nist_source(number, directory, fetch):
    from pypdf import PdfReader

    filename = f"nist-{number}.pdf"
    path = directory / filename
    if fetch and not path.exists():
        url = f"https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.{number}.pdf"
        with urlopen(url, timeout=25) as response:
            path.write_bytes(response.read(8_000_000))
    digest, section, cover_lines = NIST_PDFS[number]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {filename}")
    pdf = PdfReader(path)
    cover = [line.strip() for line in pdf.pages[0].extract_text().splitlines() if line.strip()]
    body = pdf.pages[section].extract_text().strip()
    body = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", body)
    body = " ".join(body.split())
    # Retain opening cover lines and complete sentences from the selected
    # published section. Keep the request within the 2,048-byte input budget.
    excerpt = "\n".join(cover[:cover_lines]) + "\n\n"
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z“])", body):
        if len((excerpt + sentence).encode()) > 2048:
            break
        excerpt += sentence + "\n"
    return excerpt.rstrip()


def normalize_rfc(text):
    header, body = text.lstrip("\ufeff \n").split("\n\n", maxsplit=1)
    blocks = []
    for paragraph in re.split(r"\n[ \t]*\n", body.strip()):
        reflowed = re.sub(r"-[ \t]*\n[ \t]*", "-", paragraph)
        blocks.append(" ".join(reflowed.split()))
    return "\n\n".join((header, *blocks))


def prepare_sources(directory, fetch):
    return {
        **{str(number): normalize_rfc(rfc_source(number, directory, fetch)) for number in (7231, 9110)},
        **{f"NIST AI {number}": nist_source(number, directory, fetch) for number in NIST_PDFS},
    }


def samples(texts):
    rfc = (texts["7231"], texts["9110"])
    risk = (texts["NIST AI 100-1"], texts["NIST AI 600-1"])
    missing = "\n".join(line for line in risk[1].splitlines() if line != "NIST AI 600-1")
    pairs = (
        ("rfc-distinct", rfc, "7231"),
        ("rfc-shared", rfc, None),
        ("rfc-scoped", rfc, "9110"),
        ("nist-framework", risk, "NIST AI 100-1"),
        ("nist-profile", risk, "NIST AI 600-1"),
        ("nist-scoped", risk, "NIST AI 100-1"),
        ("nist-missing-id", (risk[0], missing), None),
        ("mixed-rfc", (risk[1], rfc[1]), "9110"),
        ("mixed-nist", (rfc[0], risk[0]), "NIST AI 100-1"),
        ("nist-paraphrase", risk, "NIST AI 600-1"),
        ("mixed-paraphrase", (risk[1], rfc[1]), "9110"),
    )
    for language, questions in QUESTIONS.items():
        for index, ((category, pair, expected), question) in enumerate(zip(pairs, questions, strict=True)):
            sources = revisions("publication", pair)
            yield question_case(category, language, "publication",
                                sources[::-1] if index % 2 else sources, question, expected)


def ambiguity_cases(texts):
    """Use held-out arrangements for shared, unnumbered and late evidence."""
    framework = texts["NIST AI 100-1"]
    profile = texts["NIST AI 600-1"]
    rfc = texts["9110"]
    definition = next(line for line in profile.splitlines() if line.startswith("Confabulation “"))
    rfc_body = re.search(r"In this definition are [^.]+\.", rfc)[0]
    profile_opening = profile.split("\n\n", 1)[0]
    framework_opening = framework.split("\n\n", 1)[0]
    without_number = "\n".join(line for line in profile.splitlines() if line != "NIST AI 600-1")
    late_rfc = rfc.replace(rfc_body, "").rstrip() + "\n\n1.  Introduction\n\n" + rfc_body
    for language, questions in QUESTIONS.items():
        fabrication, links = questions[-2:]
        variants = (
            ("publication-shared-definition", (profile, framework_opening + "\n\n" + definition), fabrication, None),
            ("publication-shared-schemes", (profile_opening + "\n\n" + rfc_body, rfc), links, None),
            ("publication-unnumbered-definition", (framework, without_number), fabrication, None),
            ("publication-late-section", (profile, late_rfc), links, "9110"),
        )
        for category, pair, question, expected in variants:
            sources = revisions("publication", pair)
            yield question_case(category, language, "publication", sources, question, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--include-screening", action="store_true")
    parser.add_argument("--ambiguity-controls", action="store_true")
    parser.add_argument("--language", choices=QUESTIONS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    excerpts = args.source_dir / "native-public-excerpts.json"
    if args.prepare:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        excerpts.write_text(json.dumps(prepare_sources(args.source_dir, args.fetch), ensure_ascii=False))
    else:
        from test_context_passages import evaluate, evaluate_gateway

        texts = json.loads(excerpts.read_text())
        cases = list(samples(texts))
        if args.include_screening:
            from benchmark_context_screening import background_cases, extended_cases

            cases = [*extended_cases(), *background_cases(), *cases]
        if args.ambiguity_controls:
            cases.extend(ambiguity_cases(texts))
        if args.language:
            cases = [case for case in cases if case[1]["language"] == args.language]
        if args.gateway:
            report = evaluate_gateway(
                args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases, warmups=0
            )
        else:
            report = evaluate(reverse=args.reverse, samples=cases)
        print(json.dumps(report, ensure_ascii=False))
