"""Qualify a grounded fallback on development records and held-out SI excerpts."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from benchmark_context_exact import probe_cases, question_case, revisions


BIPM = {
    8: (
        "https://www.bipm.org/documents/20126/41483022/si_brochure_8.pdf/632d85cd-cd9f-cfae-21d2-9ffcfc2bb198?version=1.6",
        "68eb39b47ee611f7b1810a0b45fae39680dcf12a2233ec7365b8bafdbceacd68",
    ),
    9: (
        "https://www.bipm.org/documents/20126/41483022/SI-Brochure-9-EN.pdf/2d2b50bf-f2b4-9661-f402-5f9d66e4b507?version=6.2",
        "3e173651f14e89e8ec488298b0b29b1871c324fe137600163d3f5c1a2e385692",
    ),
}
# PDF pages and boundaries are fixed before calibration. No SI vocabulary is
# added to the production recognizer for this evaluation.
EXCERPTS = {
    8: (
        (118, "The international prototype of the kilogram, an artefact", "when it sanctioned"),
        (120, "The kelvin, unit of thermodynamic temperature", "It follows that"),
    ),
    9: (
        (17, "The kilogram, symbol kg, is the SI unit of mass.", "This definition implies"),
        (19, "The kelvin, symbol K, is the SI unit of thermodynamic temperature.", "This definition implies"),
    ),
}
SI_QUESTIONS = {
    "en": (
        "Which code applies to the passage built around “platinum-iridium”?",
        "Which reference uses “Planck” as the measurement basis?",
        "Which number is associated with “triple point of water”?",
        "Which identifier is attached to “Boltzmann”?",
        "Which code is attached to a description of “kilogram”?",
        "Which identifier is associated with “Avogadro”?",
        "Which reference combines “Planck” and “triple point of water”?",
    ),
    "ja": (
        "「platinum-iridium」を基準とする資料は何番ですか？",
        "「Planck」を基準に使う説明の番号は何番ですか？",
        "「triple point of water」に基づく資料の識別番号を教えてください。",
        "温度の説明で「Boltzmann」が出てくる記録は何番ですか？",
        "「kilogram」を扱った資料の識別番号は何番ですか？",
        "「Avogadro」が出てくる記録の番号を教えてください。",
        "「Planck」と「triple point of water」の両記述が揃う資料は何番ですか？",
    ),
    "zh": (
        "以“platinum-iridium”为依据的这段记录，编号是多少？",
        "把“Planck”作为依据的那份记录，编号是多少？",
        "涉及“triple point of water”的定义，识别编号是多少？",
        "引用“Boltzmann”来说明温度的记录编号是多少？",
        "介绍“kilogram”的资料编号是多少？",
        "提到“Avogadro”的资料编号是多少？",
        "同时写有“Planck”和“triple point of water”的记录编号是多少？",
    ),
}
DEV = {
    "en": (
        ("Which code goes with “Amber-vane”?", "4052"),
        ("Which identifier goes with PX-31?", "7319"),
        ("Which code goes with “overflow conduit”?", None),
        ("Which identifier describes “sand screen”?", None),
        ("Which identifier goes with “spillway gate”?", None),
        ("Which number goes with “filter housing”?", None),
    ),
    "ja": (
        ("「Amber-vane」を扱った点検の番号は何番ですか？", "4052"),
        ("PX-31 を扱った記録の識別番号は何番ですか？", "7319"),
        ("「overflow conduit」の報告は何番ですか？", None),
        ("「sand screen」の記録は何番ですか？", None),
        ("「spillway gate」の識別番号は何番ですか？", None),
        ("「filter housing」の報告の番号は何番ですか？", None),
    ),
    "zh": (
        ("提及“Amber-vane”的检查记录编号是多少？", "4052"),
        ("涉及 PX-31 的维护资料，记录编号是多少？", "7319"),
        ("含有“overflow conduit”的档案编号是多少？", None),
        ("出现“sand screen”的报告编号是多少？", None),
        ("写到“spillway gate”的记录编号是多少？", None),
        ("提到“filter housing”的报告编号是多少？", None),
    ),
}
DEV_TEXTS = (
    ("The Amber-vane was installed beside the retaining wall.\nRecord ID: 4052",
     "A staging bench held calibration tools.\nRecord ID: 7319"),
    ("The inlet assembly was examined.\nRecord ID: 4052",
     "Routine service on PX-31 included adjustment of axial travel.\nRecord ID: 7319"),
    ("The overflow conduit was examined.\nRecord ID: 4052",
     "An overflow conduit was examined during follow-up.\nRecord ID: 7319"),
    ("A sand screen was logged in a workshop notebook.",
     "A hinge was lubricated.\nRecord ID: 7319"),
    ("The proposed spillway gate has been withdrawn.\nRecord ID: 4052",
     "A pressure register was measured.\nRecord ID: 7319"),
    ("The filter housing was examined.\nRecord ID: 4052\n\nThe filter housing was recorded again.\nRecord ID: 6691",
     "A pressure register was measured.\nRecord ID: 7319"),
)


def prepare_si(folder):
    from importlib import import_module
    fitz = import_module("fitz")
    folder.mkdir(parents=True, exist_ok=True)
    extracted = {}
    for edition, (url, digest) in BIPM.items():
        path = folder / f"si-{edition}.pdf"
        if not path.exists():
            with urlopen(url, timeout=30) as response:
                path.write_bytes(response.read(10_000_000))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {path.name}")
        pieces = []
        with fitz.open(path) as document:
            for page, start, end in EXCERPTS[edition]:
                text = " ".join(document[page - 1].get_text().split())
                begin = text.index(start)
                proof = text[begin:text.index(end, begin)].strip().rstrip(",;:.") + "."
                pieces.append(f"{proof}\nRecord ID: {edition:04d}")
        extracted[str(edition)] = "\n\n".join(pieces)
    (folder / "si-excerpts.json").write_text(json.dumps(extracted, ensure_ascii=False, indent=2) + "\n")


def si_cases(folder):
    excerpts = json.loads((folder / "si-excerpts.json").read_text())
    sources = revisions("si", [excerpts["8"], excerpts["9"]])
    keys = ("0008", "0009", "0008", "0009", None, None, None)
    for lang, prompts in SI_QUESTIONS.items():
        for index, (question, expected) in enumerate(zip(prompts, keys, strict=True)):
            yield question_case("metrology", lang, "si", sources[::-1] if index % 2 else sources, question, expected)


def development_cases():
    for lang, prompts in DEV.items():
        for texts, (question, expected) in zip(DEV_TEXTS, prompts, strict=True):
            yield question_case("development", lang, "service", revisions("service", texts), question, expected)


def diagnose(samples):
    from context_passages import evidence_anchors, grounded_evidence
    from context_photon import Engine, FIELD, prepare
    engine = Engine()
    output = []
    for _, case, expected in samples:
        question, entries, language = prepare(json.dumps(case, ensure_ascii=False))
        evidence = grounded_evidence(evidence_anchors(question), entries, FIELD)
        output.append({
            "language": language, "question": question, "expected": expected,
            "candidate": evidence.code if evidence else None,
            "margin": engine.evidence_margin(question, evidence, language) if evidence else None,
        })
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--cohort", choices=("metrology", "development", "previous"), default="metrology")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare_si(args.source_dir)
    else:
        if args.cohort == "metrology":
            samples = list(si_cases(args.source_dir))
        elif args.cohort == "development":
            samples = list(development_cases())
        else:
            samples = list(probe_cases())
        if args.diagnose:
            report = diagnose(samples)
        else:
            from test_context_passages import evaluate, evaluate_gateway
            if args.gateway:
                report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=samples)
            else:
                report = evaluate(reverse=args.reverse, allocations=args.allocations, samples=samples)
        print(json.dumps(report, ensure_ascii=False))
