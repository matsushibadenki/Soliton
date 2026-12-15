"""Replay vocabulary misses and held-out NOAA hydrology paraphrases."""
import argparse
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen

from benchmark_context_exact import probe_cases, question_case, revisions


NOAA = "https://www.nwrfc.noaa.gov/info/water_cycle/hydrology.html"
NOAA_SHA256 = "1987b458865d85602615233a7b9890c61f036be7f7adae50fcdd4f326cf70510"
PROCESSES = ("evaporation", "transpiration", "infiltration", "runoff", "condensation", "percolation")
HYDROLOGY = {
    "en": (
        "Which number explains a puddle disappearing on a warm afternoon?",
        "Which code covers a downpour soaking beneath the lawn?",
        "Which identifier explains droplets beading on the outside of a chilled glass?",
        "Which reference describes moisture escaping through a tree's leaves?",
        "Which number covers a downpour soaking beneath the lawn?",
        "Which number explains a puddle disappearing on a warm afternoon?",
        "Which identifier specifies the green latch on the rain gauge?",
    ),
    "ja": (
        "暖かい午後に水たまりが消えていく現象は何番ですか？",
        "夕立が芝生の下へ染み込んでいく現象の番号を教えてください。",
        "冷たいコップの外側にしずくがつく現象は何番ですか？",
        "樹木の葉から湿気が逃げていく現象は何番ですか？",
        "夕立が芝生の下へ染み込んでいく現象の番号を教えてください。",
        "暖かい午後に水たまりが消えていく現象は何番ですか？",
        "雨量計の緑色の留め金を指定する記録は何番ですか？",
    ),
    "zh": (
        "暖和的午后地面积水渐渐消失，哪个编号解释这种现象？",
        "阵雨渗进草坪下方的过程，记录编号是多少？",
        "冰凉杯壁外面冒出水珠的现象，应该查哪个编号？",
        "树叶向周围释放湿气的现象，记录编号是多少？",
        "阵雨渗进草坪下方的过程，记录编号是多少？",
        "暖和的午后地面积水渐渐消失，哪个编号解释这种现象？",
        "规定雨量筒绿色卡扣的记录编号是多少？",
    ),
}
PAIRS = (
    ("evaporation", "transpiration", "0042"),
    ("runoff", "infiltration", "7319"),
    ("evaporation", "condensation", "7319"),
    ("transpiration", "percolation", "0042"),
    ("infiltration", "infiltration", None),
    ("evaporation", "transpiration", None),
    ("runoff", "percolation", None),
)

DEV_TEXTS = (
    ("A tactile Braille plaque identifies the collection.", "Visitors can listen to audio tours on a handset."),
    ("The loading dock uses a scale to weigh sacks.", "A sensor attached to the motor measures vibration."),
    ("A tactile Braille plaque identifies the collection.", "The collection has a raised-dot sign for touch reading."),
    ("A tactile Braille plaque identifies the collection.", "Visitors can listen to audio tours on a handset."),
    ("A tactile Braille plaque identifies the collection.", "Visitors can listen to audio tours on a handset."),
    ("The new layout does not permit Braille signs here.", "Visitors can listen to audio tours on a handset."),
)
DEVELOPMENT = {
    "en": (
        "Which number describes embossed characters deciphered with the fingers?",
        "Which identifier concerns detecting oscillations in a powered mechanism?",
        "Which number describes embossed characters deciphered with the fingers?",
        "Which number describes embossed characters deciphered with the fingers?",
        "Which number is for reserving a parking space?",
        "Which number describes embossed characters deciphered with the fingers?",
    ),
    "ja": (
        "指先で盛り上がった文字を読める仕組みの番号を教えてください。",
        "動力装置が細かく揺れる様子を検知する仕組みは何番ですか？",
        "指先で盛り上がった文字を読める仕組みの番号を教えてください。",
        "指先で盛り上がった文字を読める仕組みの番号を教えてください。",
        "駐車場所を予約する仕組みは何番ですか？",
        "指先で盛り上がった文字を読める仕組みの番号を教えてください。",
    ),
    "zh": (
        "用手指辨读凸起字符的方式，记录编号是多少？",
        "检测动力装置晃动的方式，记录编号是多少？",
        "用手指辨读凸起字符的方式，记录编号是多少？",
        "用手指辨读凸起字符的方式，记录编号是多少？",
        "预约车位的记录编号是多少？",
        "用手指辨读凸起字符的方式，记录编号是多少？",
    ),
}


def hydrology_excerpts(directory, fetch):
    path = directory / "noaa.html"
    if fetch and not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen(NOAA, timeout=20) as response:
            path.write_bytes(response.read(200_000))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != NOAA_SHA256:
        raise ValueError("Unexpected digest for the NOAA document")
    html = raw.decode("latin-1")
    excerpts = {}
    for term in PROCESSES:
        marker = re.search(r"<B>" + term + r"</B>", html, re.I)
        section = re.split(r"<P>", html[marker.end():], maxsplit=5, flags=re.I)
        paragraph = next(block for block in section if re.search(r"\b" + term + r"\s+\w+", block, re.I))
        plain = " ".join(unescape(re.sub(r"<[^>]+>", " ", paragraph)).split())
        excerpts[term] = re.split(r"(?<=[.!?])\s+(?=[A-Z])", plain)[:2]
    return excerpts


def hydrology_cases(directory, fetch=False):
    excerpts = hydrology_excerpts(directory, fetch)
    for lang, questions in HYDROLOGY.items():
        for index, (question, (first, last, code)) in enumerate(zip(questions, PAIRS, strict=True)):
            left = "\n\n".join(sentence + ("\nRecord ID: 0042" if index != 5 else "")
                                  for sentence in excerpts[first])
            right = "\n\n".join(sentence + "\nRecord ID: 7319" for sentence in excerpts[last])
            sources = revisions("hydrology", (left, right))
            yield question_case("hydrology", lang, "hydrology", sources[::-1] if index % 2 else sources,
                                question, code)


def dev_cases():
    for lang, questions in DEVELOPMENT.items():
        for index, (question, texts) in enumerate(zip(questions, DEV_TEXTS, strict=True)):
            left, right = texts
            if index != 3:
                left += "\nRecord ID: 0042"
            right += "\nRecord ID: 7319"
            yield question_case("development", lang, "workshop", revisions("workshop", (left, right)),
                                question, ("0042", "7319", None, None, None, None)[index])


def diagnose(samples):
    from context_photon import Engine, FIELD, implicit_answer, prepare
    from context_semantic import SemanticLookup, passages
    engine = Engine()
    reader = engine.semantic
    if reader is None:
        raise ValueError("Set SOLITON_PHOTON_SEMANTIC_DIR for diagnostics")
    results = []
    for _, case, expected in samples:
        request = prepare(json.dumps(case, ensure_ascii=False))
        question, entries, language = request
        route = implicit_answer(question, entries, language, allow_semantic=True)
        rows = passages(entries, FIELD)
        scores, similarity = reader.compare(route.question if isinstance(route, SemanticLookup) else question, rows)
        phrase_code = route.phrase_code if isinstance(route, SemanticLookup) else None
        candidate = None
        if phrase_code is not None:
            candidate = reader.review_phrase(route.question, entries, FIELD, phrase_code, revision=route.phrase_revision)
        elif isinstance(route, SemanticLookup):
            result = reader.select(route.question, entries, FIELD)
            candidate = result.code if result else None
        results.append({
            "language": language, "expected": expected, "semanticRoute": isinstance(route, SemanticLookup),
            "passageCount": len(rows),
            "scores": [{"revision": row.revision, "code": row.code,
                        "cosine": [round(view[index], 5) for view in scores]}
                       for index, row in enumerate(rows)] if scores else [],
            "passageSimilarity": similarity, "phraseCode": phrase_code, "candidate": candidate,
            "answer": engine.answer(request, engine.encoder.sections(request), guarded=True),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cohort", choices=("all", "previous", "hydrology", "development"), default="all")
    parser.add_argument("--language", choices=("en", "ja", "zh"))
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.cohort == "development":
        samples = list(dev_cases())
    else:
        samples = list(probe_cases()) if args.cohort in ("all", "previous") else []
        if args.cohort in ("all", "hydrology"):
            samples.extend(hydrology_cases(args.source_dir, args.fetch))
    if args.language:
        samples = [sample for sample in samples if sample[1]["language"] == args.language]
    if args.diagnose:
        report = diagnose(samples)
    else:
        from test_context_passages import evaluate, evaluate_gateway
        if args.gateway:
            report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=samples)
        else:
            report = evaluate(reverse=args.reverse, allocations=args.allocations, samples=samples)
    print(json.dumps(report, ensure_ascii=False))
