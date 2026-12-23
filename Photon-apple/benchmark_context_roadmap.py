"""Run the frozen PHOTON development, regression and cross-language suites."""

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import statistics
import unicodedata

from audit_context_pooling import archive_cases
from benchmark_context_annual import public_annual, public_annual_sources
from benchmark_context_fact_pairs import fact_cases, phrase_cases, teaching_cases
from benchmark_context_holdout import holdout
from benchmark_context_long_competition import long_cases
from benchmark_context_measurements import cases as measurement_cases
from benchmark_context_public_actions import public_actions
from benchmark_context_public_conditions import public_conditions
from benchmark_context_public_holdout import public_holdout, public_holdout_sources
from benchmark_context_raw_sampling import raw_sampling_cases
from benchmark_context_screening import background_cases, extended_cases
from context_photon import BASE, FIELD, TERMS, UNAVAILABLE, WEIGHTS, checkpoint_digest
from context_passages import evidence_text
from context_semantic import (
    ASSETS, COMPACT_ASSETS, MEASUREMENT_LOOKUP, PASSAGE_MEASUREMENT, SemanticReader, retrieval_question,
)
from test_context_passages import cases as passage_cases, evaluate


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def regression():
    return [*passage_cases(), *archive_cases(), *teaching_cases(), *fact_cases(),
            *phrase_cases(), *long_cases(), *extended_cases(), *background_cases()]


def claim_fragments(source):
    for match in re.finditer(r"[^;；\r\n]+", source["text"]):
        fragment = match[0].lstrip()
        if fragment:
            yield fragment.rstrip(), match.end() - len(fragment)


def claim_location(source, statement, start):
    text = source["text"]
    start_byte = len(text[:start].encode())
    return {"revision": source["revision"], "sha256": digest(text),
            "startByte": start_byte, "endByte": start_byte + len(statement.encode())}


def evidence_location(case, traces):
    """Locate a unique emitted claim in the submitted plain text sources."""
    if len(traces) != 1:
        return None
    locations = []
    for source in case["sources"]:
        for fragment, start in claim_fragments(source):
            if evidence_text(fragment, FIELD) == traces[0]:
                locations.append(claim_location(source, fragment, start))
    # The same claim can occur in different revisions. An answer number cannot
    # disambiguate a trace that did not identify which copy it used.
    return locations[0] if len(locations) == 1 else None


def source_locations(case, spans):
    eligible = [source for source in case["sources"] if source["record"] == case["record"]]
    revisions_in_case = [source["revision"] for source in eligible]
    endpoints = (min(revisions_in_case), max(revisions_in_case))
    entries = [source for source in eligible if source["revision"] in endpoints]
    locations = []
    for index, start, end in spans:
        if not 0 <= index < len(entries):
            raise ValueError("The evidence refers to a nonselected revision")
        source = entries[index]
        content = source["text"].encode()
        if not 0 <= start < end <= len(content):
            raise ValueError("The evidence range is outside its source")
        content[start:end].decode("utf-8")
        locations.append({"revision": source["revision"], "sha256": digest(source["text"]),
                          "startByte": start, "endByte": end})
    return locations


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["language"]
        if "sourceLanguage" in row:
            key += "/" + row["sourceLanguage"]
        groups[key].append(row)
    summaries = {}
    for key, group in sorted(groups.items()):
        summary = {
            "cases": len(group),
            "correct": sum(row["answer"] == row["expected"] for row in group),
            "wrongAnswers": sum(row["answer"] not in (row["expected"], UNAVAILABLE[row["language"]]) for row in group),
            "answerable": sum(row["expected"] != UNAVAILABLE[row["language"]] for row in group),
            "correctAbstentions": sum(row["answer"] == row["expected"] == UNAVAILABLE[row["language"]] for row in group),
        }
        if "expectedEvidence" in group[0]:
            summary["correctAnswerAndEvidence"] = sum(row["groundedCorrect"] for row in group)
            summary["answerableWithCorrectEvidence"] = sum(
                row["groundedCorrect"] and row["expected"] != UNAVAILABLE[row["language"]] for row in group
            )
        for metric in ("elapsedMs", "pythonPeakBytes", "mlxPeakBytes"):
            if metric in group[0]:
                summary["median" + metric[:1].upper() + metric[1:]] = statistics.median(row[metric] for row in group)
        summaries[key] = summary
    return summaries


def measure(name, *, reverse=False, swap_sources=False, allocations=False, language=None, first_case=None):
    evidence_suites = {"pilot": holdout, "public-actions": public_actions, "public-conditions": public_conditions,
                       "raw-sampling": raw_sampling_cases, "public-holdout": public_holdout,
                       "annual-public": public_annual}
    strict_evidence = name in ("public-holdout", "annual-public")
    pilot = list(evidence_suites[name]()) if name in evidence_suites else []
    if pilot:
        if language:
            pilot = [item for item in pilot if item[0][1]["language"] == language]
        samples = [item[0] for item in pilot]
    else:
        samples = list(measurement_cases()) if name == "development" else regression()
        if language:
            samples = [item for item in samples if item[1]["language"] == language]
    if first_case is not None:
        samples = [samples[first_case]]
        pilot = [pilot[first_case]] if pilot else []
    if swap_sources:
        samples = [(category, {**case, "sources": case["sources"][::-1]}, expected)
                   for category, case, expected in samples]
    result = evaluate(samples=samples, reverse=reverse, allocations=allocations, observe_evidence=bool(pilot),
                      warmups=0 if first_case is not None else 4, worker_evidence=strict_evidence)
    for row in result["cases"]:
        index = row["case"]
        _, case, expected = samples[index]
        row["inputSha256"] = digest(json.dumps(case, ensure_ascii=False, sort_keys=True))
        if not pilot:
            continue
        row["sources"] = [{"revision": source["revision"], "sha256": digest(source["text"])}
                          for source in case["sources"]]
        _, family, source_lang, source = pilot[index]
        spans = row.pop("evidenceLocations")
        traces = row.pop("evidence")
        # The independent holdout gives credit only for ranges emitted by the engine.
        # The legacy suites keep inferred locations for comparison with earlier runs.
        if strict_evidence:
            found = [{key: value for key, value in span.items() if key != "record"}
                     for span in row.pop("workerEvidence")] or None
        else:
            found = source_locations(case, spans) if spans else evidence_location(case, traces)
        target = None
        if source and "snippets" in source:
            target = [claim_location(source, text, source["text"].index(text)) for text in source["snippets"]]
        elif source:
            statement = source.get("claim", source["text"].partition("\n")[0])
            target = next(claim_location(source, fragment, start)
                          for fragment, start in claim_fragments(source) if fragment == statement)
            if isinstance(found, list) and len(found) == 1:
                found = found[0]
        row.update(family=family, sourceLanguage=source_lang, expectedEvidence=target, observedEvidence=found,
                   groundedCorrect=(expected == row["answer"] and target == found))
    if strict_evidence:
        result["documents"] = public_annual_sources() if name == "annual-public" else public_holdout_sources()
    return {"summary": summarize(result["cases"]), **result}


def masked_probe(directory, language=None):
    """Compare similarity distributions before considering runtime thresholds."""
    def normalize(text):
        return unicodedata.normalize("NFKC", text).casefold()

    def mask(text):
        return " ".join(PASSAGE_MEASUREMENT.sub(" ", text).split()).strip(" .,。")

    reader = SemanticReader(directory)
    rows = []
    groups = (("development", measurement_cases()), ("pilot", (item[0] for item in holdout())))
    for suite, samples in groups:
        for category, case, _ in samples:
            if category not in ("paraphrase", "paraphrase-first", "paraphrase-second",
                                "unrelated-with-value", "opposite-with-value", "opposite-action"):
                continue
            if language and case["language"] != language:
                continue
            question = normalize(case["question"])
            query = mask(retrieval_question(MEASUREMENT_LOOKUP.sub("", question)))
            claims = {mask(normalize(evidence_text(source["text"], FIELD))) for source in case["sources"]}
            if len(claims) != 1:
                raise ValueError("The selector probe requires parallel claims")
            claim = claims.pop()
            vectors = reader._encode(["query: " + query, "query: " + claim, "passage: " + claim])
            if vectors is None:
                raise ValueError("The masked claim exceeded the encoder limits")
            rows.append({"suite": suite, "category": category, "language": case["language"],
                         "record": case["record"], "querySimilarity": round(float(vectors[0] @ vectors[1]), 5),
                         "passageSimilarity": round(float(vectors[0] @ vectors[2]), 5)})
    return rows


def runtime():
    directory = os.environ.get("SOLITON_PHOTON_SEMANTIC_DIR")
    assets = {}
    if directory:
        compact = all((Path(directory) / name).is_file() for name in COMPACT_ASSETS)
        assets = {"tokenizer.json": ASSETS["tokenizer.json"][1]}
        assets.update(COMPACT_ASSETS if compact else {"model_quantized.onnx": ASSETS["model_quantized.onnx"][1]})
    packages = ("mlx", "onnxruntime", "tokenizers", "numpy") if directory else ("mlx",)
    return {"platform": platform.platform(), "python": platform.python_version(),
            "packages": {name: version(name) for name in packages},
            "sha256": {path.name: checkpoint_digest(path) for path in (BASE, WEIGHTS, TERMS)},
            "expectedSemanticSha256": assets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    suites = ("development", "regression", "pilot", "public-actions", "public-conditions",
              "raw-sampling", "public-holdout", "annual-public")
    parser.add_argument("--suite", choices=("all", *suites, "masked-probe"), default="all")
    parser.add_argument("--language", choices=tuple(UNAVAILABLE))
    parser.add_argument("--reverse", action="store_true", help="Reverse case execution order")
    parser.add_argument("--swap-sources", action="store_true", help="Reverse the input source order within each case")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--first-case", type=int, help="Measure only the indexed request, with no warmup")
    args = parser.parse_args()
    if args.first_case is not None and (args.first_case < 0 or args.suite not in suites):
        parser.error("--first-case requires a single suite and a nonnegative index")
    names = suites if args.suite == "all" else (args.suite,)
    output = {"runtime": runtime(), "reverse": args.reverse, "allocations": args.allocations,
              "swapSources": args.swap_sources, "language": args.language}
    if args.suite == "masked-probe":
        directory = os.environ.get("SOLITON_PHOTON_SEMANTIC_DIR")
        if not directory:
            parser.error("masked-probe needs SOLITON_PHOTON_SEMANTIC_DIR")
        if args.reverse or args.swap_sources or args.allocations:
            parser.error("masked-probe reports similarities only")
        output["probe"] = masked_probe(directory, args.language)
    else:
        output["suites"] = {
            name: measure(name, reverse=args.reverse, swap_sources=args.swap_sources,
                          allocations=args.allocations, language=args.language, first_case=args.first_case)
            for name in names
        }
    print(json.dumps(output, ensure_ascii=False, indent=2))
