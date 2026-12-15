"""Measure PHOTON startup and the first request that needs semantic retrieval."""
import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

from benchmark_context_exact import probe_cases, question_case, revisions

DIRECT = {
    "en": "What was the original code?",
    "ja": "初版の番号は何ですか？",
    "zh": "原来的编号是什么？",
}


def scenarios(language):
    source_pair = revisions("record", ("Record ID: 0042", "Record ID: 7193"))
    direct = question_case("direct", language, "record", source_pair, DIRECT[language], "0042")
    probes = [sample for sample in probe_cases() if sample[1]["language"] == language]
    # Reuse an accepted semantic query in each language.
    _, case, expected = probes[0 if language == "zh" else 1]
    return [direct, ("firstSemantic", case, expected), ("warmSemantic", case, expected), direct]


def rss():
    # ru_maxrss is in bytes on macOS and KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def measure(language):
    from context_photon import Engine, prepare, temporal_patterns

    started = perf_counter_ns()
    engine = Engine()
    temporal_patterns()
    startup = {"elapsedMs": (perf_counter_ns() - started) / 1e6, "peakRssBytes": rss()}
    cases = []
    for phase, case, expected in scenarios(language):
        payload = json.dumps(case, ensure_ascii=False)
        started = perf_counter_ns()
        request = prepare(payload)
        answer = engine.answer(request, engine.encoder.sections(request), guarded=True)
        cases.append({"phase": phase, "expected": expected, "answer": answer,
                      "elapsedMs": (perf_counter_ns() - started) / 1e6, "peakRssBytes": rss()})
    return {"language": language, "startup": startup, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=DIRECT)
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.gateway:
        from test_context_passages import evaluate_gateway

        report = evaluate_gateway(args.gateway, baseline=args.baseline_gateway, samples=scenarios(args.language), warmups=0)
    else:
        report = measure(args.language)
    print(json.dumps(report, ensure_ascii=False))
