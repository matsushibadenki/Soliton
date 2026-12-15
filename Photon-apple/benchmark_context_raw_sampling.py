"""Replay line-wrapped excerpts from two periods in a public stormwater report."""

import hashlib
from pathlib import Path

from benchmark_context_exact import question_case, revisions

SOURCE = "https://pubs.usgs.gov/of/2010/1161/of2010-1161.pdf"
MULTISITE_SOURCE = "https://pubs.usgs.gov/of/2007/1213/of2007-1213.pdf"
EXCERPTS = Path(__file__).with_name("fixtures")
HASHES = {
    "staged": "af1dc2c1b5e0b8ce9d922782e58e662eb8f9680eed4032f4ff9a1d51239f778d",
    "fixed": "0baa6ab2a8dfca59b7f5f317c9ef6da21cf1f86a4e0458f104b9d84e0f245b78",
    "multisite": "021841c3a2d426bb1ddcdd575d5c59bf8349ef92ffda8bb649d39e1e3459b969",
}


def read_excerpt(name):
    report = "2007-1213" if name == "multisite" else "2010-1161"
    body = (EXCERPTS / f"usgs-{report}-{name}.txt").read_bytes()
    if hashlib.sha256(body).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected USGS excerpt digest for {name}")
    return body.decode()


def exact_span(text, opening, closing):
    start = text.index(opening)
    end = text.index(closing, start) + len(closing)
    return text[start:end]


# Query clauses are kept distinct so contrast controls can combine only the
# first request of one version with only the second request of another.
CLAUSES = {
    "en": (
        "the runoff sampler collecting at 120 s intervals for the first five samples after the lower threshold",
        "the runoff sampler collecting at 420 s intervals after the higher threshold",
        "the runoff sampler collecting at 900 s intervals after the lower threshold",
        "the runoff sampler switching to 900 s intervals for the remaining 19 samples after the lower threshold",
        " at a discharge of about 2.4 ft³/s", " at a discharge of 56 ft³/s", " at a discharge of 2.4 ft³/s",
        " and ", "Which identifier describes {}?", "the runoff sampler collecting at 900 s intervals",
    ),
    "ja": (
        "流出水の採水器が低い方のしきい値に達した後、最初の5試料では120秒間隔で採水する",
        "流出水の採水器が高い方のしきい値に達した後、420秒間隔で採水する",
        "流出水の採水器が低い方のしきい値に達した後、900秒間隔で採水する",
        "流出水の採水器が低い方のしきい値に達した後、残りの19試料では900秒間隔に切り替える",
        "、流量が約2.4 ft³/sで", "、流量が56 ft³/sで", "、流量が2.4 ft³/sで",
        "、かつ", "{}記録の番号を教えてください。", "流出水の採水器が900秒間隔で採水する",
    ),
    "zh": (
        "径流采样器达到较低阈值后，前五次取样时按120秒间隔取样",
        "径流采样器达到较高阈值后按420秒间隔取样",
        "径流采样器达到较低阈值后按900秒间隔取样",
        "径流采样器达到较低阈值后，余下十九次取样时改为900秒间隔",
        "，流量约为2.4 ft³/s时", "，流量为56 ft³/s时", "，流量为2.4 ft³/s时",
        "，并且", "{}，记录编号是多少？", "径流采样器按900秒间隔取样",
    ),
}


def raw_sampling_cases():
    staged, fixed = (read_excerpt(name) for name in ("staged", "fixed"))
    multisite = read_excerpt("multisite")
    early_evidence = exact_span(staged, "When the first threshold", "remaining 19 samples.")
    low_flow = exact_span(staged, "The\nfirst stage threshold", "about 2.4 ft3/s.")
    high_evidence = exact_span(staged, "To enable collection", "every 7 minutes.")
    high_flow = exact_span(staged, "This\nhigher stage threshold", "56 ft3/s.")
    fixed_evidence = exact_span(fixed, "The data-logging system", "in the storm drain was met.")
    family = "usgs-sampling-period"
    ids = ("8143", "6021")
    for lang, wording in CLAUSES.items():
        early, high, later, switch, low_value, high_value, fixed_value, conjunction, lookup, unqualified = wording
        conditions = (
            ("first-threshold-reference", early + low_value, 0, (early_evidence, low_flow), staged, fixed),
            ("higher-threshold-reference", high + high_value, 0, (high_evidence, high_flow), staged, fixed),
            ("fixed-discharge", later + fixed_value, 1, (fixed_evidence,), staged, fixed),
            ("join-four-spans", early + low_value + conjunction + high + high_value, 0,
             (early_evidence, low_flow, high_evidence, high_flow), staged, fixed),
            ("shared-support-span", early + conjunction + switch, 0, (early_evidence,), staged, fixed),
            ("split-across-revisions", early + conjunction + later + fixed_value, None, (), staged, fixed),
            ("swapped-discharge", high + fixed_value, None, (), staged, fixed),
            ("approximate-discharge", early + fixed_value, None, (), staged, fixed),
            ("condition-omitted", unqualified, None, (), staged, fixed),
            ("two-complete-revisions", early + conjunction + high, None, (), staged, staged),
            ("reference-removed", high + high_value, None, (),
             staged.replace("This\nhigher stage threshold", "The\nnearby flow sensor"), fixed),
            ("missing-binding", early + low_value, None, (), staged, fixed),
            ("third-claim", early + conjunction + high + conjunction + switch, None, (), staged, fixed),
            ("duplicate-condition", early + low_value, None, (),
             staged + early_evidence + "\n" + low_flow + "\n", fixed),
            ("multisite-competitor", early + conjunction + high, None, (), staged, multisite),
        )
        for index, (category, claim, winner, snippets, first, last) in enumerate(conditions):
            docs = revisions(family, (first + ("" if category == "missing-binding" else f"Record ID: {ids[0]}"),
                                      last + f"Record ID: {ids[1]}"))
            answer = ids[winner] if winner is not None else None
            source = None if winner is None else {**docs[winner], "snippets": snippets}
            ordered = docs if index % 2 == 0 else docs[::-1]
            yield question_case(category, lang, family, ordered, lookup.format(claim), answer), family, "en", source
