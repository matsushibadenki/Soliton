"""Version selection for sampling intervals in a published stormwater study."""

from benchmark_context_exact import question_case, revisions

SOURCE = "https://pubs.usgs.gov/of/2010/1161/of2010-1161.pdf"
# Sample Collection, printed page 5. Normalize each action into its own
# statement and retain the sample counts and the two stage thresholds.
# The numeric identifiers are evaluation labels assigned to the two periods.
STAGED = (
    "The stormwater sampler collects at 2 min intervals during the opening five samples after the lower threshold.\n"
    "The stormwater sampler switches to 15 min intervals during the remaining nineteen samples after the lower threshold.\n"
    "The stormwater sampler collects at 7 min intervals after the higher threshold."
)
FIXED = "The stormwater sampler collects at 15 min intervals after the lower threshold."
IDS = ("8143", "6021")

QUERIES = {
    "en": (
        "Which identifier describes the runoff sampler collecting at 120-second intervals for the first five samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 120000 ms intervals during the opening five samples after the lower threshold?",
        "Which identifier describes the runoff sampler switching to 900 s intervals during the remaining nineteen samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 420 s intervals after the higher threshold?",
        "Which identifier describes the runoff sampler collecting at 900 s intervals after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 120 s intervals?",
        "Which identifier describes the runoff sampler switching to 2 min intervals during the opening five samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 120 ms intervals during the opening five samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 120 Pa intervals during the opening five samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 120 s or more during the opening five samples after the lower threshold?",
        "Which identifier describes the runoff sampler collecting at 2 min intervals during the opening five samples after the lower threshold and switching to 7 min intervals after the higher threshold?",
        "Which identifier describes the runoff sampler collecting at 7 min intervals after the lower threshold?",
    ),
    "ja": (
        "流出水の採水器が低い方のしきい値に達した後、最初の5試料では120秒間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では120000 ms間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、残りの19試料では900秒間隔に切り替える記録の番号を教えてください。",
        "流出水の採水器が高い方のしきい値に達した後、420秒間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、900秒間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が120秒間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では2分間隔に切り替える記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では120 ms間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では120 Pa間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では120秒以上の間隔で採水する記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、前半の5試料では2分間隔で採水し、高い方のしきい値に達した後に7分間隔に切り替える記録の番号を教えてください。",
        "流出水の採水器が低い方のしきい値に達した後、7分間隔で採水する記録の番号を教えてください。",
    ),
    "zh": (
        "径流采样器达到较低阈值后，前五次取样时按120秒间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时按120000 ms间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，余下十九次取样时改为900秒间隔，记录编号是多少？",
        "径流采样器达到较高阈值后按420秒间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后按900秒间隔取样，记录编号是多少？",
        "径流采样器按120秒间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时改为2分钟间隔，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时按120 ms间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时按120 Pa间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时按至少120秒的间隔取样，记录编号是多少？",
        "径流采样器达到较低阈值后，前五次取样时按2分钟间隔取样，达到较高阈值后改为7分钟间隔，记录编号是多少？",
        "径流采样器达到较低阈值后按7分钟间隔取样，记录编号是多少？",
    ),
}


def public_conditions():
    categories = (
        ("seconds-to-minutes", 0), ("milliseconds-to-minutes", 0), ("switch-action", 1),
        ("higher-threshold", 2), ("fixed-interval", 3), ("missing-condition", None),
        ("wrong-action", None), ("wrong-time-unit", None), ("wrong-dimension", None),
        ("range", None), ("mixed-actions", None), ("wrong-threshold", None),
    )
    family = "stormwater-collection"
    for lang, questions in QUERIES.items():
        staged = f"{STAGED}\nRecord ID: {IDS[0]}"
        fixed = f"{FIXED}\nRecord ID: {IDS[1]}"
        docs = revisions(family, (staged, fixed))
        statements = (*STAGED.splitlines(), FIXED)
        for index, (category, claim) in enumerate(categories):
            revision = int(claim == 3)
            expected = None if claim is None else {**docs[revision], "claim": statements[claim]}
            ordered = docs if index % 2 == 0 else docs[::-1]
            answer = IDS[revision] if expected else None
            yield question_case(category, lang, family, ordered, questions[index], answer), family, "en", expected

        duplicate = revisions(family, (staged, f"{STAGED}\nRecord ID: {IDS[1]}"))
        yield question_case("duplicate-support", lang, family, duplicate, questions[0], None), family, "en", None
        missing = revisions(family, (STAGED, fixed))
        yield question_case("missing-binding", lang, family, missing, questions[0], None), family, "en", None
