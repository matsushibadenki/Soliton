"""Pressure statements transcribed from two public engineering figures."""

from benchmark_context_exact import question_case, revisions

SOURCES = {
    "NASA": "https://ntrs.nasa.gov/api/citations/19780023142/downloads/19780023142.pdf#page=184",
    "DOE": "https://www.energy.gov/sites/prod/files/2016/12/f34/2015%20Annual%20Report_Propulsion%20Materials.pdf#page=177",
}
# Figure 78 and Figure 12 respectively. Normalize to one pressure and attach
# fixture IDs. The sources are separate publications, not actual revisions.
VENT = "The vent valve opens at 172 kPa."
UMBRELLA = "The umbrella valve opens at 0.05 kPa."

QUERIES = {
    "en": (
        "Which identifier describes the vent valve starting to open at 172 kPa?",
        "Which identifier describes the umbrella valve starting to open at .05 kPa?",
        "Which identifier describes the vent valve shutting at 172 kPa?",
        "Which identifier describes the vent valve that does not open at 172 kPa?",
        "Which identifier describes the umbrella valve opening at 172 kPa?",
        "Which identifier describes the vent valve opening at 172 kPa or above?",
        "Which identifier describes the vent valve opening at 171 kPa?",
    ),
    "ja": (
        "排気弁が172 kPaで開き始める記録の番号を教えてください。",
        "傘形弁が0.05 kPaで開き始める記録の番号を教えてください。",
        "排気弁が172 kPaで閉まる記録の番号を教えてください。",
        "排気弁が172 kPaで開かない記録の番号を教えてください。",
        "傘形弁が172 kPaで開く記録の番号を教えてください。",
        "排気弁が172 kPa以上で開く記録の番号を教えてください。",
        "排気弁が171 kPaで開く記録の番号を教えてください。",
    ),
    "zh": (
        "通气阀在172 kPa时开始开启，记录编号是多少？",
        "伞形阀在0.05 kPa时开始开启，记录编号是多少？",
        "通气阀在172 kPa时关闭，记录编号是多少？",
        "通气阀在172 kPa时不打开，记录编号是多少？",
        "伞形阀在172 kPa时打开，记录编号是多少？",
        "通气阀在172 kPa或更高时打开，记录编号是多少？",
        "通气阀在171 kPa时打开，记录编号是多少？",
    ),
}


def public_actions():
    layouts = (
        ("vent", 0, VENT, UMBRELLA, 0),
        ("umbrella", 1, VENT, UMBRELLA, 1),
        ("wrong-direction", 2, VENT, UMBRELLA, None),
        ("unsupported-negation", 3, VENT, UMBRELLA, None),
        ("wrong-object", 4, VENT, UMBRELLA, None),
        ("range", 5, VENT, UMBRELLA, None),
        ("missing-value", 6, VENT, UMBRELLA, None),
        ("same-support", 0, VENT, VENT, None),
        # The edited lines below are contrast controls, not source quotations.
        ("explicit-negative", 3, VENT, "The vent valve does not open at 172 kPa.", 1),
        ("direction-contrast", 2, VENT, "The vent valve closes at 172 kPa.", 1),
    )
    ids = ("1726", "5081")
    for language, questions in QUERIES.items():
        for index, (category, query, first, second, expected) in enumerate(layouts):
            record = "public-valves"
            docs = revisions(record, [f"{text}\nRecord ID: {code}"
                                      for text, code in zip((first, second), ids, strict=True)])
            inputs = docs if index % 2 == 0 else docs[::-1]
            answer = None if expected is None else ids[expected]
            case = question_case(category, language, record, inputs, questions[query], answer)
            yield case, record, "en", None if expected is None else docs[expected]
