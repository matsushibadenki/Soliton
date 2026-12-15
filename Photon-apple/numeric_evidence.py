"""Retrieve explicitly written percentages or seconds and cite the original text."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata


@dataclass(frozen=True)
class Evidence:
    value: str
    start: int
    end: int
    passage: str


# Match the unit together with the complete number. In particular, a request for
# seconds must not match a value in milliseconds or a suffix of a grouped number.
NUMBER = r"[+＋−－-]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:[.．]\d+)?"
# CJK characters commonly touch the number without whitespace.
LEFT = r"(?<![a-zA-Z\d.．_+/／–—~〜～−－-])(?<!\d[,，])"
PERCENT_SUFFIX = r"(?:[%％]|percent\b|パーセント)"
SECONDS_SUFFIX = r"(?:seconds?\b|s\b|秒)"
UNITS = {
    "percent": re.compile(
        rf"(?:百分之\s*(?P<prefix>{NUMBER})(?![\d.．a-zA-Z]|[,，]\d)|{LEFT}(?P<suffix>{NUMBER})\s*{PERCENT_SUFFIX})",
        re.I,
    ),
    "seconds": re.compile(rf"{LEFT}(?P<value>{NUMBER})\s*{SECONDS_SUFFIX}", re.I),
}
PAIR_VALUE = rf"(?:百分之\s*)?{NUMBER}"
PAIR_FIRST = rf"{PAIR_VALUE}(?:\s*(?:{PERCENT_SUFFIX}|{SECONDS_SUFFIX}))?"
PAIR_SEPARATOR = r"(?:[-–—−－~〜～±至]|[+＋]\s*[/／]\s*[-−－])"
COMPOSITE_NUMBER = re.compile(
    rf"{LEFT}{PAIR_FIRST}\s*{PAIR_SEPARATOR}\s*{PAIR_VALUE}"
    rf"|\bbetween\s+{PAIR_FIRST}\s+and\s+{PAIR_VALUE}",
    re.I,
)
COMPOSITE_MARKER = re.compile(r"[-–—−－~〜～±至bB]")
PASSAGE = re.compile(r"[^\n。！？!?;；]+(?:[。！？!?;；]|$)?")
SENTENCE_END = re.compile(r"(?<=[.])\s+(?=[A-Z])")
UNIT_WORDS = re.compile(
    r"percentage|percent|seconds?|パーセント|百分之|百分比|百分数|何秒|多少秒|秒|[%％]",
    re.I,
)
WORDS = re.compile(r"[a-z]+|\d+|[\u3400-\u9fff\u3040-\u30ff]+")
STOP = set(
    "a an of the in on for to or is was were did at it what how many much which "
    "number give alone only write value please recorded as by time s".split()
)
# Limit overlap from common grammatical fragments in numbers-only questions.
FILLER = re.compile(
    r"ですか|でしたか|ください|でした|だった|是多少|多少|只写数值|数値だけ|"
    r"回答してください|请只回答数值|[のはがをにで、的了？。]"
)


# A bounded metric vocabulary. Keep concepts separate when their units coincide
# (for example queue delay, processing time and transit duration).
METRICS = {
    "shortage": r"\b(?:shortfalls?|shortages?|missing|deficits?)\b|不足|欠損|短缺|缺失|缺口",
    "wait": r"\b(?:queue latency|wait(?:ing)? time|queueing time|queue delay)\b|待ち時間|待機時間|待ち秒数|等候时间|等待时[长间]|排队时间",
    "defect": r"\b(?:defect(?:ive)?s?|rejected (?:parts|items)|reject rate)\b|不良品?|不合格|次品|瑕疵",
}
CONCEPT = re.compile("|".join(f"(?P<{name}>{expr})" for name, expr in METRICS.items()))
OLD = re.compile(
    r"\b(?:original(?:ly)?|previous(?:ly)?|superseded|obsolete)\b|訂正前|修正前|旧値|旧版|更正前|修订前|原值|初始",
    re.I,
)
UPDATE = re.compile(
    r"\b(?:correct(?:ed|ion)|revis(?:ed|ion)|amended)\b|訂正|修正|更正|修订", re.I
)
UNCONFIRMED = re.compile(
    r"\b(?:proposed|unconfirmed|pending|unverified)\b|訂正案|修正案|未確認|更正建议|待核实|拟更正",
    re.I,
)
BETWEEN = re.compile(r"^[\s,，]*(?:to|から|(?:更正|修正|修订|调整)?为)\s*$", re.I)
HEADER_UNIT = re.compile(
    r"(?:^|[\s(\[])(%|percent(?:age)?|パーセント|百分比|seconds?|s|秒)[)\]]?$", re.I
)


def terms(text):
    text = unicodedata.normalize("NFKC", text).lower()
    concepts = {m.lastgroup for m in CONCEPT.finditer(text)}
    text = FILLER.sub(" ", UNIT_WORDS.sub(" ", text))
    result = set()
    for word in WORDS.findall(text):
        if word.isascii():
            if word not in STOP:
                # Light stemming gives 'defect' and 'defective' a shared term.
                result.add(word[:5] if len(word) >= 5 else word)
        elif len(word) > 1:
            result.update(word[i : i + 2] for i in range(len(word) - 1))
    return result | {f"metric:{concept}" for concept in concepts}


def prose_candidates(document, pattern, historical, offset):
    for line in PASSAGE.finditer(document):
        start = line.start()
        for chunk in SENTENCE_END.split(line.group()):
            start = document.index(chunk, start, line.end())
            matches = list(pattern.finditer(chunk))
            if matches and not UNCONFIRMED.search(chunk):
                if (
                    len(matches) == 2
                    and UPDATE.search(chunk)
                    and BETWEEN.fullmatch(chunk[matches[0].end() : matches[1].start()])
                ):
                    matches = [matches[0 if historical else 1]]
                elif bool(OLD.search(chunk)) != historical:
                    matches = []
                elif COMPOSITE_MARKER.search(chunk):
                    composite = [pair.span() for pair in COMPOSITE_NUMBER.finditer(chunk)]
                    if composite:
                        matches = [
                            match
                            for match in matches
                            if not any(
                                a <= match.start(match.lastgroup) < b
                                for a, b in composite
                            )
                        ]
                for match in matches:
                    a, b = match.span(match.lastgroup)
                    yield (
                        chunk,
                        Evidence(
                            chunk[a:b],
                            offset + start + a,
                            offset + start + b,
                            chunk.strip(),
                        ),
                    )
            start += len(chunk)


def cells(line, separator):
    parts = []
    start = 0
    for raw in line.split(separator):
        parts.append((raw.strip(), start + len(raw) - len(raw.lstrip())))
        start += len(raw) + len(separator)
    if separator == "|":
        if parts and not parts[0][0]:
            parts.pop(0)
        if parts and not parts[-1][0]:
            parts.pop()
    return parts


def header_unit(label):
    normalized = unicodedata.normalize("NFKC", label).strip()
    match = HEADER_UNIT.search(normalized)
    if match:
        return (
            "seconds"
            if match[1].lower() in {"s", "second", "seconds", "秒"}
            else "percent"
        )
    return None


def mentions_label(question, label):
    key = unicodedata.normalize("NFKC", label).casefold().strip()
    if not key or key not in question:
        return False
    # Do not match line 10 inside line 104. CJK labels often touch particles.
    left = r"(?<![a-z0-9_])" if key[0].isascii() and key[0].isalnum() else ""
    right = r"(?![a-z0-9_])" if key[-1].isascii() and key[-1].isalnum() else ""
    if not left and not right:
        return True
    return re.search(left + re.escape(key) + right, question) is not None


def table_candidates(lines, separator, question, unit):
    if len(lines) == 1:
        offset, line = lines[0]
        yield from prose_candidates(
            line, UNITS[unit], bool(OLD.search(question)), offset
        )
        return
    header = cells(lines[0][1], separator)
    units = [header_unit(label) for label, _ in header]
    columns = [i for i, u in enumerate(units) if u == unit]
    if not columns:
        return
    query = terms(question)
    normalized = unicodedata.normalize("NFKC", question).casefold()
    # Rank the few rows actually named in the question. Stemming every row
    # made similar identifiers indistinguishable and dominated large tables.
    label_columns = [i for i, header_unit_name in enumerate(units) if header_unit_name is None]
    matches = []
    best_labels = 0
    for offset, line in lines[1:]:
        row = cells(line, separator)
        if len(row) != len(header):
            continue
        labels = [row[i][0] for i in label_columns if row[i][0] and not re.fullmatch(NUMBER, row[i][0])]
        hits = sum(mentions_label(normalized, label) for label in labels)
        if not hits or hits < best_labels:
            continue
        if hits > best_labels:
            matches.clear()
            best_labels = hits
        matches.append((offset, line, row, labels))
    if not matches:
        return
    scores = {i: len(terms(header[i][0]) & query) for i in columns}
    best = max(scores.values())
    selected = [i for i in columns if scores[i] == best]
    if len(selected) != 1:
        return
    i = selected[0]
    if len({row[i][0] for _, _, row, _ in matches}) != 1:
        return
    for offset, line, row, labels in matches:
        value, start = row[i]
        if re.fullmatch(NUMBER, value):
            yield (
                " ".join([*labels, header[i][0]]),
                Evidence(
                    value,
                    offset + start,
                    offset + start + len(value),
                    lines[0][1] + "\n" + line,
                ),
            )


def candidates(document, question, unit):
    historical = bool(OLD.search(question))
    pattern = UNITS[unit]
    if "|" not in document and "\t" not in document:
        yield from prose_candidates(document, pattern, historical, 0)
        return
    table = []
    separator = None
    offset = 0
    for line in document.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        delim = "\t" if "\t" in body else "|" if "|" in body else None
        if table and delim != separator:
            yield from table_candidates(table, separator, question, unit)
            table = []
        if delim:
            table.append((offset, body))
        else:
            yield from prose_candidates(body, pattern, historical, offset)
        separator = delim
        offset += len(line)
    if table:
        yield from table_candidates(table, separator, question, unit)


def read_number(document, question, unit):
    """Return a verbatim numeric span, or None when evidence is insufficient."""
    query = terms(question)
    if not query:
        return None
    passages = []
    frequency = Counter()
    retrieved = list(candidates(document, question, unit))
    overlaps = {}

    # Suppress an unmarked superseded reading only if the metric and all its
    # qualifiers agree after removing the explicit correction and measurement.
    def subject(context):
        cleaned = UPDATE.sub(" ", UNITS[unit].sub(" ", context))
        return frozenset(terms(cleaned))

    revised = {subject(context) for context, _ in retrieved if UPDATE.search(context)}
    for context, evidence in retrieved:
        if revised and not UPDATE.search(context) and subject(context) in revised:
            continue
        shared = overlaps.get(context)
        if shared is None:
            shared = overlaps[context] = query & terms(context)
        passages.append((shared, evidence))
        frequency.update(shared)
    weights = {
        term: 1 + math.log((1 + len(passages)) / (1 + count))
        for term, count in frequency.items()
    }
    scored = [
        (sum(weights[term] for term in sorted(shared)), evidence)
        for shared, evidence in passages
        if shared
    ]
    if not scored:
        return None
    best_score, best = max(scored, key=lambda row: row[0])
    if any(
        score >= best_score * 0.9 and candidate.value != best.value
        for score, candidate in scored
    ):
        return None
    return best
