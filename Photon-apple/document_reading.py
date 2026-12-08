"""Route supported chat questions to verbatim facts in the supplied document."""

import re
import unicodedata

from numeric_evidence import read_number

# The chat adapter accepts the question on its own line, before or after the
# source. Explicit commands also work for questions without a written unit.
QUESTION_UNITS = {
    "percent": re.compile(r"\bpercent(?:age)?\b|[%％]|パーセント|百分(?:比|之)|百分率", re.I),
    "seconds": re.compile(r"\bseconds?\b|秒", re.I),
}
NO_FIELD = {
    "en": "No unambiguous field value found.",
    "ja": "項目の値を特定できません。",
    "zh": "无法确定该字段的值。",
}
NO_READING = {
    "en": "No unambiguous value found.",
    "ja": "該当する数値を特定できません。",
    "zh": "无法确定对应的数值。",
}


# Capture only the requested label. Whether it exists is decided from the
# document; an ordinary destination question can still reach the checkpoint.
FIELD_QUESTION = re.compile(
    r"(?:who|what|where) (?:is|was) (?:the )?(?P<en>[^?？\n]+?)"
    r"|(?P<ja>[^?？。\n]+?)は(?:誰(?:ですか)?|どこ(?:ですか)?|何(?:ですか)?|どなた(?:ですか)?)?"
    r"|(?P<zh>[^?？。\n]+?)是(?:谁|什么|哪里|哪位)",
    re.I,
)
FIELD_SEPARATOR = re.compile(r"[:=：＝]")


def question_unit(line):
    command = re.fullmatch(r"/(percent|seconds|field)\s+(.+)", line)
    if command:
        return command[2], command[1]
    if not (re.search(r"[?？]$|(?:ですか|ますか|ください|是多少|多少秒)[。.]?$", line)
            or re.match(r"(?:what|how many|give me)\b", line, re.I)):
        return None
    units = [unit for unit, pattern in QUESTION_UNITS.items() if pattern.search(line)]
    if not units and re.search(r"不良率|缺陷率|合格率|歩留まり率|達成率|达成率", line):
        units.append("percent")
    if len(units) == 1:
        return line, units[0]
    natural = FIELD_QUESTION.fullmatch(line.rstrip("?？。").strip())
    if natural:
        return natural[natural.lastgroup], "natural-field"
    return None


def field_value(source, key):
    def normalize(text):
        return unicodedata.normalize("NFKC", text).casefold().strip()

    target = normalize(key)
    value = None
    has_fields = False
    has_prose = False
    for line in source.splitlines():
        if not line.strip():
            continue
        separator = FIELD_SEPARATOR.search(line)
        if separator is None or not line[:separator.start()].strip():
            has_prose = True
            continue
        has_fields = True
        if normalize(line[:separator.start()]) != target:
            continue
        candidate = line[separator.end():].strip()
        if not candidate or (value is not None and candidate != value):
            return ""  # Matched, but the document does not supply a unique value.
        value = candidate
    if value is None and has_fields and not has_prose:
        return ""  # A structured record with no such field.
    return value


def question_and_source(text):
    lines = text.strip().splitlines()
    if lines:
        for index in (0, len(lines) - 1):
            query = question_unit(lines[index].strip())
            if query:
                return query, "\n".join(lines[:index] + lines[index + 1:]).strip()
    return None, text.strip()


def report_answer(messages, language):
    """Answer a document query, or return None to select the dispatch checkpoint."""
    if messages[-1]["role"] != "user":
        return None
    query, source = question_and_source(messages[-1]["content"])
    if query is None:
        return None
    if not source:
        # Only the most recent user-supplied source is eligible for follow-ups.
        for message in reversed(messages[:-1]):
            if message["role"] == "user":
                _, source = question_and_source(message["content"])
                if source:
                    break
    # The composer prefixes each attached file with a quoted filename.
    if '--- "' in source:
        source = "\n".join(line for line in source.splitlines() if not re.fullmatch(r'--- ".*" ---', line))
    question, unit = query
    if unit in ("field", "natural-field"):
        value = field_value(source, question)
        if value is None and unit == "natural-field":
            return None
        return value or NO_FIELD[language]
    evidence = read_number(source, question, unit)
    return evidence.value if evidence else NO_READING[language]
