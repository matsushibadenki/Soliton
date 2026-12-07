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
UNITS = {
    "percent": re.compile(
        rf"(?:百分之\s*(?P<prefix>{NUMBER})(?![\d.．a-zA-Z]|[,，]\d)|{LEFT}(?P<suffix>{NUMBER})\s*(?:[%％]|percent\b|パーセント))",
        re.I,
    ),
    "seconds": re.compile(rf"{LEFT}(?P<value>{NUMBER})\s*(?:seconds?\b|s\b|秒)", re.I),
}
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


def terms(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = FILLER.sub(" ", UNIT_WORDS.sub(" ", text))
    result = set()
    for word in WORDS.findall(text):
        if word.isascii():
            if word not in STOP:
                # Light stemming gives 'defect' and 'defective' a shared term.
                result.add(word[:5] if len(word) >= 5 else word)
        elif len(word) > 1:
            result.update(word[i : i + 2] for i in range(len(word) - 1))
    return result


def read_number(document, question, unit):
    """Return a verbatim numeric span, or None when lexical evidence is insufficient."""
    pattern = UNITS[unit]
    query = terms(question)
    if not query:
        return None
    passages = []
    frequency = Counter()
    for line in PASSAGE.finditer(document):
        start = line.start()
        for chunk in SENTENCE_END.split(line.group()):
            # split() discards separator whitespace, so locate the original span.
            start = document.index(chunk, start, line.end())
            matches = list(pattern.finditer(chunk))
            if matches:
                shared = query & terms(chunk)
                passages.append((start, chunk, matches, shared))
                frequency.update(shared)
            start += len(chunk)

    scored = []
    for start, chunk, matches, shared in passages:
        if not shared:
            continue
        score = sum(
            1 + math.log((1 + len(passages)) / (1 + frequency[t]))
            for t in sorted(shared)
        )
        for match in matches:
            a, b = match.span(match.lastgroup)
            scored.append(
                (score, Evidence(chunk[a:b], start + a, start + b, chunk.strip()))
            )
    if not scored:
        return None
    scored.sort(key=lambda row: row[0], reverse=True)
    best_score, best = scored[0]
    for score, candidate in scored[1:]:
        if score < best_score * 0.9:
            break
        if candidate.value != best.value:
            return None
    return best
