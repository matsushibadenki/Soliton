"""Verify period, value and calculation basis in supported public layouts."""

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from context_passages import GroundedEvidence

PDF = "[PHOTON PDF LAYOUT]\n"
HTML = "[PHOTON HTML TABLE]\n"
LAYOUT_LIMIT = 48 * 1024
NUMBER = r"[0-9]{1,6}(?:\.[0-9]{1,6})?"
YEAR = r"20[0-9]{2}"
FISCAL = rf"{YEAR}/[0-9]{{2}}"
TRAFFIC_BAND = "Fatality Rate per 100 Million VMT"
DFT_CAPTION = "Table 2: Reported road casualty rates"
ROAD_BASIS = re.compile(r"(?:Rates are (?:expressed|calculated) )?per billion vehicle miles(?: travelled)?\.?")
NOTE_MARKER = re.compile(r"\[Note [a-zA-Z0-9_-]{1,40}\]")
HSE_BASIS = "to give a rate per 100,000 workers"
HSE_RATE = re.compile(rf"^\d+ fatalities in (?P<period>{FISCAL})p? equates to a fatal injury rate of "
                      rf"(?P<value>{NUMBER}) deaths per 100,000(?: workers\.?)?$")

SUBJECTS = (
    ("us", r"(?:u\.s\. road fatality rate|us road fatality rate|米国の交通死亡率|美国道路死亡率)",
     r"(?:per 100 million vehicle miles|走行1億マイル当たり|每1亿车英里)"),
    ("gb", r"(?:british road fatality rate|great britain road fatality rate|英国の交通死亡率|英国道路死亡率)",
     r"(?:per billion vehicle miles|per 1 billion vehicle miles|走行10億マイル当たり|每10亿车英里)"),
    ("work", r"(?:workplace fatal injury rate|労働災害死亡率|工伤死亡率)",
     r"(?:per 100,000 workers|労働者10万人当たり|每10万名工人)"),
)
PERIODS = {
    "calendar": (rf"(?:calendar year (?P<year>{YEAR})|(?P<ja>{YEAR})年の暦年|(?P<zh>{YEAR})年全年)"),
    "jan-sep": (rf"(?:january (?:to|through) september (?P<year>{YEAR})|(?P<ja>{YEAR})年1月から9月まで|"
                rf"(?P<zh>{YEAR})年1月至9月)"),
    "ending-june": (rf"(?:year ending june (?P<year>{YEAR})|(?P<ja>{YEAR})年6月までの1年間|"
                    rf"截至(?P<zh>{YEAR})年6月的一年)"),
    "fiscal": (rf"(?:fiscal year (?P<year>{FISCAL})|(?P<ja>{FISCAL})年度|(?P<zh>{FISCAL})财年)"),
}
# Require the subject and denominator in the same claim. A different unit or
# an unspecified period cannot fall through to revision-oriented guessing.
QUERIES = [
    (topic, kind, re.compile(
        rf"(?:which (?:revision|version) reports (?:a |the )?|哪[一份个]?版记载|)"
        rf"(?P<period>{period})\s*(?:の|的| )?{subject}\s*(?:was |is |of |が|为|は)?"
        rf"(?:(?P<first>{NUMBER})\s*{unit}|{unit}\s*(?P<second>{NUMBER}))"
        rf"(?:だった版は|の版は|的版本|)(?:\?|。)?"
    ))
    for topic, subject, unit in SUBJECTS
    for kind, period in PERIODS.items()
] + [
    (topic, kind, re.compile(
        rf"which (?:revision|version) reports (?:a |the )?{subject} of (?P<first>{NUMBER}) {unit}"
        rf" for (?P<period>{period})\?"
    ))
    for topic, subject, unit in SUBJECTS
    for kind, period in PERIODS.items()
]


@dataclass(frozen=True)
class Fact:
    topic: str
    period: str
    year: str
    value: Decimal


def source_layout(text):
    return text.startswith((PDF, HTML))


def records(text):
    offset = 0
    lines = []
    for raw in text.splitlines(keepends=True):
        content = raw.rstrip("\r\n")
        length = len(content.encode())
        lines.append((content, offset, offset + length))
        offset += len(raw.encode())
    return lines


def query_fact(question):
    text = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    for topic, kind, pattern in QUERIES:
        if match := pattern.fullmatch(text):
            year = match["year"] or match["ja"] or match["zh"]
            return Fact(topic, kind, year, Decimal(match["first"] or match.groupdict().get("second")))
    return None


def traffic_pdf(lines):
    for index, (line, _, _) in enumerate(lines):
        if line != TRAFFIC_BAND or index < 1:
            continue
        heading = lines[index - 1][0].split("\t")
        if (not heading or heading[0] != "Year"
                or heading.count("(Full Year)") != 1 or heading.count("(Jan–Sep)") != 1):
            continue
        for row in range(index + 1, len(lines)):
            cells = lines[row][0].split("\t")
            if len(cells) == 1 and cells[0] in ("", "†"):
                continue
            if len(cells) != len(heading) or re.fullmatch(r"(?:19|20)[0-9]{2}†?", cells[0]) is None:
                break
            for period, label in (("calendar", "(Full Year)"), ("jan-sep", "(Jan–Sep)")):
                value = cells[heading.index(label)]
                if re.fullmatch(NUMBER, value):
                    yield Fact("us", period, cells[0].rstrip("†"), Decimal(value)), (index - 1, index, row)


def traffic_html(lines):
    if len(lines) < 5:
        return
    title = lines[1][0]
    if found := re.fullmatch(rf"Reported road casualties Great Britain, annual report: ({YEAR})", title, re.I):
        period, year = "calendar", found[1]
    elif found := re.fullmatch(
        rf"Reported road casualties in Great Britain, provisional estimates: year ending June ({YEAR})", title, re.I
    ):
        period, year = "ending-june", found[1]
    else:
        return
    for index, (line, _, _) in enumerate(lines[:-2]):
        caption, _, reference = line.partition("\t")
        if not caption.startswith(DFT_CAPTION) or not re.search(rf"\b{year}\b", caption):
            continue
        rolling = f"year ending June {year}" in caption
        if rolling != (period == "ending-june"):
            continue
        note_rows = []
        if reference:
            if not NOTE_MARKER.fullmatch(reference):
                continue
            matching = [(n, value[len(reference) + 1:]) for n, (value, _, _) in enumerate(lines)
                        if value.startswith(reference + "\t")]
            if len(matching) != 1 or not ROAD_BASIS.fullmatch(matching[0][1]):
                continue
            note_rows.append(matching[0][0])
        elif "per billion vehicle miles" not in caption:
            continue
        header = lines[index + 1][0].split("\t")
        if len(header) < 2 or header[:2] != ["Severity", year] or header.count(year) != 1:
            continue
        for row in range(index + 2, len(lines)):
            cells = lines[row][0].split("\t")
            if len(cells) != len(header):
                break
            if (cells[0] in ("Fatalities", "Fatalites", "Fatalities per billion vehicle miles",
                             "Fatalites per billion vehicle miles")
                    and re.fullmatch(NUMBER, cells[1])):
                yield Fact("gb", period, year, Decimal(cells[1])), (1, index, index + 1, row, *note_rows)


def workplace_pdf(lines):
    notes = [index for index, (line, _, _) in enumerate(lines) if HSE_BASIS in line]
    if len(notes) != 1:
        return
    for row, (line, _, _) in enumerate(lines[:-1]):
        match = HSE_RATE.fullmatch(line)
        if match is None:
            continue
        end = row if "workers" in line else row + 1
        if end != row and not lines[end][0].startswith("workers."):
            continue
        start = match["period"]
        if int(start[:4]) + 1 != 2000 + int(start[-2:]):
            continue
        yield Fact("work", "fiscal", start, Decimal(match["value"])), (*range(row, end + 1), notes[0])


def facts(text, lines):
    if text.startswith(HTML):
        return list(traffic_html(lines))
    heading = " ".join(line[0] for line in lines[:18])
    if re.search(r"\bDOT HS 813 [0-9]{3}\b", heading):
        return list(traffic_pdf(lines))
    if "Work-related fatal injuries" in heading and "Great Britain" in heading:
        return list(workplace_pdf(lines))
    return []


def layout_evidence(question, entries, language):
    requested = query_fact(question)
    if requested is None or len(entries) != 2:
        return None
    matches = []
    for index, (roles, source) in enumerate(entries):
        if not source_layout(source):
            return None
        lines = records(source)
        found = facts(source, lines)
        if not found:
            return None
        # Duplicate observations or conflicting values for the requested
        # period in one source cannot establish unique support.
        applicable = [(fact, rows) for fact, rows in found
                      if (fact.topic, fact.period, fact.year) == (requested.topic, requested.period, requested.year)]
        if len(applicable) > 1:
            return None
        if applicable and applicable[0][0] == requested:
            matches.append((index, roles, lines, applicable[0][1]))
    if len(matches) != 1:
        return None

    index, roles, lines, rows = matches[0]
    label = {"en": ("Initial", "Current"), "ja": ("初回", "現行"), "zh": ("初版", "当前版")}[language][0 if roles[0] else 1]
    excerpts = [lines[row] for row in sorted(set(rows))]
    if sum(end - start for _, start, end in excerpts) > 1024:
        return None
    return GroundedEvidence("\n".join(text for text, _, _ in excerpts), label,
                            tuple((index, start, end) for _, start, end in excerpts))
