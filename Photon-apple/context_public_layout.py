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


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
MONTH = "|".join(MONTHS)
MONTH_NUMBER = r"0?[1-9]|1[0-2]"
ENERGY_TITLE = re.compile(r"Table 5\.6\.([AB])\. Average Price of Electricity to Ultimate Customers by End-Use Sector,")
ENERGY_BASIS = re.compile(rf"by State, (Year-to-Date through )?({MONTH}) ({YEAR}) and ({YEAR}) \(Cents per Kilowatthour\)")
ENERGY_SECTORS = ("Residential", "Commercial", "Industrial", "Transportation", "All Sectors")
CANADA_TABLE = "Labour force characteristics by age group and sex, seasonally adjusted"
CANADA_BASIS = "The unemployment rate is the number of unemployed people as a percentage of the labour force (employed and unemployed)."
CANADA_GROUPS = {
    "15 years and over, both sexes": "canada-adults",
    "15 to 24 years, both sexes": "canada-youth",
    "25 to 54 years, women": "canada-women",
}
CANADA_RELEASE = re.compile(rf"Labour Force Survey, ({MONTH}) ({YEAR})")
CANADA_COLUMNS = re.compile(rf"({MONTH})\t({MONTH})\t1(?:[ \t].*)?")
CANADA_YEARS = re.compile(rf"({YEAR})\t({YEAR})(?:\t.*)?")
PAGE = re.compile(r"\[Page [1-9][0-9]*\]")

# Each locale expresses one geography, reporting interval, group, value and
# denominator. Keep these linked in a single claim rather than matching keywords.
MONTH_EN = rf"(?P<month>{MONTH.lower()}) (?P<year>{YEAR})"
MONTH_CJK = rf"(?P<year>{YEAR})年(?P<month>{MONTH_NUMBER})月"
ENERGY_QUERIES = (
    (re.compile(rf"which (?:revision|version|release|table) (?:reports|shows|lists) (?:the )?(?P<group>.+?) "
                rf"(?:electricity price|price for electricity|power price) (?:of |at )?(?P<value>{NUMBER}) cents "
                rf"per (?:kilowatt[- ]?hour|kwh) for (?P<ytd>january through )?{MONTH_EN}\??"),
     {"us household": "Residential", "us residential": "Residential", "u.s. residential": "Residential",
      "us commercial": "Commercial", "u.s. commercial": "Commercial", "us industrial": "Industrial",
      "u.s. industrial": "Industrial", "us transportation": "Transportation", "us all-sector": "All Sectors"}),
    (re.compile(rf"{MONTH_CJK}(?P<ytd>までの年初来|までの年初来累計|単月)?の米国の(?P<group>.+?)"
                rf"(?:電力価格|電気料金)が(?:1キロワット時当たり|1kwh当たり)(?P<value>{NUMBER})セント"
                r"(?:だった版は|の版は|と示す版は)[?。]?"),
     {"家庭向け": "Residential", "住宅用": "Residential", "商業用": "Commercial", "事業所向け": "Commercial",
      "工業用": "Industrial", "産業用": "Industrial", "運輸用": "Transportation", "全部門": "All Sectors"}),
    (re.compile(rf"哪[一份个]?版(?:列出|显示|记载)(?P<ytd>截至)?{MONTH_CJK}(?(ytd)(?:的)?累计|(?:单月)?)(?:的)?美国(?P<group>.+?)"
                rf"(?:电价|用电价格)(?:为|是)每(?:千瓦时|度)(?P<value>{NUMBER})美分\??"),
     {"居民": "Residential", "家庭": "Residential", "商业": "Commercial", "工商企业": "Commercial",
      "工业": "Industrial", "制造业": "Industrial", "交通": "Transportation", "全行业": "All Sectors"}),
)
CANADA_QUERIES = (
    (re.compile(rf"which (?:revision|version|release|table) (?:reports|shows|lists|puts) (?:the )?"
                rf"(?:canadian|canada's) (?P<group>.+?) (?:unemployment rate|jobless rate|share without work)"
                rf" (?:of |at )?(?P<value>{NUMBER})\s*(?:%|percent)(?: of the)? (?:labour|labor) force"
                rf" (?:for|in) {MONTH_EN}\??"),
     {"national": "canada-adults", "overall": "canada-adults", "adult": "canada-adults",
      "youth": "canada-youth", "15–24 age group": "canada-youth", "women aged 25 to 54": "canada-women",
      "core-age women's": "canada-women"}),
    (re.compile(rf"{MONTH_CJK}のカナダの(?P<group>.+?)(?:の)?(?:失業率|失業者の割合)(?:が|は)"
                rf"(?:労働力人口の|労働力人口比で)(?P<value>{NUMBER})\s*%"
                r"(?:だった版は|の版は|と示す版は)[?。]?"),
     {"全体": "canada-adults", "全国": "canada-adults", "15歳以上": "canada-adults",
      "若年層": "canada-youth", "15～24歳": "canada-youth", "15~24歳": "canada-youth",
      "25～54歳女性": "canada-women", "25~54歳女性": "canada-women", "25~54歳の女性": "canada-women"}),
    (re.compile(rf"哪[一份个]?版(?:列出|显示|记载){MONTH_CJK}加拿大(?P<group>.+?)"
                rf"(?:失业率|失业人口占比)(?:占劳动力的|为劳动力的)(?P<value>{NUMBER})\s*%\??"),
     {"全国": "canada-adults", "总体": "canada-adults", "15岁及以上": "canada-adults",
      "青年": "canada-youth", "15至24岁": "canada-youth", "25至54岁女性": "canada-women",
      "25至54岁妇女": "canada-women"}),
)


@dataclass(frozen=True)
class Fact:
    topic: str
    period: str
    date: str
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
    return monthly_query(text)


def month_key(month, year):
    index = int(month) if month.isdecimal() else MONTHS.index(month.title()) + 1
    return f"{year}-{index:02}"


def monthly_query(text):
    for patterns, energy in ((ENERGY_QUERIES, True), (CANADA_QUERIES, False)):
        for pattern, groups in patterns:
            if (match := pattern.fullmatch(text)) and (topic := groups.get(match["group"])):
                ytd = match.groupdict().get("ytd")
                if ytd == "単月":
                    ytd = None
                kind = "ytd-month" if ytd else "month"
                return Fact(f"eia-{topic}" if energy else topic, kind,
                            month_key(match["month"], match["year"]), Decimal(match["value"]))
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


def energy_html(lines):
    if len(lines) != 6 or not (title := ENERGY_TITLE.fullmatch(lines[1][0])):
        return
    basis = ENERGY_BASIS.fullmatch(lines[2][0])
    if basis is None:
        return
    ytd, month, recent, prior = basis.groups()
    if bool(ytd) != (title[1] == "B") or int(recent) - 1 != int(prior):
        return
    sectors, dates, cells = (lines[row][0].split("\t") for row in (3, 4, 5))
    suffix = " YTD" if ytd else ""
    expected_dates = [f"{month} {year}{suffix}" for year in (recent, prior)]
    has_sectors = sectors == [""] + [sector for sector in ENERGY_SECTORS for _ in range(2)]
    has_dates = dates == ["Census Division and State"] + expected_dates * len(ENERGY_SECTORS)
    if not has_sectors or not has_dates or len(cells) != len(dates) or cells[0] != "U.S. Total":
        return
    if any(re.fullmatch(NUMBER, cell) is None for cell in cells[1:]):
        return
    for col, cell in enumerate(cells[1:], start=1):
        year = recent if col % 2 else prior
        yield Fact(f"eia-{sectors[col]}", "ytd-month" if ytd else "month", month_key(month, year), Decimal(cell)), (
            1, 2, (3, col), (4, col), (5, 0), (5, col))


def canada_pdf(lines):
    notes = [row for row, (line, _, _) in enumerate(lines) if line == CANADA_BASIS]
    if len(notes) != 1:
        return
    note = notes[0]
    starts = [index for index, (line, _, _) in enumerate(lines) if PAGE.fullmatch(line)]
    if not starts or starts[0] != 1 or lines[1][0] != "[Page 1]" or len(lines) < 4:
        return
    release = CANADA_RELEASE.fullmatch(lines[2][0])
    _, separator, date = lines[3][0].partition(" Eastern time in ")
    if release is None or not separator or not date.startswith("The Daily, "):
        return
    release_heading = date.rstrip(".")
    pages = list(zip(starts, starts[1:] + [len(lines)]))
    if not any(start + 2 < note < end and lines[start + 1][0] == release_heading
               and any(line == "Note to readers" for line, _, _ in lines[start + 2:note])
               for start, end in pages):
        return
    observations = []
    for start, end in pages:
        if start <= note < end:
            continue
        # These are the two absolute monthly columns of Table 1. The remaining
        # columns are marked as standard error and changes, including on its continuation.
        if (end - start < 8 or lines[start + 1][0] != release_heading
                or lines[start + 2][0] not in ("Table 1", "Table 1 - continued")):
            continue
        heading = start + 3
        if lines[heading][0] != CANADA_TABLE or lines[heading + 2][0] != "Standard error":
            continue
        months = CANADA_COLUMNS.fullmatch(lines[heading + 1][0])
        years = CANADA_YEARS.fullmatch(lines[heading + 3][0])
        if months is None or years is None or (months[2], years[2]) != release.groups():
            continue
        dates = [month_key(month, year) for month, year in zip(months.groups(), years.groups())]
        earlier, later = [int(year) * 12 + int(month) for year, month in (date.split("-") for date in dates)]
        if later != earlier + 1:
            continue
        group = None
        for row in range(heading + 4, end):
            line = lines[row][0]
            if line.startswith("Table "):
                break
            cells = line.split("\t")
            if len(cells) != 8:
                group = row if line in CANADA_GROUPS else None
                continue
            if group is None or cells[0] != "Unemployment rate":
                continue
            for date, cell in zip(dates, cells[1:3]):
                if re.fullmatch(NUMBER, cell):
                    observations.append((Fact(CANADA_GROUPS[lines[group][0]], "month", date, Decimal(cell)),
                                         (note, heading, heading + 1, heading + 3, group, row)))
    locations = {(fact.topic, fact.date) for fact, _ in observations}
    if len(locations) == len(observations) == 2 * len(CANADA_GROUPS):
        yield from observations


def facts(text, lines):
    if text.startswith(HTML):
        if len(lines) > 1 and ENERGY_TITLE.fullmatch(lines[1][0]):
            return list(energy_html(lines))
        return list(traffic_html(lines))
    heading = " ".join(line[0] for line in lines[:18])
    if re.search(r"\bDOT HS 813 [0-9]{3}\b", heading):
        return list(traffic_pdf(lines))
    if len(lines) > 2 and CANADA_RELEASE.fullmatch(lines[2][0]):
        return list(canada_pdf(lines))
    if "Work-related fatal injuries" in heading and "Great Britain" in heading:
        return list(workplace_pdf(lines))
    return []


def excerpt(lines, location):
    if isinstance(location, int):
        return lines[location]
    row, col = location
    line, start, _ = lines[row]
    cells = line.split("\t")
    start += sum(len(cell.encode()) + 1 for cell in cells[:col])
    return cells[col], start, start + len(cells[col].encode())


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
                      if (fact.topic, fact.period, fact.date) == (requested.topic, requested.period, requested.date)]
        if len(applicable) > 1:
            return None
        if applicable and applicable[0][0] == requested:
            matches.append((index, roles, lines, applicable[0][1]))
    if len(matches) != 1:
        return None

    index, roles, lines, rows = matches[0]
    label = {"en": ("Initial", "Current"), "ja": ("初回", "現行"), "zh": ("初版", "当前版")}[language][0 if roles[0] else 1]
    excerpts = sorted((excerpt(lines, row) for row in rows), key=lambda snippet: snippet[1])
    if sum(end - start for _, start, end in excerpts) > 1024:
        return None
    return GroundedEvidence("\n".join(text for text, _, _ in excerpts), label,
                            tuple((index, start, end) for _, start, end in excerpts))
