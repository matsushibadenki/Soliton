"""Verify annual rates whose reporting year and calculation basis are in notes."""

from dataclasses import dataclass
from decimal import Decimal
import re

from context_passages import GroundedEvidence, UNSUPPORTED_EVIDENCE, native_ids, span_codes


METRIC_NAMES = {
    "birth": ("crude birth rate", "birth rate", "births relative to population", "出生率", "粗出生率",
              "人口に対する出生の割合", "常住人口出生率", "相对人口的出生频率"),
    "death": ("crude death rate", "crude mortality rate", "unadjusted mortality", "死亡率", "粗死亡率",
              "年齢調整なしの死亡率", "未按年龄调整的死亡率"),
    "standardized": ("standardised death rate", "standardized death rate", "age-adjusted mortality",
                     "年齢調整死亡率", "年齢構成を補正した死亡率", "年龄标准化死亡率", "按年龄结构校正的死亡率"),
    "infant": ("infant mortality rate", "deaths before age one", "乳児死亡率", "1歳未満の死亡の割合",
               "婴儿死亡率", "未满一岁的死亡率"),
    "natural": ("rate of natural change", "population change from births and deaths", "自然増減率",
                "出生と死亡の差による人口増減率", "人口自然增长率", "出生与死亡之差形成的人口自然变动率"),
    "marriage": ("crude marriage rate", "marriage rate", "marriages relative to population",
                 "婚姻率", "人口に対する婚姻の割合", "结婚率", "相对人口的结婚频率"),
    "divorce": ("crude divorce rate", "divorce rate", "divorces relative to population",
                "離婚率", "人口に対する離婚の割合", "离婚率", "相对人口的离婚频率"),
}
METRICS = {alias: name for name, aliases in METRIC_NAMES.items() for alias in aliases}
METRIC = "(?:" + "|".join(map(re.escape, sorted(METRICS, key=len, reverse=True))) + ")"
UNIT_NAMES = {
    "residents": "population", "people": "population", "population": "population",
    "人口": "population", "居民": "population", "常住人口": "population",
    "standard population": "standard", "標準人口": "standard", "标准人口": "standard",
    "live births": "births", "出生": "births", "活产": "births",
    "households": "households", "世帯": "households", "住户": "households",
}
BASE = r"(?P<base>[1-9][0-9]{0,7}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})"
EN_UNIT = rf"per {BASE} (?P<basis>standard population|residents|people|population|live births|households)"
JA_UNIT = rf"(?P<basis>標準人口|人口|出生|世帯){BASE}(?:人)?当たり"
ZH_UNIT = rf"每{BASE}(?:名|人)?(?P<basis>标准人口|常住人口|居民|人口|活产|住户)"
UNITS = tuple(map(re.compile, (EN_UNIT, JA_UNIT, ZH_UNIT)))
VALUE = r"(?P<value>[+\-−△]?[0-9]{1,12}(?:\.[0-9]{1,7})?)"
YEAR = r"(?P<year>(?:19|20|21)[0-9]{2})"
YEAR_CUE = re.compile(rf"(?<![0-9]){YEAR}(?![0-9])")
METRIC_CUE = re.compile(METRIC)
Q_METRIC = rf"(?P<metric>{METRIC})"
QUERIES = tuple(map(re.compile, (
    rf"{Q_METRIC} (?:of|was) {VALUE} {EN_UNIT} in {YEAR}",
    rf"{VALUE} {EN_UNIT} for {Q_METRIC} in {YEAR}",
    rf"{YEAR}年の{Q_METRIC}が{JA_UNIT}\s*{VALUE}",
    rf"{VALUE}\s*\({JA_UNIT}\)を{YEAR}年の{Q_METRIC}として(?:記載した)?",
    rf"{YEAR}年{Q_METRIC}为{VALUE}\s*\({ZH_UNIT}\)",
    rf"{Q_METRIC}在{YEAR}年为{VALUE}\s*\({ZH_UNIT}\)",
)))
MARK = r"(?P<mark>\[[a-z0-9]{1,8}\]|\([a-z0-9]{1,8}\)|〔[a-z0-9]{1,8}〕|※[0-9]{1,8})"
METRIC_LINE = re.compile(rf"^{Q_METRIC}(?=\s*(?::|\[|\(|〔|※))")
OBSERVATIONS = tuple(map(re.compile, (
    rf"{Q_METRIC}\s*{MARK}\s*:\s*{VALUE}",
    rf"{Q_METRIC}\s*:\s*{VALUE}\s*{MARK}",
)))
NOTE = re.compile(rf"{MARK}\s*(?P<key>[^:]+?)\s*:\s*(?P<content>.+)")
YEAR_KEYS = {"reference year", "reporting year", "集計年", "統計年", "统计年份", "报告年份"}
UNIT_KEYS = {"rate basis", "denominator", "分母", "単位", "计量基准", "分母口径"}
EDITION_BASIS = {
    "人口千対": ("population", 1000),
    "出生千対": ("births", 1000),
    "‰(以常住人口为分母)": ("population", 1000),
}


@dataclass(frozen=True)
class Rate:
    basis: str
    base: int
    value: Decimal
    year: str


def number(text):
    return Decimal(text.replace("−", "-").replace("△", "-"))


def basis(match):
    return UNIT_NAMES[match["basis"]], int(match["base"].replace(",", ""))


def read_source(source, metric, normalize):
    rows = []
    notes = {}
    offset = 0
    for line in source.splitlines(keepends=True):
        trimmed = line.strip()
        normalized = normalize(trimmed)
        if UNSUPPORTED_EVIDENCE.search(normalized):
            return None
        start = offset + len(line[:len(line) - len(line.lstrip())].encode())
        span = (start, start + len(trimmed.encode()))
        offset += len(line.encode())
        row = next((match for pattern in OBSERVATIONS if (match := pattern.fullmatch(normalized))), None)
        if row is not None and METRICS[row["metric"]] == metric:
            rows.append((row, span))
        elif note := NOTE.fullmatch(normalized):
            notes.setdefault(note["mark"], []).append((note["key"], note["content"], span))
        elif (candidate := METRIC_LINE.match(normalized)) and METRICS[candidate["metric"]] == metric:
            return None

    if len(rows) != 1:
        return None
    (row, row_span), = rows
    linked = notes.get(row["mark"], ())
    # The reference marker must identify exactly one year and one rate basis.
    # An unrecognized condition attached to that marker is also ambiguous.
    if len(linked) != 2:
        return None
    periods = [(content, span) for key, content, span in linked if key in YEAR_KEYS]
    bases = [(content, span) for key, content, span in linked if key in UNIT_KEYS]
    if len(periods) != 1 or len(bases) != 1:
        return None

    (year, year_span), = periods
    (unit_text, basis_span), = bases
    if YEAR_CUE.fullmatch(year) is None:
        return None
    unit_basis = EDITION_BASIS.get(unit_text)
    if unit_basis is None:
        unit = next((match for pattern in UNITS if (match := pattern.fullmatch(unit_text))), None)
        if unit is None:
            return None
        unit_basis = basis(unit)
    group, scale = unit_basis
    return Rate(group, scale, number(row["value"]), year), sorted((row_span, year_span, basis_span))


def annual_evidence(text, entries, field, normalize):
    if not YEAR_CUE.search(text) or not METRIC_CUE.search(text):
        return None
    question = next((match for pattern in QUERIES if (match := pattern.fullmatch(text))), None)
    if question is None or len(entries) != 2:
        return set()

    metric = METRICS[question["metric"]]
    group, scale = basis(question)
    requested = Rate(group, scale, number(question["value"]), question["year"])
    matches = []
    for index, (_, source) in enumerate(entries):
        found = read_source(source, metric, normalize)
        if found is None:
            return set()
        rate, ranges = found
        if (rate.year == requested.year and rate.basis == requested.basis
                and rate.value * requested.base == requested.value * rate.base):
            matches.append((index, ranges))
    if len(matches) != 1:
        return set()

    index, ranges = matches[0]
    source = entries[index][1]
    label = field.fullmatch(source.rstrip().splitlines()[-1].strip())
    if label is None or span_codes(source, field) != {label[1]} or native_ids(source) is not None:
        return set()
    if sum(end - start for start, end in ranges) > 1024:
        return set()
    raw = source.encode()
    evidence = "\n".join(raw[start:end].decode() for start, end in ranges)
    return GroundedEvidence(evidence, label[1], tuple((index, start, end) for start, end in ranges))
