"""Verify bounded statistical claims against record-labelled source excerpts."""

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from context_annual import annual_evidence
from context_passages import GroundedEvidence, UNSUPPORTED_EVIDENCE, native_ids, span_codes


NUMBER = r"(?P<value>[0-9]{1,12}(?:\.[0-9]{1,6})?)"
PERCENT = r"\s*(?:%|percent\b)"
MONTH = r"(?P<month>january|february|march|april|may|june|july|august|september|october|november|december|1[0-2]|0?[1-9])"
MONTHLY_CHANGE = re.compile(r"\bmonth over month\b|前月比|环比")
MONTH_NUMBER = {name: i for i, name in enumerate(
    "january february march april may june july august september october november december".split(), 1
)}
DIRECTION = (
    r"(?P<up>increased?|rose|rise|上昇(?:した)?|上がった|上涨|上升)"
    r"|(?P<down>decreased?|fell|drop|低下(?:した)?|下がった|下降|下跌)"
)
DIRECTION = f"(?:{DIRECTION})"
SHELTER_EN = r"(?:shelter index|housing costs? index|index for (?:housing|shelter) costs)"
SHELTER_JA = r"(?:住居費指数|住まいにかかる費用の指数)"
SHELTER_ZH = r"(?:居住成本指数|住房成本指数)"
UNEMPLOYMENT_EN = r"(?:unemployment rate|jobless share of the labo[u]?r force)"
UNEMPLOYMENT_JA = r"(?:完全失業率|失業率|職を探している失業者の割合)"
UNEMPLOYMENT_ZH = r"(?:劳动力失业比例|失业率)"
LARGE_INDUSTRY_EN = r"industrial (?:firms|enterprises) above the designated size"
LARGE_INDUSTRY_JA = r"一定規模以上の工業企業"
LARGE_INDUSTRY_ZH = r"(?:规上工业|规模以上工业|达到统计规模门槛的工业企业)"
OIL_EN = r"(?:crude|unrefined) oil"
OIL_JA = r"(?:原油|未精製の石油)"
OIL_ZH = r"(?:原油|未经炼制的石油)"
TONNE_SCALES = {
    "tonnes": Decimal(1), "million tonnes": Decimal(1000000), "million kilograms": Decimal(1000),
    "トン": Decimal(1), "万トン": Decimal(10000), "百万トン": Decimal(1000000), "百万キログラム": Decimal(1000),
    "吨": Decimal(1), "万吨": Decimal(10000), "百万吨": Decimal(1000000), "百万公斤": Decimal(1000),
}
EN_MASS = NUMBER + r" (?P<unit>million tonnes|million kilograms|tonnes)"
JA_MASS = NUMBER + r"\s*(?P<unit>百万キログラム|百万トン|万トン|トン)"
ZH_MASS = NUMBER + r"\s*(?P<unit>百万公斤|百万吨|万吨|吨)"
DELTA = r"[0-9]{1,4}(?:\.[0-9]{1,6})?"

# These patterns consume a complete claim. Unsupported comparators and
# additional qualifications cannot silently disappear during normalization.
FORMS = {
    "monthly_shelter_change": (
        rf"(?:the )?{SHELTER_EN} {DIRECTION} (?:by )?{NUMBER}{PERCENT}(?: in {MONTH}| month over month)",
        rf"a {NUMBER}{PERCENT} {DIRECTION} in the {SHELTER_EN}(?: in {MONTH})?",
        rf"(?:{MONTH}月(?:の|に))?{SHELTER_JA}[はが] ?(?:前月比 ?)?{NUMBER}{PERCENT}{DIRECTION}",
        rf"(?:{MONTH}月(?:份)? *,? *)?{SHELTER_ZH}(?:环比)?{DIRECTION}了?{NUMBER}{PERCENT}",
    ),
    "adjusted_unemployment_level": (
        rf"(?:the )?seasonally adjusted {UNEMPLOYMENT_EN} (?:was|is|of) {NUMBER}{PERCENT}(?: in {MONTH})?",
        rf"(?:the )?{UNEMPLOYMENT_EN} as {NUMBER}{PERCENT} after allowing for seasonal patterns",
        rf"(?:{MONTH}月の)?{UNEMPLOYMENT_JA}\s*\(季節調整値\)は\s*{NUMBER}{PERCENT}"
        rf"(?:と[、,]\s*前月に比べ\s*{DELTA}\s*ポイントの(?:上昇|低下))?",
        rf"(?:季節による変動をならした上で|季節変動を調整して)[、,]\s*{UNEMPLOYMENT_JA}を\s*{NUMBER}{PERCENT}",
        rf"(?:{MONTH}月(?:份)? *,? *)?经季节调整的{UNEMPLOYMENT_ZH}(?:为|是){NUMBER}{PERCENT}",
        rf"剔除季节波动后,\s*给出的{UNEMPLOYMENT_ZH}是{NUMBER}{PERCENT}",
    ),
    "monthly_crude_oil_output": (
        rf"{LARGE_INDUSTRY_EN} (?:extracted|produced) {EN_MASS} of {OIL_EN} (?:in {MONTH}|in a month)",
        rf"{LARGE_INDUSTRY_JA}が(?:{MONTH}月|1か月)に採掘した{OIL_JA}[はが]\s*{JA_MASS}",
        rf"{MONTH}月(?:份)? *,? *{LARGE_INDUSTRY_ZH}{OIL_ZH}产量{ZH_MASS}"
        rf"(?:,\s*同比(?:增长|下降){DELTA}%)?",
        rf"{LARGE_INDUSTRY_ZH},\s*(?:{MONTH}月(?:份)?|一个月)开采了{ZH_MASS}{OIL_ZH}",
    ),
}
FORMS = {name: tuple(map(re.compile, forms)) for name, forms in FORMS.items()}

SUBJECTS = {
    "monthly_shelter_change": re.compile(rf"\b{SHELTER_EN}\b|{SHELTER_JA}|{SHELTER_ZH}"),
    "adjusted_unemployment_level": re.compile(rf"\b{UNEMPLOYMENT_EN}\b|{UNEMPLOYMENT_JA}|{UNEMPLOYMENT_ZH}"),
    "monthly_crude_oil_output": re.compile(rf"\b{OIL_EN}\b|{OIL_JA}|{OIL_ZH}"),
}
EN_QUERY = re.compile(
    r"^(?:which|what) (?:release|bulletin|report|publication|record) (?:identifier|id|number)"
    r" (?:reports?|gives?|says?|lists?|states?)(?: that)? "
)
JA_QUERY = re.compile(r"(?:と(?:報告した|する|した|記載した))?資料の(?:識別)?番号は(?:何(?:ですか)?)?$")
ZH_QUERY = re.compile(r"哪份(?:公报|报告)(?:这么说,编号是多少|称|(?=给出的)|给出)")
ZH_NUMBER = re.compile(r"[。.!?, ]*请给出(?:记录)?编号$")


@dataclass(frozen=True)
class Claim:
    value: Decimal
    month: int | None


def normalize(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return text.rstrip(" .。?!")


def question_claim(question):
    text = normalize(question)
    if prefix := EN_QUERY.match(text):
        return text[prefix.end():]
    if suffix := JA_QUERY.search(text):
        return text[:suffix.start()].rstrip()
    if ZH_QUERY.search(text):
        text = ZH_NUMBER.sub("", text)
        # The reported clause may come before the request for its identifier.
        return ZH_QUERY.sub("", text).rstrip(" .。?,")
    return None


def read_claim(text, metric):
    for pattern in FORMS[metric]:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        tokens = match.groupdict()
        value = Decimal(tokens["value"])
        if unit := tokens.get("unit"):
            value *= TONNE_SCALES[unit]
        if value == 0 and (tokens.get("up") or tokens.get("down")):
            return None
        if tokens.get("down"):
            value = -value
        month = tokens.get("month")
        if month is not None:
            month = int(month) if month.isdecimal() else MONTH_NUMBER[month]
        return Claim(value, month)
    return None


def source_claim(source, metric):
    """Require a single interpretable line for the requested statistic."""
    selected = None
    offset = 0
    for line in source.splitlines(keepends=True):
        excerpt = line.strip()
        text = normalize(excerpt)
        if UNSUPPORTED_EVIDENCE.search(text):
            return None
        if SUBJECTS[metric].search(text):
            claim = read_claim(text, metric)
            if selected is not None or claim is None:
                return None
            if metric == "monthly_shelter_change" and claim.month is None and not MONTHLY_CHANGE.search(text):
                return None
            padding = len(line) - len(line.lstrip())
            start = offset + len(line[:padding].encode())
            selected = (claim, excerpt, start)
        offset += len(line.encode())
    return selected


def statistical_evidence(question, entries, field):
    """Resolve a supported statistic only when one labelled revision matches."""
    text = question_claim(question)
    if text is None:
        return None
    annual = annual_evidence(text, entries, field, normalize)
    if annual is not None:
        return annual
    metrics = [name for name, pattern in SUBJECTS.items() if pattern.search(text)]
    if not metrics:
        return None
    if len(metrics) != 1 or len(entries) != 2:
        return set()
    metric, = metrics
    requested = read_claim(text, metric)
    if requested is None:
        return set()

    matches = []
    for index, (_, source) in enumerate(entries):
        read = source_claim(source, metric)
        if read is None:
            return set()
        claim, excerpt, start = read
        if requested.month is not None and claim.month is None:
            return set()
        if claim.value == requested.value and (requested.month is None or claim.month == requested.month):
            matches.append((index, excerpt, start))
    if len(matches) != 1:
        return set()

    index, excerpt, start = matches[0]
    source = entries[index][1]
    label = field.fullmatch(source.rstrip().splitlines()[-1].strip())
    encoded = excerpt.encode()
    if label is None or span_codes(source, field) != {label[1]} or native_ids(source) is not None or len(encoded) > 1024:
        return set()
    return GroundedEvidence(excerpt, label[1], ((index, start, start + len(encoded)),))
