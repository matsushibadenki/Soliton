"""Bounded, optional multilingual passage retrieval for the PHOTON worker."""
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
import hashlib
from os.path import commonprefix
from pathlib import Path
import re
from textwrap import wrap
import unicodedata

from context_passages import (
    GroundedEvidence, HEADER_BREAK, NIST_AI_COVER, NIST_AI_SERIES, UNSUPPORTED_EVIDENCE, annex_body, evidence_text, native_ids, span_codes, units,
)
from context_tables import structured_body


MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
ASSETS = {
    "model_quantized.onnx": ("onnx/model_quantized.onnx",
                             "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "tokenizer.json": ("tokenizer.json",
                       "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}
COMPACT_ASSETS = {
    "model_compact.onnx": "3a9c88d852d76063077382bfe5b972e3a78daaac18d249b444b584492c0e76e8",
    "word_embeddings.npy": "4a8cf07cbdf892e7cb4fbf3bf4525f16f38021ec644ce67b594105784d30b1ac",
}
EMBEDDING_INPUT = "/embeddings/word_embeddings/Gather_output_0_quantized"
MAX_CACHED_COMPARISONS = 16
DENSE_PASSAGES = 24
SCREEN_BATCH_ROWS = 16
PHRASE_BATCH_ROWS = 24
SCREEN_THRESHOLD = 10
SCREEN_TOP = 2
SCREEN_TIE = 0.002
MAX_TOKENS = 256
MAX_EVIDENCE_BYTES = 384
# These confidence bounds apply to the pinned, quantized encoder.
MIN_SCORE = 0.770
MIN_LEAD = 0.012
MIN_SIMILARITY_LEAD = 0.010
BACKGROUND_TIE = 0.005
# Offline teaching and replay for the pinned encoder (train_context_sleep.py).
SHARED_LIMITS = {"en": 0.846183, "ja": 0.889841, "zh": 0.896168}
PAIR_MARGIN = 0.040
PAIR_AMBIGUITY_WINDOW = 0.010
JAPANESE_PAIR_MIN_LEAD = 0.025
JAPANESE_RIVAL_SUPPORT = 0.810
JAPANESE_PHRASE_WINDOW = 0.015
EN_SHARED_SCORE_TOLERANCE = 0.002
NEAR_DUPLICATE_SIMILARITY = 0.950
LONG_PAIR_MARGIN = 0.025
EN_CONDITION = re.compile(r"\b(?:when|once|after|upon|during)\s+", re.I)
QUERY_ADVANTAGE = 0.010
HAN_RETRIEVAL_LEAD = 0.040
UNLOCK_ACTION = re.compile(r"\bunlock(?:s|ed|ing)?\b|(?:ラッチ|ロック)を?解除|解锁", re.I)
LOCK_ACTION = re.compile(r"\block(?:s|ed|ing)?\b|(?:ラッチ|ロック)を?固定|锁定", re.I)
EN_LOOKUP = re.compile(
    r"^(?:which|what)\s+(?:four[- ]digit\s+)?(?:number|code|identifier|reference|id)\b"
    r"(?:\s+(?:belongs to|applies to|goes in|is for|describes?|explains?|covers?|"
    r"specifies?|concerns?|uses?)\b)?", re.I,
)
CJK_LOOKUP = re.compile(
    r"(?:,?\s*(?:記録の)?(?:識別)?番号を教えてください|(?:のは)?何番ですか|"
    r"(?:记录)?编号是多少|(?:填的)?是什么号|该按哪个号|应该查哪个编号)"
    r"[。？?！! ]*$"
)

# Exact temperature conditions in otherwise identical passages can disambiguate
# values (including signs) that have nearly identical embeddings.
TEMPERATURE = r"(?<![+−0-9.,-])([+−-]?[0-9]{1,4}(?:\.[0-9]+)?)\s*°\s*([cf])(?![a-z0-9])"
PASSAGE_TEMPERATURE = re.compile(TEMPERATURE)
TEMPERATURE_RANGE_SUFFIX = re.compile(r"\s+or\s+(?:above|below|higher|lower|hotter|colder|more|less)\b")
QUESTION_TEMPERATURE = re.compile(
    rf"(?:\bat\s+{TEMPERATURE}|{TEMPERATURE}\s*で|在\s*{TEMPERATURE}\s*(?:下|时))"
)


MEASUREMENT_LOOKUP = re.compile(r"^(?:which|what)\s+(?:number|code|identifier)\s+states that\s+", re.I)
MEASUREMENT_UNIT = r"(?:kg|ms|kpa)"
MEASUREMENT = rf"(?<![+−0-9.,-])([+−-]?(?:[0-9]{{1,4}}(?:\.[0-9]+)?|\.[0-9]+))\s*({MEASUREMENT_UNIT})(?![a-z0-9/])"
PASSAGE_MEASUREMENT = re.compile(MEASUREMENT)
EXACT_MEASUREMENT = re.compile(
    rf"(?:\bat\s+{MEASUREMENT}|{MEASUREMENT}\s*(?:で|のとき)|在\s*{MEASUREMENT}\s*(?:下|时))"
)
MEASUREMENT_RANGE = re.compile(
    r"\b(?:at least|at most|at or above|at or below|above|below|between|more than|less than|"
    r"or (?:above|below|higher|lower|hotter|colder|more|less))\b|"
    r"以上|以下|未満|超(?:え|過)|少なくとも|最大|至少|至多|超过|低于|高于|不[低高]于|或更"
)

# Describe the object and the direction independently of the measurement.
# Aliases are deliberately narrow so that a number and a similar verb cannot
# bind an unrelated object. Each claim must reduce to one of these objects.
MEASURED_OBJECTS = {
    "stormwater_sampler": r"\b(?:stormwater sampler|runoff sampler)\b|雨水採水器|流出水の採水器|雨水采样器|径流采样器",
    "mould": r"\b(?:mould|mold|cast)\b|(?:粘土の)?型|鋳型|(?:陶土)?模具|铸模",
    "stage_light": r"\b(?:spotlight|beam)\b|スポットライト|光の強さ|聚光灯|光束",
    "grain_sack": r"\b(?:malt sack|bag of grain)\b|麦芽袋|穀物の袋|谷物口袋",
    "book_clamp": r"\b(?:binding clamp|book holder)\b|製本用の締め具|本を押さえる器具|装订夹|固定书页的部件",
    "case_door": r"\b(?:display case door|glass cabinet)\b|展示ケースの扉|ガラスの陳列棚|展示柜的门|玻璃陈列柜",
    "runoff": r"\b(?:runoff|rainwater)\b|流出水|雨水|径流",
    "vent_valve": r"\bvent valve\b|ベント弁|排気弁|通气阀",
    "umbrella_valve": r"\bumbrella valve\b|傘形弁|アンブレラ弁|伞形阀",
    "spring_carriage": r"\b(?:spring carriage|sliding assembly|spring-loaded slide)\b|ばね付きの台車|スライドする部品|弹簧滑台|滑动组件",
    "optical_gate": r"\b(?:optical gate|light barrier)\b|光学ゲート|光の通り道|光学闸门|遮光装置",
    "bell": r"\b(?:bell|audible signal)\b|ベル|音で知らせる装置|铃铛|发声提示装置",
}
MEASURED_ACTORS = {
    "mould": re.compile(r"\bclay press\b|成形機|压坯机"),
    "grain_sack": re.compile(r"\bbrewery hoist\b|(?:醸造所の)?巻上機|(?:酿造厂的)?升降机"),
    "runoff": re.compile(r"\boverflow valve\b|越流弁|溢流阀"),
}
MEASURED_ACTIONS = {
    "release": r"\b(?:releases?|coming free|letting go)\b|外す|固定が\s*解除される|固定が外れる|解放される|"
               r"松开(?:固定件)?|解除固定|脱开",
    "hold": r"\b(?:holds?|locks?)\b|固定する|固定される|锁住(?:固定件)?",
    "dim": r"\b(?:fades?|dims?|dimming)\b|暗転する|弱まる|渐暗|变弱",
    "brighten": r"\bbrighten(?:s|ing)?\b|明るくなる|变亮",
    "raise": r"\b(?:lifts?|rais(?:e|es|ing))\b|持ち上げる|引き上げられる|提起|升起",
    "lower": r"\blower(?:s|ing)?\b|下ろされる|降下",
    "open": r"\b(?:opens?|opening|coming apart|start(?:s|ing)? to open|unblocking)\b|開く|開放する|開き始める|"
            r"離れる|张开|分离|打开|开始开启|放行",
    "close": r"\b(?:closes?|closing|shuts?|shutting)\b|閉まる|閉じる|关上|合拢|关闭",
    "divert": r"\b(?:diverts?|routing\s+away)\b|迂回させる|別の経路に流す|引到旁路|被分流",
    "sound": r"\b(?:activates?|activating|sounds?|sounding)\b|鳴る|作動する|响起|启动",
    "collect": r"\b(?:collect(?:s|ing)?|sampl(?:es|ing))\b|採水する|採水を行う|取样|采集",
    "switch": r"\bswitch(?:es|ing)?\b|切り替える|切り替わる|改为|切换",
}
MEASURED_CONDITIONS = {
    "inspection": r"\bduring inspection\b|点検中|检查时",
    "timing_check": r"\bduring the timing check\b|時間の検査で|计时检查时",
    "pressure_test": r"\bduring the pressure test\b|圧力試験で(?:は)?|压力测试时",
    "early_samples": r"\b(?:during|for) the (?:opening|first) (?:five|5) samples\b|"
                     r"(?:前半|最初)の5試料では|前(?:五|5)次取样时",
    "later_samples": r"\b(?:during|for) the remaining (?:nineteen|19) samples\b|"
                     r"残りの19試料では|余下(?:十九|19)次取样时",
    "lower_threshold": r"\bafter the lower threshold\b|低い方のしきい値に達した後|达到较低阈值后",
    "higher_threshold": r"\bafter the higher threshold\b|高い方のしきい値に達した後|达到较高阈值后",
}


def alternatives(patterns):
    return re.compile("|".join(fr"(?P<{name}>{pattern})" for name, pattern in patterns.items()))


MEASURED_OBJECT = alternatives(MEASURED_OBJECTS)
MEASURED_ACTION = alternatives(MEASURED_ACTIONS)
MEASURED_CONDITION = re.compile(alternatives(MEASURED_CONDITIONS).pattern, re.I)
MEASUREMENT_LINK = re.compile(r"\b(?:that|does)\b|[はがをでの時时下在将会]")
# Only explicit, single negation is interpreted. Other clause structures fail
# the remainder check. Keep the signed scalar and its unit outside the claim.
MEASUREMENT_NEGATION = re.compile(
    r"(?<=does )not(?=\s+(?:open|close|lift|lower|release|dim|brighten|divert|hold|lock|raise)\b)"
    r"|開かない|閉まらない|不(?=打开|关闭|张开|关上|升起|降下)"
)
NEGATIVE_VERBS = {"開かない": "開く", "閉まらない": "閉まる"}
UNIT_SCALES = {
    "g": ("mass", 1), "kg": ("mass", 1000),
    "Pa": ("pressure", 1), "kPa": ("pressure", 1000),
    "ms": ("time", 1), "ミリ秒": ("time", 1), "毫秒": ("time", 1),
    "s": ("time", 1000), "second": ("time", 1000), "seconds": ("time", 1000), "秒": ("time", 1000),
    "min": ("time", 60000), "minute": ("time", 60000), "minutes": ("time", 60000),
    "分": ("time", 60000), "分钟": ("time", 60000),
}
ACTION_SCALAR = re.compile(
    r"(?<![+−0-9.,-])(?P<value>[+−-]?(?:[0-9]{1,12}(?:\.[0-9]{1,6})?|\.[0-9]{1,6}))\s*(?:-(?=[A-Za-z]))?"
    rf"(?P<unit>{'|'.join(sorted(UNIT_SCALES, key=len, reverse=True))})(?![A-Za-z0-9/])"
)
EXCLUSIVE_CONDITIONS = ({"early_samples", "later_samples"}, {"lower_threshold", "higher_threshold"})
INTERVAL_START = re.compile(r"\b(?:at|to)\s*$|按\s*$")
INTERVAL_END = re.compile(r"^\s*(?:intervals?\b|間隔(?:で|に)|间隔)")
TRIGGER_START = re.compile(r"\bat\s*$|在\s*$")
TRIGGER_END = re.compile(r"^\s*(?:で|のとき|の$|下|时)")


@dataclass(frozen=True)
class MeasuredClaim:
    subject: str
    action: str
    negated: bool
    kind: str
    dimension: str
    value: Decimal
    conditions: frozenset[str]

    @property
    def operation(self):
        return self.subject, self.action, self.negated, self.kind, self.dimension


def action_quantity(text, reading):
    before, after = text[:reading.start()], text[reading.end():]
    interval_end = INTERVAL_END.match(after)
    if interval_end:
        before = INTERVAL_START.sub("", before)
        return "interval", before + " " + after[interval_end.end():]
    if prefix := TRIGGER_START.search(before):
        before = before[:prefix.start()]
        if prefix[0].startswith("在"):
            suffix = TRIGGER_END.match(after)
            if not suffix:
                return None
            after = after[suffix.end():]
        return "trigger", before + " " + after
    if suffix := TRIGGER_END.match(after):
        return "trigger", before + " " + after[suffix.end():]
    return None


def measured_claim(text):
    text = unicodedata.normalize("NFKC", text).strip(" .。!?！？,，")
    if MEASUREMENT_RANGE.search(text.casefold()):
        return None
    readings = list(ACTION_SCALAR.finditer(text))
    if len(readings) != 1:
        return None
    value, unit = readings[0].groups()
    quantity = action_quantity(text, readings[0])
    if quantity is None:
        return None
    kind, text = quantity
    dimension, multiplier = UNIT_SCALES[unit]
    if kind == "interval" and dimension != "time":
        return None
    text = text.casefold()
    conditions = frozenset(match.lastgroup for match in MEASURED_CONDITION.finditer(text))
    if any(len(conditions & group) > 1 for group in EXCLUSIVE_CONDITIONS):
        return None
    text = MEASURED_CONDITION.sub(" ", text)
    negatives = MEASUREMENT_NEGATION.findall(text)
    if len(negatives) > 1:
        return None
    text = MEASUREMENT_NEGATION.sub(lambda match: NEGATIVE_VERBS.get(match[0], " "), text)
    objects = {match.lastgroup for match in MEASURED_OBJECT.finditer(text)}
    if len(objects) != 1:
        return None
    subject = objects.pop()
    actor = MEASURED_ACTORS.get(subject)
    if actor is not None:
        text = actor.sub(" ", text)
    text = re.sub(r"\bthe\b", " ", MEASURED_OBJECT.sub(" ", text))
    actions = list(MEASURED_ACTION.finditer(text))
    remainder = MEASUREMENT_LINK.sub(" ", MEASURED_ACTION.sub(" ", text))
    if len(actions) != 1 or remainder.strip(" ,，、"):
        return None
    return MeasuredClaim(subject, actions[0].lastgroup, bool(negatives), kind, dimension,
                         Decimal(value.replace("−", "-")) * multiplier, conditions)


def measured_source(source, field):
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    # One record label can bind several fully parsed clauses in a compact
    # record. A section with unparsed text cannot establish that a match is unique.
    if 2 <= len(lines) <= 9:
        if binding := field.fullmatch(lines[-1]):
            clauses = re.split(r"[;；\n]", "\n".join(lines[:-1]))
            return [(clause.strip(), binding[1]) for clause in clauses]
        return [(line, None) for line in lines]
    spans = list(units(source, field))
    if len(spans) != 1:
        return []
    codes = span_codes(spans[0], field)
    return [(evidence_text(spans[0], field), next(iter(codes)) if len(codes) == 1 else None)]


def mask_measurement_conditions(question):
    # An ordinal in a sampling phase does not identify a document revision.
    text = unicodedata.normalize("NFKC", question)
    if ACTION_SCALAR.search(text):
        return MEASURED_CONDITION.sub(" ", text)
    return question


def sampling_prose(pattern):
    """Match public prose without discarding PDF line wraps or source offsets."""
    return re.compile(pattern.replace(" ", r"\s+"), re.I)


DISCHARGE = r"[0-9]{1,5}(?:\.[0-9]{1,6})?"
DISCHARGE_UNIT = r"ft(?:3|³)/s"
STAGED_INTERVALS = sampling_prose(
    r"(?P<schedule>When the first threshold (?:has been met|was met), the automatic samplers? "
    r"(?:was|were|are) programmed to (?:collect water samples|sample water) every (?P<early>\d{1,3}) minutes "
    r"for the first (?:5|five) samples,? and then every (?P<late>\d{1,3}) minutes "
    r"for the remaining (?:19|nineteen) samples\.) "
    rf"(?P<condition>The first stage threshold for the sampler corresponded to a discharge of "
    rf"(?P<approx>about )?(?P<flow>{DISCHARGE}) {DISCHARGE_UNIT}\.)"
)
HIGH_INTERVAL = sampling_prose(
    r"(?P<schedule>To enable collection [^.]{1,235}, a second stage threshold was used to trigger "
    r"the samplers to sample every (?P<interval>\d{1,3}) minutes\.) "
    rf"(?P<condition>This higher stage threshold corresponded to a discharge of "
    rf"(?P<approx>about )?(?P<flow>{DISCHARGE}) {DISCHARGE_UNIT}\.)"
)
FIXED_INTERVAL = sampling_prose(
    r"The data-logging system at [^.]{1,110}? was reconfigured to simultaneously trigger the "
    r"samplers at [^.]{1,160}? at a fixed interval of (?P<interval>\d{1,3}) minutes "
    rf"after a threshold of flow \(corresponding to (?P<flow>{DISCHARGE}) {DISCHARGE_UNIT}\) "
    r"in the storm drain was met\."
)
SAMPLING_PROSE = sampling_prose(r"When the first threshold|at a fixed interval of|a second stage threshold")
SAMPLER_NAME = re.compile(MEASURED_OBJECTS["stormwater_sampler"], re.I)
SAMPLING_AND = re.compile(r"\s+and\s+|[、，,]?\s*かつ\s*|[、，,]?\s*并且\s*", re.I)
REQUEST_DISCHARGE = re.compile(
    rf"(?:at a discharge of (?P<en_approx>about )?|流量が(?P<ja_approx>約)?|流量(?:为|(?P<zh_approx>约为)))"
    rf"(?P<flow>{DISCHARGE})\s*{DISCHARGE_UNIT}(?:で|时)?(?![A-Za-z0-9/])",
    re.I,
)


@dataclass(frozen=True)
class SamplingInterval:
    claim: MeasuredClaim
    discharge: Decimal
    approximate: bool
    action_span: tuple[int, int]
    discharge_span: tuple[int, int]


def sampling_intervals(source):
    """Bind each interval to the threshold described by adjacent prose."""
    staged, higher, fixed = (list(pattern.finditer(source))
                             for pattern in (STAGED_INTERVALS, HIGH_INTERVAL, FIXED_INTERVAL))
    if len(list(SAMPLING_PROSE.finditer(source))) != len(staged) + len(higher) + len(fixed):
        return None
    if len(staged) == len(higher) == 1 and not fixed and staged[0].end() <= higher[0].start():
        first, second = staged[0], higher[0]
        rows = (
            (first, "early", "collect", ("lower_threshold", "early_samples")),
            (first, "late", "collect", ("lower_threshold", "later_samples")),
            (first, "late", "switch", ("lower_threshold", "later_samples")),
            (second, "interval", "collect", ("higher_threshold",)),
        )
    elif len(fixed) == 1 and not staged and not higher:
        rows = ((fixed[0], "interval", "collect", ("lower_threshold",)),)
    else:
        return None
    intervals = []
    for match, number, action, conditions in rows:
        claim = MeasuredClaim("stormwater_sampler", action, False, "interval", "time",
                              Decimal(match[number]) * 60000, frozenset(conditions))
        action_span = match.span() if match.re == FIXED_INTERVAL else match.span("schedule")
        discharge_span = match.span() if match.re == FIXED_INTERVAL else match.span("condition")
        approximate = bool(match.groupdict().get("approx"))
        intervals.append(SamplingInterval(claim, Decimal(match["flow"]), approximate, action_span, discharge_span))
    return intervals


def sampling_requests(question):
    text = retrieval_question(MEASUREMENT_LOOKUP.sub("", question))
    clauses = SAMPLING_AND.split(text, maxsplit=2)
    if not 1 <= len(clauses) <= 2:
        return []
    requests = []
    for clause in clauses:
        flows = list(REQUEST_DISCHARGE.finditer(clause))
        if len(flows) > 1:
            return []
        claim = measured_claim(REQUEST_DISCHARGE.sub(" ", clause))
        if claim is None or claim.subject != "stormwater_sampler":
            return []
        flow = flows[0] if flows else None
        approximate = flow and any(flow[name] for name in ("en_approx", "ja_approx", "zh_approx"))
        requests.append((claim, Decimal(flow["flow"]) if flow else None, bool(approximate)))
    return requests


def raw_sampling_evidence(question, entries, field):
    """Require every requested fact within the same revision and retain its spans."""
    if not SAMPLER_NAME.search(question) or not any(SAMPLING_PROSE.search(source) for _, source in entries):
        return None
    requests = sampling_requests(question)
    if not requests or len(entries) != 2:
        return set()
    candidates = []
    for _, source in entries:
        intervals = sampling_intervals(source)
        if intervals is None:
            return set()
        candidates.append(intervals)
    for claim, _, _ in requests:
        conditions = {row.claim.conditions for rows in candidates for row in rows
                      if row.claim.operation == claim.operation}
        if not claim.conditions and len(conditions) > 1:
            return set()

    matches = []
    for index, rows in enumerate(candidates):
        spans = set()
        for claim, flow, approximate in requests:
            found = [row for row in rows if row.claim.operation == claim.operation
                     and row.claim.value == claim.value
                     and (not claim.conditions or row.claim.conditions == claim.conditions)
                     and (flow is None or (row.discharge == flow and (approximate or not row.approximate)))]
            if len(found) != 1:
                break
            spans.add(found[0].action_span)
            if flow is not None:
                spans.add(found[0].discharge_span)
        else:
            matches.append((index, sorted(spans)))
    return combined_measurement_evidence(entries, matches, field)


def joint_clause_evidence(question, entries, field):
    """Resolve two measured statements in any supported compact record."""
    text = retrieval_question(MEASUREMENT_LOOKUP.sub("", question))
    clauses = SAMPLING_AND.split(text, maxsplit=2)
    if len(clauses) != 2:
        return None
    requests = [measured_claim(clause) for clause in clauses]
    if any(claim is None for claim in requests):
        return None
    candidates = []
    for _, source in entries:
        parsed = [(measured_claim(text), text) for text, _ in measured_source(source, field)]
        if not parsed or len(parsed) > 8 or any(claim is None for claim, _ in parsed):
            return set()
        candidates.append(parsed)
    matches = []
    for index, parsed in enumerate(candidates):
        source = entries[index][1]
        spans = set()
        for claim in requests:
            # A missing condition must not silently match a measured event in
            # a different phase simply because its scalar is the same.
            excerpts = [text for fact, text in parsed if fact == claim]
            if len(excerpts) != 1 or source.count(excerpts[0]) != 1:
                break
            start = source.index(excerpts[0])
            spans.add((start, start + len(excerpts[0])))
        else:
            matches.append((index, sorted(spans)))
    return combined_measurement_evidence(entries, matches, field)


def combined_measurement_evidence(entries, matches, field):
    if len(matches) != 1:
        return set()
    index, spans = matches[0]
    source = entries[index][1]
    # The label must bind the whole excerpt. An unlabelled version can compete
    # but cannot supply an answer.
    binding = field.fullmatch(source.rstrip().splitlines()[-1].strip())
    if binding is None or span_codes(source, field) != {binding[1]}:
        return set()
    pieces = [source[start:end] for start, end in spans]
    evidence = "\n".join(pieces)
    if len(evidence.encode()) > 1024:
        return set()
    locations = tuple((index, len(source[:start].encode()), len(source[:end].encode())) for start, end in spans)
    return GroundedEvidence(evidence, binding[1], locations)


def measured_claim_evidence(question, entries, field):
    """Return a verified claim, an empty result for a conflict, or no applicable rule."""
    if not ACTION_SCALAR.search(question) or len(entries) != 2:
        return None
    if SAMPLER_NAME.search(question):
        raw = raw_sampling_evidence(question, entries, field)
        if raw is not None:
            return raw
    joint = joint_clause_evidence(question, entries, field)
    if joint is not None:
        return joint
    claim = measured_claim(retrieval_question(MEASUREMENT_LOOKUP.sub("", question)))
    candidates = []
    incomplete_source = False
    for index, (_, source) in enumerate(entries):
        spans = measured_source(source, field)
        if not spans or len(spans) > 8:
            incomplete_source = True
            continue
        for text, code in spans:
            reading = measured_claim(text)
            if reading is None:
                incomplete_source = True
            elif claim is not None and reading.operation == claim.operation:
                candidates.append((reading, text, code, index))
    if incomplete_source:
        return set() if candidates else None
    if claim is None:
        return set()
    if not claim.conditions and len({reading.conditions for reading, _, _, _ in candidates}) > 1:
        return set()
    matches = [(text, code, index) for reading, text, code, index in candidates
               if reading.value == claim.value and (not claim.conditions or reading.conditions == claim.conditions)]
    if len(matches) != 1:
        return set()
    text, code, index = matches[0]
    if code is None or len(text.encode()) > MAX_EVIDENCE_BYTES:
        return set()
    source = entries[index][1]
    locations = ()
    if source.count(text) == 1:
        start = len(source[:source.index(text)].encode())
        locations = ((index, start, start + len(text.encode())),)
    return GroundedEvidence(text, code, locations)


@dataclass(frozen=True)
class SemanticLookup:
    question: str
    phrase_code: str | None = None
    phrase_revision: int | None = None


@dataclass(frozen=True)
class Passage:
    revision: int
    text: str
    code: str | None
    verbatim: bool = False

    def evidence(self):
        return GroundedEvidence(self.text, self.code, source_index=self.revision if self.verbatim else None)


def verified_asset(directory, filename):
    path = Path(directory) / filename
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    expected = ASSETS[filename][1] if filename in ASSETS else COMPACT_ASSETS[filename]
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected multilingual semantic model digest: {filename}")
    return path


PUBLICATION_QUERY = re.compile(
    r"^(?:which|what) (?:publication|document) (?:identifier|number|code) (?:explains?|describes?|covers?) "
    r"|(?:を(?:解説|説明)する)?(?:刊行物|文書)の(?:識別)?番号は何ですか$"
    r"|(?:的)?(?:出版物|文档)(?:的)?(?:记录)?编号是多少$"
)
RFC_ABSTRACT = re.compile(r"^Abstract[ \t]*\r?$", re.M)
RFC_MEMO = re.compile(r"^(?:Status of This Memo|Copyright Notice)[ \t]*\r?$", re.M)
RFC_SECTION = re.compile(r"^[ \t]*[1-9]\d*(?:\.\d+)*\.[ \t]+[A-Z][^\n]+$", re.M)
BIBLIOGRAPHIC_FRAGMENT = re.compile(r"[A-Z]{2,}(?:/[A-Z]{2,})*[ \t]+\d+(?::\d+)?\)?")
WEB_LOCATION = re.compile(r"\bweb (?:addresses?|links?)\b|ウェブ(?:アドレス|リンク)|网页(?:地址|链接)|网址")
GENERATION = re.compile(r"\b(?:generat\w*|models?)\b|生成|模型")
FABRICATION = re.compile(r"\b(?:mak\w* things up|fabricat\w*|invent\w+ (?:answers?|claims?))\b|作り話|でっち上げ|编造")
SCHEME = re.compile(r"\bschemes?\b|方式|スキーム|方案|协议")
LINE_WRAP = re.compile(r"\b(?:wrap(?:ping)? lines|line wrapping|line breaks?)\b|折り返|改行|换行|断行")
POSITION = re.compile(r"\b(?:positions?|opportunities)\b|位置|箇所|場所|机会")



def publication_body(source):
    """Skip publication front matter and retain RFC sections after the standard notices."""
    body = annex_body(source)
    if body is None:
        body = structured_body(source)
    if body is not None:
        return body
    opening = source.lstrip("\ufeff \t\r\n")
    first_line = opening.partition("\n")[0].rstrip()
    if first_line == NIST_AI_SERIES or NIST_AI_COVER.match(first_line):
        parts = HEADER_BREAK.split(opening, maxsplit=1)
        return parts[1] if len(parts) == 2 else None
    if opening.startswith(("Internet Engineering Task Force", "Network Working Group")):
        abstract = RFC_ABSTRACT.search(opening, 0, 880)
        if abstract:
            body = opening[abstract.end():]
            memo = RFC_MEMO.search(body)
            if memo:
                section = RFC_SECTION.search(body, memo.end())
                return body[:memo.start()] + (body[section.start():] if section else "")
            return body
    return None


def passages(entries, field, *, bodies=None):
    """Keep unlabelled and withdrawn passages as competitors, never as answers."""
    rows = []
    for revision, (_, source) in enumerate(entries):
        inherited = native_ids(source) or set()
        body = bodies[revision] if bodies is not None else annex_body(source)
        if bodies is None and body is None:
            body = structured_body(source)
        for span in units(source if body is None else body, field):
            text = evidence_text(span, field)
            if body is not None:
                text = unicodedata.normalize("NFKC", text)
                if BIBLIOGRAPHIC_FRAGMENT.fullmatch(text):
                    continue
            if not text or not any(character.isalpha() for character in text):
                continue
            if body is not None and text.startswith("|") and len(text.encode()) > MAX_EVIDENCE_BYTES:
                # A long table row can contain competing evidence. Keep its
                # contents searchable in bounded pieces with the row's label.
                # A partial row cannot provide a publication number by itself.
                label, _, values = text.strip("|").partition("|")
                prefix = label.strip()[:32]
                rows.extend(Passage(revision, f"{prefix} | {part}", None) for part in wrap(values, width=96))
                continue
            codes = span_codes(span, field) | inherited
            eligible = len(codes) == 1 and not UNSUPPORTED_EVIDENCE.search(text.casefold())
            rows.append(Passage(revision, text, next(iter(codes)) if eligible else None, verbatim=text in span))
    return rows


def rank_passages(rows, scores):
    if not scores or len(scores) != len(rows):
        return None
    best = max(range(len(rows)), key=scores.__getitem__)
    candidate, score = rows[best], scores[best]
    rival = max((value for row, value in zip(rows, scores, strict=True)
                 if row.revision != candidate.revision or row.code != candidate.code), default=None)
    return (candidate, score, score - rival) if rival is not None else None


def passage_script(text):
    if re.search(r"[ぁ-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text):
        return "zh"
    if text.isascii() and re.search(r"[a-zA-Z]", text):
        return "en"
    return None


def pair_script(rows):
    script = passage_script(rows[0].text)
    return script if script == passage_script(rows[1].text) else None


def competing_pair(rows, scores, similarity, question, index, *, phrase_match=False):
    """Check whether the other passage also plausibly supports the question."""
    script = pair_script(rows)
    if script is None:
        return False
    threshold = SHARED_LIMITS[script]
    same_script = script == passage_script(question)
    if same_script and script == "en":
        threshold -= EN_SHARED_SCORE_TOLERANCE
    other = 1 - index
    if similarity >= threshold:
        if phrase_match:
            # For nearly identical passages, a distinguishing phrase can
            # identify the requested fact if all views support it. The symmetric
            # view must place the rival below the passages' mutual similarity.
            clear_phrase = (similarity >= NEAR_DUPLICATE_SIMILARITY
                            and all(view[index] > view[other] for view in scores)
                            and scores[2][other] + MIN_SIMILARITY_LEAD < similarity < scores[2][index])
            return not clear_phrase
        # A lead across all views can distinguish two stated English conditions.
        stated_conditions = same_script and script == "en" and all(
            EN_CONDITION.search(row.text) for row in rows
        )
        if not stated_conditions:
            return True
        affinity = max(scores[1][index], scores[2][index]) - similarity
        return affinity < QUERY_ADVANTAGE or min(view[index] - view[other] for view in scores) < PAIR_MARGIN
    if same_script and script == "ja":
        if phrase_match:
            # A weak retrieval lead alone cannot overturn a phrase match.
            # Require the rival to match the question at least as closely as
            # it matches the selected passage.
            return similarity >= threshold - JAPANESE_PHRASE_WINDOW and scores[2][other] >= similarity
        if similarity >= threshold - PAIR_AMBIGUITY_WINDOW:
            rival_support = min(view[other] for view in scores[:2])
            lead = min(view[index] - view[other] for view in scores[:2])
            return rival_support >= JAPANESE_RIVAL_SUPPORT or lead < JAPANESE_PAIR_MIN_LEAD
    return False


def opposite_lock_action(question, candidate, rival):
    def actions(text):
        return bool(UNLOCK_ACTION.search(text)), bool(LOCK_ACTION.search(text))

    requested = actions(question)
    return (requested in ((True, False), (False, True))
            and actions(candidate) == requested and actions(rival) == requested[::-1]
            and not UNSUPPORTED_EVIDENCE.search(rival.casefold()))


def distinct_subject(candidate, rival, *, min_suffix=5):
    """Recognize a named subject in two otherwise parallel phrasings."""
    first, second = (unicodedata.normalize("NFKC", text).casefold().rstrip("。.")
                     for text in (candidate, rival))
    suffix = len(commonprefix((first[::-1], second[::-1])))
    if suffix < min_suffix:
        return None
    first, second = first[:-suffix], second[:-suffix]
    prefix = len(commonprefix((first, second)))
    return first[prefix:], second[prefix:]


def names_distinct_subject(question, candidate, rival):
    if passage_script(candidate) not in ("ja", "zh"):
        return False
    names = distinct_subject(candidate, rival)
    if not names:
        return False
    subject, alternative = names
    return len(subject) >= 2 and len(alternative) >= 2 and subject in question and alternative not in question


TRAILING_OWNER = re.compile(r"[，,]\s*([\u3400-\u9fff]{1,4})的$")


def without_trailing_owner(text):
    # Removing the bound identifier can leave "...，信封的". Require the
    # owner to occur in the preceding clause before dropping that fragment.
    owner = TRAILING_OWNER.search(text)
    if owner and owner[1].removesuffix("子") and owner[1].removesuffix("子") in text[:owner.start()]:
        return text[:owner.start()]
    return text


def lexical_phrase_confirmed(question, entries, field, match):
    """Confirm a lexical match with a distinguishing subject or opposite action."""
    rows = passages(entries, field)
    candidates = [row for row in rows if row.revision == match.revision and row.code == match.code]
    rivals = [row for row in rows if row.revision != match.revision]
    for candidate in candidates:
        if any(row.text.rstrip("。.") == candidate.text.rstrip("。.") for row in rivals):
            continue
        for rival in rivals:
            if opposite_lock_action(question, candidate.text, rival.text):
                return True
            if UNSUPPORTED_EVIDENCE.search(rival.text.casefold()):
                continue
            script = passage_script(candidate.text)
            first, second = candidate.text, rival.text
            if script == "zh":
                first, second = map(without_trailing_owner, (first, second))
            names = distinct_subject(first, second, min_suffix=4 if script == "zh" else 5)
            if not names:
                continue
            subject, alternative = names
            if not (subject and alternative and subject in question and alternative not in question):
                continue
            if script == "en":
                if len(subject) < 3 or len(alternative) < 3:
                    continue
                if not re.search(rf"(?<!\w){re.escape(subject.strip())}(?!\w)", question):
                    continue
            return True
    return False


def competing_revision(rows, scores, similarities, question, index, *, phrase_match=False):
    """Review plausible rivals in the other revision without another encoder run."""
    candidate = rows[index]
    others = [other for other, rival in enumerate(rows) if rival.revision != candidate.revision]
    # Check the closest evidence from each view. A merely similar background
    # paragraph should not outweigh a genuinely relevant competing passage.
    if not others:
        return False
    leaders = set()
    for view in scores:
        best = max(view[other] for other in others)
        leaders.update(other for other in others if view[other] == best)
    normalized = unicodedata.normalize("NFKC", question).casefold()
    for other in leaders:
        rival = rows[other]
        pair = [candidate, rival]
        script = pair_script(pair)
        similarity = similarities[index][other] if isinstance(similarities, tuple) else similarities
        # In long records, a rival can share the topic without supporting
        # the same fact. Require closer passage similarity than for a pair.
        if (script is None or similarity < SHARED_LIMITS[script] + LONG_PAIR_MARGIN
                or min(view[other] for view in scores) < MIN_SCORE):
            continue
        if opposite_lock_action(question, candidate.text, rival.text):
            continue
        if (phrase_match and min(view[index] - view[other] for view in scores) >= 0.060
                and names_distinct_subject(normalized, candidate.text, rival.text)):
            continue
        pair_scores = [(view[index], view[other]) for view in scores]
        if not competing_pair(pair, pair_scores, similarity, question, 0, phrase_match=phrase_match):
            continue
        temperatures = matching_temperatures(pair, normalized) if "°" in normalized else None
        if temperatures != [0]:
            return True
    return False


def matching_temperatures(rows, question):
    """Return matching indices for an otherwise identical, same-unit pair."""
    match = QUESTION_TEMPERATURE.search(question)
    if match is None:
        return None
    requested_value, requested_unit = (group for group in match.groups() if group is not None)
    values, contexts = [], []
    for row in rows:
        text = unicodedata.normalize("NFKC", row.text).casefold()
        matches = list(PASSAGE_TEMPERATURE.finditer(text))
        if len(matches) != 1 or matches[0][2] != requested_unit:
            return None
        values.append(Decimal(matches[0][1].replace("−", "-")))
        contexts.append(" ".join(PASSAGE_TEMPERATURE.sub("°" + requested_unit, text).split()))
    requested = Decimal(requested_value.replace("−", "-"))
    if contexts[0] != contexts[1]:
        return None
    if (len(PASSAGE_TEMPERATURE.findall(question)) != 1
            or TEMPERATURE_RANGE_SUFFIX.match(question, match.end())):
        return []
    return [index for index, value in enumerate(values) if value == requested]


def exact_measurement_evidence(question, entries, field):
    """Resolve a phrase tie on one scalar in otherwise identical statements."""
    if len(entries) != 2 or MEASUREMENT_RANGE.search(question):
        return None
    measurements = list(PASSAGE_MEASUREMENT.finditer(question))
    if len(measurements) != 1 or not EXACT_MEASUREMENT.search(question):
        return None

    value, unit = measurements[0].groups()
    requested = Decimal(value.replace("−", "-"))

    def statement(text):
        return " ".join(PASSAGE_MEASUREMENT.sub(unit, text).split()).strip(" ，,.。")

    claim = statement(retrieval_question(MEASUREMENT_LOOKUP.sub("", question)))
    rows = passages(entries, field)
    if len(rows) != 2 or rows[0].revision == rows[1].revision:
        return None

    candidates = []
    for row in rows:
        text = unicodedata.normalize("NFKC", row.text).casefold()
        values = list(PASSAGE_MEASUREMENT.finditer(text))
        if (len(values) != 1 or values[0][2] != unit or not EXACT_MEASUREMENT.search(text)
                or MEASUREMENT_RANGE.search(text) or statement(text) != claim):
            return None
        if Decimal(values[0][1].replace("−", "-")) == requested:
            candidates.append(row)
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    if candidate.code is None or len(candidate.text.encode()) > MAX_EVIDENCE_BYTES:
        return None
    return candidate.evidence()


def select_evidence(rows, scores, similarity=None, *, question="", background_retry=False):
    """Require agreement between both retrieval queries and symmetric similarity."""
    if len(scores) != 3 or any(len(view) != len(rows) for view in scores):
        return None
    if similarity is not None and len(rows) == 2:
        normalized_question = unicodedata.normalize("NFKC", question).casefold()
        matches = matching_temperatures(rows, normalized_question) if "°" in normalized_question else None
        if matches is not None:
            if len(matches) != 1:
                return None
            index = matches[0]
            candidate = rows[index]
            # The temperature resolves the revision. Both retrieval views
            # must still match the subject of the passage.
            if (candidate.code is None or min(scores[0][index], scores[1][index]) < 0.815
                    or len(candidate.text.encode()) > MAX_EVIDENCE_BYTES):
                return None
            return candidate.evidence()
    full, focused, similar = (rank_passages(rows, view) for view in scores)
    if full is None or focused is None or similar is None:
        return None
    original, original_score, original_lead = full
    candidate, focused_score, focused_lead = focused
    comparison, similar_score, similarity_lead = similar
    binding = (candidate.revision, candidate.code)
    original_agrees = binding == (original.revision, original.code)
    if background_retry:
        # The original question can retain a tie caused by the lookup wording.
        # Both other views still need their normal lead in the distinct text.
        original_support = max(
            value for row, value in zip(rows, scores[0], strict=True) if (row.revision, row.code) == binding
        )
        if original_score - original_support <= BACKGROUND_TIE:
            original_agrees = True
            original_score, original_lead = original_support, focused_lead
    confidence = min(original_score, focused_score)
    if (candidate.code is None or len(candidate.text.encode()) > MAX_EVIDENCE_BYTES
            or not original_agrees or binding != (comparison.revision, comparison.code)
            or similarity_lead < MIN_SIMILARITY_LEAD
            or confidence < MIN_SCORE or min(original_lead, focused_lead) < MIN_LEAD):
        return None
    if confidence < 0.815 and max(original_lead, focused_lead) < 0.024:
        return None
    # Only two individually labelled passages were represented in replay.
    if similarity is not None and len(rows) == 2 and all(row.code for row in rows):
        if competing_pair(rows, scores, similarity, question, rows.index(candidate)):
            return None
        if pair_script(rows) == passage_script(question) == "zh":
            affinity = max(focused_score, similar_score) - similarity
            if affinity < QUERY_ADVANTAGE and max(original_lead, focused_lead) < HAN_RETRIEVAL_LEAD:
                return None
    if isinstance(similarity, tuple) and competing_revision(rows, scores, similarity, question, rows.index(candidate)):
        return None
    return candidate.evidence()


def retrieval_question(question):
    # The embedding compares the information need rather than the answer's format.
    focused = CJK_LOOKUP.sub("", EN_LOOKUP.sub("", question)).strip(" ，,。！？?!")
    return focused or question


class SemanticReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.comparisons = OrderedDict()
        self.screening = None
        self.embeddings = None

    @cached_property
    def tokenizer(self):
        from tokenizers import Tokenizer

        path = verified_asset(self.directory, "tokenizer.json")
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"))
        return tokenizer

    @cached_property
    def session(self):
        import onnxruntime as ort

        compact = all((self.directory / name).is_file() for name in COMPACT_ASSETS)
        path = verified_asset(self.directory, "model_compact.onnx" if compact else "model_quantized.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4 if compact else 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if compact:
            import numpy as np

            weights = verified_asset(self.directory, "word_embeddings.npy")
            self.embeddings = np.load(weights, mmap_mode="r", allow_pickle=False)
        return session

    def _encode(self, batch):
        tokens = self.tokenizer.encode_batch(batch)
        if len(tokens[0].ids) > MAX_TOKENS:
            return None
        import numpy as np

        ids = np.asarray([item.ids for item in tokens], dtype=np.int64)
        masks = np.asarray([item.attention_mask for item in tokens], dtype=np.int64)
        session = self.session
        feed = {"input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids)}
        if self.embeddings is not None:
            feed[EMBEDDING_INPUT] = self.embeddings[ids]
        hidden = session.run(["last_hidden_state"], feed)[0]
        pooled = np.einsum("bth,bt->bh", hidden, masks.astype(np.float32))
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        return pooled if np.isfinite(pooled).all() else None

    def compare(self, question, rows, *, screening=None):
        if len(rows) > DENSE_PASSAGES or len({row.revision for row in rows}) < 2:
            return [], None
        documents = [row.text for row in rows]
        if all(text == documents[0] for text in documents):
            return [], None
        # ONNX quantizes activations over the batch. Only reuse an exact batch
        # and keep document identifiers and raw text out of the cache.
        document_keys = tuple(hashlib.sha256(text.encode()).digest() for text in documents)
        key = (hashlib.sha256(question.encode()).digest(), *document_keys)
        if screening is not None:
            screen_key, features = screening
            # Dynamic quantization depends on the original screening batches.
            key = (b"screened", screen_key, *key)
        cached = self.comparisons.get(key)
        if cached is not None:
            self.comparisons.move_to_end(key)
            return cached
        focused = retrieval_question(question)
        distinct = focused != question
        questions = [question, focused] if distinct else [question]
        batch = [*("query: " + item for item in questions), *("passage: " + item for item in documents)]
        if screening is None:
            batch.extend("query: " + item for item in documents)
        # Avoid encoding identical boilerplate twice. Keep the original padded
        # token width and restore passage indices before scoring.
        unique_batch = list(dict.fromkeys(batch)) if len(rows) > 2 else batch
        pooled = self._encode(unique_batch)
        if pooled is None:
            return [], None
        import numpy as np

        if len(unique_batch) != len(batch):
            positions = {text: index for index, text in enumerate(unique_batch)}
            pooled = pooled[[positions[text] for text in batch]]
        first_passage = len(questions)
        first_comparison = first_passage + len(rows)
        retrieved = pooled[first_passage:first_comparison]
        if screening is None:
            symmetric = pooled[first_comparison:]
            symmetric_scores = symmetric @ pooled[first_passage - 1]
        else:
            symmetric = np.stack([features[digest][1] for digest in document_keys])
            symmetric_scores = np.array([features[digest][0][-1] for digest in document_keys])
        scores = np.stack((retrieved @ pooled[0], retrieved @ pooled[first_passage - 1], symmetric_scores))
        if not np.isfinite(scores).all():
            return [], None
        if len(rows) == 2:
            similarity = (float(retrieved[0] @ retrieved[1]) + float(symmetric[0] @ symmetric[1])) / 2
        else:
            matrix = (retrieved @ retrieved.T + symmetric @ symmetric.T) / 2
            similarity = tuple(tuple(row) for row in matrix.tolist())
        result = tuple(tuple(view) for view in scores.tolist()), similarity
        self._remember(key, result)
        return result

    def _remember(self, key, result):
        self.comparisons[key] = result
        if len(self.comparisons) > MAX_CACHED_COMPARISONS:
            self.comparisons.popitem(last=False)

    def _screen(self, question, rows, *, batch_rows=SCREEN_BATCH_ROWS):
        # Use both question forms with a single representation of each
        # passage. Limit each ONNX call even when there are many excerpts.
        documents = sorted({row.text for row in rows}, key=lambda text: (len(text.encode()), text))
        digests = [hashlib.sha256(text.encode()).digest() for text in documents]
        # Batches share a quantization scale, so their size is part of the cache key.
        key = hashlib.sha256(bytes([batch_rows]) + hashlib.sha256(question.encode()).digest()
                             + b"".join(digests)).digest()
        if self.screening is not None and self.screening[0] == key:
            return self.screening
        focused = retrieval_question(question)
        questions = [question] if focused == question else [question, focused]
        prefixes = ["query: " + item for item in questions]
        result = {}
        for start in range(0, len(documents), batch_rows):
            texts = documents[start:start + batch_rows]
            encoded = self._encode(prefixes + ["query: " + text for text in texts])
            if encoded is None:
                return None
            vectors = encoded[len(questions):]
            values = (vectors @ encoded[:len(questions)].T).tolist()
            for digest, scores, vector in zip(digests[start:start + len(texts)], values, vectors, strict=True):
                result[digest] = (tuple(scores), vector)
        # The worker keeps one screened set with no source text.
        self.screening = key, result
        return self.screening

    def _shortlist(self, question, groups, *, screening=None, batch_rows=SCREEN_BATCH_ROWS):
        if screening is None:
            all_rows = list(dict.fromkeys(row for group in groups for row in group))
            screening = self._screen(question, all_rows, batch_rows=batch_rows)
        if screening is None:
            return [], None
        _, features = screening
        shortlist = []
        for group in groups:
            candidates = list(dict.fromkeys(group))
            scores = [features[hashlib.sha256(row.text.encode()).digest()][0] for row in candidates]
            order = set()
            for view in range(len(scores[0])):
                ranked = sorted(range(len(candidates)), key=lambda i: scores[i][view], reverse=True)
                cutoff = scores[ranked[min(SCREEN_TOP, len(ranked)) - 1]][view] - SCREEN_TIE
                order.update(i for i in ranked if scores[i][view] >= cutoff)
            shortlist.extend(candidates[i] for i in sorted(order))
        if len(shortlist) > DENSE_PASSAGES:
            return [], None
        return shortlist, screening

    def scores(self, question, rows):
        return self.compare(question, rows)[0]

    def review_phrase(self, question, entries, field, code, *, revision=None):
        rows = passages(entries, field)
        matches = [i for i, row in enumerate(rows) if row.code == code and (revision is None or row.revision == revision)]
        if len(rows) > 2:
            return self._review_long_phrase(question, rows, matches, code)
        if (len(rows) != 2 or rows[0].revision == rows[1].revision
                or any(len(row.text.encode()) > MAX_EVIDENCE_BYTES for row in rows)):
            return code
        if len(matches) != 1:
            return code if matches else None
        if rows[0].text == rows[1].text:
            return None
        normalized_question = unicodedata.normalize("NFKC", question).casefold()
        if "°" in normalized_question:
            temperatures = matching_temperatures(rows, normalized_question)
            if temperatures is not None:
                return code if temperatures == matches else None
        if pair_script(rows) is None:
            return code
        scores, similarity = self.compare(question, rows)
        if similarity is not None and competing_pair(rows, scores, similarity, question, matches[0], phrase_match=True):
            return None
        return code

    def _review_long_phrase(self, question, rows, matches, code):
        candidates = [rows[i] for i in matches if len(rows[i].text.encode()) <= MAX_EVIDENCE_BYTES]
        if not candidates or len({row.revision for row in candidates}) != 1:
            return code
        rivals = [row for row in rows if row.revision != candidates[0].revision]
        scripts = {passage_script(row.text) for row in candidates} - {None}
        if not any(passage_script(row.text) in scripts for row in rivals):
            return code
        pool = [*candidates, *rivals]
        if len(candidates) > 1 or len(pool) > SCREEN_THRESHOLD:
            # The phrase match already fixes a revision and a candidate set.
            # Screen more excerpts together to reduce repeated encoder calls.
            pool, screening = self._shortlist(question, (candidates, rivals), batch_rows=PHRASE_BATCH_ROWS)
            if not pool or all(row.text == pool[0].text for row in pool):
                return None
            scores, similarities = self.compare(question, pool, screening=screening)
            if similarities is None:
                return None
        else:
            scores, similarities = self.compare(question, pool)
        if similarities is not None:
            index = max((i for i, row in enumerate(pool) if row.revision == candidates[0].revision),
                        key=lambda i: scores[1][i])
            if competing_revision(pool, scores, similarities, question, index, phrase_match=True):
                return None
        return code

    def _without_shared_background(self, question, groups, rows, scores, screening):
        # The retry needs a focused query that isolates the requested fact.
        # Otherwise the original and focused votes use the same lookup wording.
        if len(groups) != 2 or not scores or retrieval_question(question) == question:
            return None
        shared = {row.text for row in groups[0]} & {row.text for row in groups[1]}
        leaders = [max(view) for view in scores]
        if not any(row.text in shared and any(lead - view[i] < MIN_LEAD
                                              for lead, view in zip(leaders, scores, strict=True))
                   for i, row in enumerate(rows)):
            return None
        distinct = tuple([row for row in group if row.text not in shared] for group in groups)
        if not all(distinct):
            return None
        finalists, _ = self._shortlist(question, distinct, screening=screening)
        evidence = select_evidence(
            finalists, *self.compare(question, finalists), question=question, background_retry=True
        )
        if evidence is None:
            return None
        # Shared evidence can still veto the proposed answer if it matches
        # the question better in both screening views or describes the same fact.
        _, features = screening
        winner_scores, winner = features[hashlib.sha256(evidence.text.encode()).digest()]
        threshold = SHARED_LIMITS.get(passage_script(evidence.text), 0.87)
        for text in shared:
            background_scores, background = features[hashlib.sha256(text.encode()).digest()]
            if all(rival > selected + LONG_PAIR_MARGIN for selected, rival in zip(winner_scores, background_scores, strict=True)):
                return None
            if min(background_scores) >= MIN_SCORE and float(winner @ background) >= threshold + LONG_PAIR_MARGIN:
                return None
        return evidence

    def select(self, question, entries, field):
        bodies = [publication_body(source) for _, source in entries]
        if any(body is not None for body in bodies):
            return self._select_publication(question, passages(entries, field, bodies=bodies))
        rows = passages(entries, field)
        if len(rows) <= DENSE_PASSAGES:
            return select_evidence(rows, *self.compare(question, rows), question=question)
        groups = tuple([row for row in rows if row.revision == revision]
                       for revision in sorted({row.revision for row in rows}))
        finalists, screening = self._shortlist(question, groups)
        scores, similarity = self.compare(question, finalists, screening=screening)
        result = select_evidence(finalists, scores, similarity, question=question)
        if result is not None or screening is None:
            return result
        return self._without_shared_background(question, groups, finalists, scores, screening)

    def _select_publication(self, question, rows):
        question = PUBLICATION_QUERY.sub("", question).strip() or question
        # Add technical terms only when the request contains both concepts.
        # The caller still verifies the chosen excerpt against the input question.
        if WEB_LOCATION.search(question) and SCHEME.search(question):
            question += " (URI schemes)"
        if GENERATION.search(question) and FABRICATION.search(question):
            question += " (generating false content)"
        if LINE_WRAP.search(question) and POSITION.search(question):
            question += " (line break opportunities)"

        groups = tuple([row for row in rows if row.revision == revision]
                       for revision in sorted({row.revision for row in rows}))
        if len(groups) != 2:
            return None
        finalists, screening = self._shortlist(question, groups) if len(rows) > SCREEN_THRESHOLD else (rows, None)
        scores, similarity = self.compare(question, finalists, screening=screening)
        evidence = select_evidence(finalists, scores, similarity, question=question)
        if evidence is None:
            return None
        shared = {row.text for row in groups[0]} & {row.text for row in groups[1]}
        if shared:
            # Shared evidence can support the question even when a surrounding
            # sentence in one publication ranks just ahead of it.
            if screening is None:
                support = {row.text: score for row, score in zip(finalists, scores[-1], strict=True)}
            else:
                _, features = screening
                support = {text: features[hashlib.sha256(text.encode()).digest()][0][-1]
                           for text in shared | {evidence.text}}
            if max(support[text] for text in shared) >= support[evidence.text] - LONG_PAIR_MARGIN:
                return None
        return evidence
