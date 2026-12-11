"""Find revision evidence in short spans of a headingless record."""
import re
import unicodedata


# Whole task concepts tie paraphrases to the same evidence without treating
# generic words such as "check", "cargo", or "record" as a match.
TOPICS = tuple(map(re.compile, (
    r"\b(?:customs|border (?:clearance|approval)|import (?:clearance|approval))\b"
    r"|通関|輸入(?:の)?(?:審査|手続き|許可)|通关|进口(?:的)?(?:审批|放行|审查)",
    r"\b(?:quarantine|isolation inspection|biosecurity screening)\b"
    r"|検疫|隔離(?:中に)?検査|检疫|隔离(?:检查|检验)",
    r"\b(?:return (?:consignment|shipment|parcel)|(?:consignment|shipment|parcel)['’]s way back|send(?:ing)? (?:it|the parcel|the shipment) back)\b"
    r"|返送|送り返す|退运|返程货件|寄回去|退回的货",
)))

LOOKUP_ALIASES = re.compile(
    r"\b(?:which|what|could i have|jot down|quote)\b.*\b(?:id|reference|ref|digits)\b"
    r"|what['’]s (?:the )?(?:id|reference|ref)\b"
    r"|(?:id|識別子|番号|コード).{0,24}(?:知りたい|控えたい|教え|確認|何)"
    r"|识别码|单号|哪串数字|哪个号"
)

WORDS = re.compile(r"[a-z]+")
CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]+")
STOP = set(
    "a an at by in of on the its for with and is was our their this that what which s i it would should "
    "can could use used may might please me give have tell quote goes go put jot down want get "
    "lookup reference ref identifier id code digits four number consignment shipment".split()
)
CJK_REQUEST = re.compile(
    r"(?:識別子|識別番号|登録番号|照会番号|番号|コード|教えて|知りたい|控えたい|使いますか|ください|ですか)"
    r"|(?:识别码|记录编号|登记编号|编号|号码|单号|哪串数字|哪个号|请告诉我|能报一下|想查一下|是多少)"
)
UNIT = re.compile(r"(?:[^\n。！？!?；;.]|\.(?=[^\s.]))+")
ADJACENT_FIELD = re.compile(r"[.。]?[ \t\r]*\n[ \t]*")
CONTINUATION = re.compile(r"it (?:bears|shows|lists)\b", re.I)
PROSE_FIELD = re.compile(
    r"(?:\b(?:the|an|with|has)\s+(?:identifier|(?:consignment|shipment) reference)"
    r"\s*(?:is\s+|was\s+|reads\s+)?"
    r"|(?:識別|照会|参照|記録|登録)番号(?:を|は)[ \t]*"
    r"|(?:识别码|登记号|记录编号|登记编号)(?:记为|标为|写作|为)[ \t]*)"
    r"([0-9]{4})(?![0-9a-z_]|[.,/\-][0-9a-z])",
    re.I,
)


def phrase_keys(text, language):
    if language == "en":
        words = [word for word in WORDS.findall(text) if word not in STOP]
        return set(zip(words, words[1:]))
    # Require four consecutive CJK characters to avoid matching short particles.
    return {
        span[i:i + 4]
        for span in CJK.findall(text)
        for i in range(len(span) - 3)
    }


def units(passage, field):
    """Link a standalone field across one line break or a bound continuation."""
    previous = None
    for match in UNIT.finditer(passage):
        chunk = match.group().strip()
        if not chunk:
            continue
        if previous is not None:
            start, end = previous
            separator = passage[end:match.start()]
            if (ADJACENT_FIELD.fullmatch(separator) and field.fullmatch(chunk)) or (
                separator in (";", "；") and CONTINUATION.match(chunk)
            ):
                previous = (start, match.end())
                continue
            yield passage[start:end]
        previous = (match.start(), match.end())
    if previous is not None:
        start, end = previous
        yield passage[start:end]


def find_passage_codes(question, entries, language, field):
    """Return codes within one supported revision; None means no matching evidence."""
    topic_queries = tuple(topic for topic in TOPICS if topic.search(question))
    phrases = phrase_keys(CJK_REQUEST.sub(" ", question), language)
    if not (topic_queries or phrases):
        return None

    candidates = []
    off_topic_hits = set()
    topic_hits = set()
    matched = {}
    for index, (_, passage) in enumerate(entries):
        for span in units(passage, field):
            span = span.strip()
            if span not in matched:
                text = unicodedata.normalize("NFKC", span).casefold()
                if language == "en":
                    hits = phrases & phrase_keys(text, language) if phrases else set()
                else:
                    hits = {phrase for phrase in phrases if phrase in text}
                matched[span] = hits, all(topic.search(text) for topic in topic_queries)
            hits, on_topic = matched[span]
            if not on_topic:
                off_topic_hits.update(hits)
                continue
            if hits or topic_queries:
                topic_hits.update(hits)
                candidates.append((index, hits, span))
    if not candidates:
        return None
    if off_topic_hits - topic_hits:
        # The named entity and its requested activity must agree in the evidence.
        return set()

    # Prefer a passage with strictly more supported phrases. Incomparable
    # matches and equally supported versions cannot decide the revision.
    best = [
        (index, span) for index, hits, span in candidates
        if not any(hits < other for _, other, _ in candidates)
    ]
    if len({index for index, _ in best}) != 1:
        return set()
    return {
        code
        for _, span in best
        for code in (*field.findall(span), *PROSE_FIELD.findall(span))
    }
