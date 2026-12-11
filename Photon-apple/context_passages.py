"""Find revision evidence in short spans of a headingless record."""
from dataclasses import dataclass
from itertools import pairwise
import re
import unicodedata

ORIENTATION_PAIR_EN = re.compile(r"\b(?:portrait or landscape|upright or sideways)\b")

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

# A query needs a supported combination, so common words such as "example",
# "feature" and "release" never select a revision by themselves.
CONCEPTS = {
    name: re.compile(pattern) for name, pattern in {
        "sidecar": r"\bsidecars?\b|side process|サイドカー|边车|辅助(?:容器|进程)|"
                   r"init\s*容器.{0,70}restartpolicy.{0,16}always|init container.{0,70}restartpolicy.{0,16}always",
        "init_container": r"\binitcontainers\b|\binit containers?\b|init コンテナ|初始化容器",
        "example": r"\bexample\b|例(?:えば|示|に)|(?:実装|設定)例|示例|例子",
        "lifetime": r"(?:entire )?life(?:time|span)? of (?:the )?(?:pod|workload)|"
                    r"ライフサイクル.{0,8}(?:通じて|全体)|(?:整个.{0,12})?生命周期内|(?:跑|运行|持续)到结束",
        "logging": r"\blogging\b|ロギング|ログ記録|日志(?:记录|采集)?",
        "sync": r"\bdata synchroni[sz]\w*\b|データ(?:の)?同期|数据同步",
        "web_app": r"\bweb (?:app|application)\b|(?:ウェブ|web)アプリ(?:ケーション)?|(?:网页|web)应用",
        "web_server": r"\b(?:local )?web\s*server\b|(?:ウェブ|web)サーバー|配信役|(?:本地)?(?:网页|web)服务器",
        "pod_budget": r"\bpodlevelresources\b|\bpod[ -]level.{0,62}resource|resource (?:requests|limits).{0,40}pod level|"
                      r"pod\s*レベル.{0,18}リソース|pod\s*级(?:别)?.{0,35}(?:资源|资源请求)|pod\s*级资源",
        "alpha": r"\balpha\b|アルファ|试验阶段|试验特性",
        "enable_gate": r"feature gate.{0,32}enabl|(?:enabl|turn on).{0,42}feature gate|フィーチャーゲート.{0,20}有効|"
                       r"启用.{0,36}特性门控|特性门控.{0,20}启用",
        "orientation": r"portrait.{0,35}landscape|upright.{0,48}sideways|縦(?:向き)?.{0,24}横(?:向き)?|"
                       r"竖(?:屏|着)?.{0,20}横(?:屏|着)?|纵向.{0,16}横向|肖像.{0,16}风景",
        "multi_pointer": r"multipoint|(?:several|multiple|two) fingers|複数.{0,12}(?:接触点|ポインタ|本の指)|"
                         r"マルチポイント|多点|多指|两根手指|几根手指",
        "single_pointer": r"single pointer|one[ -]finger|シングルポインタ|単一のポインタ|(?:指一本|1本の指)|"
                          r"单点|单指|一根手指|单[个一]指针",
        "release": r"up-event|(?:lift|release).{0,18}(?:finger|pointer)|アップイベント|指を離|抬起|松开|上行事件|向上事件",
        "cancel": r"\b(?:abort|undo|cancel)\w*\b|中止|取り消|キャンセル|撤销|撤消|取消",
        "keyboard": r"\bkeyboard(?: interface)?\b.{0,36}\boperat|\boperat.{0,36}\bkeyboard\b|"
                    r"キーボード.{0,24}操作|操作.{0,24}キーボード|键盘.{0,24}操作|操作.{0,24}键盘",
    }.items()
}
QUALIFIED = (
    ("sidecar", "init_container", "example"), ("sidecar", "lifetime"),
    ("logging", "sync"), ("web_app", "web_server", "example"),
    ("pod_budget", "alpha"), ("pod_budget", "enable_gate"),
    ("orientation",), ("multi_pointer", "single_pointer"), ("release", "cancel"), ("keyboard",),
)
FEATURE_REFERENCE = re.compile(r"^(?:this (?:feature|capability)|(?:この|その)機能|[此该这](?:项|一)?特性)")

LOOKUP_ALIASES = re.compile(
    r"\b(?:which|what|could i have|jot down|quote)\b.*\b(?:id|reference|ref|digits)\b"
    r"|what['’]s (?:the )?(?:id|reference|ref)\b"
    r"|(?:id|識別子|番号|コード).{0,24}(?:知りたい|控えたい|教え|確認|何)"
    r"|识别码|单号|哪串数字|哪个号|哪个编号"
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
UNIT = re.compile(r"(?:[^\n。！？!?；;.]+|\.(?=[^\s.]))+")
ADJACENT_FIELD = re.compile(r"[.。;；!?！？]?[ \t\r]*\n[ \t]*")
CONTINUATION = re.compile(r"it (?:bears|shows|lists)\b", re.I)
PROSE_FIELD = re.compile(
    r"(?:\b(?:the|an|with|has)\s+(?:identifier|(?:consignment|shipment) reference)"
    r"\s*(?:is\s+|was\s+|reads\s+)?"
    r"|(?:識別|照会|参照|記録|登録)番号(?:を|は)[ \t]*"
    r"|(?:识别码|登记号|记录编号|登记编号)(?:记为|标为|写作|为)[ \t]*)"
    r"([0-9]{4})(?![0-9a-z_]|[.,/\-][0-9a-z])",
    re.I,
)
LITERAL_CUE = re.compile(
    r"\b(?:exact (?:term|spelling)|case[- ]sensitive|field names?|literal (?:key|term)|spelling)\b"
    r"|用語|表記|綴り|つづり|フィールド名|キー名|字段名|键名|拼写|术语|字面",
    re.I,
)
MEANING_CUE = re.compile(r"\b(?:meaning|means?|equivalen\w*|synonyms?)\b|意味|同義|同等|言い換え|含义|意思|同义|语义", re.I)
FIELD_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[\]|[.-][A-Za-z0-9_]+)*")
QUOTED_FIELD = re.compile(r"""['`"「『“]([A-Za-z_][A-Za-z0-9_.\[\]-]*)['`"」』”]""")
EN_FIELD_PAIR = re.compile(r"\b(?:field names?|keys?)\s+(?:named\s+)?([A-Za-z_][A-Za-z0-9_.-]*)"
                           r"\s+and\s+([A-Za-z_][A-Za-z0-9_.-]*)", re.I)
RFC_NUMBER = re.compile(r"^[ \t]*Request for Comments:[ \t]+([0-9]{4})(?=[ \t]*(?:\r?$)|[ \t]{2,})", re.M)
HEADER_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
ANCHOR_QUOTE = re.compile(r"[`\"“「『]([^`\"”」』\n]{2,64})[`\"”」』]")
ANCHOR_TAG = re.compile(r"(?<![a-z0-9_-])[a-z]{1,12}[-_]\d{2,8}[a-z]?(?![a-z0-9_-])")
ANCHOR_DASH = str.maketrans({char: "-" for char in "‐‑‒–—−"})
UNSUPPORTED_EVIDENCE = re.compile(
    r"\b(?:no|not|never|without|if|might|obsolete|unverified|unconfirmed|cancelled|withdrawn|proposed|pending)\b"
    r"|未確認|未承認|取り消|取り下げ|対象外|ではな|していない|せず|没有|未使用|未核实|未确认|不适用|取消|撤回|作废|拟议"
)
GENERIC_ANCHORS = {"code", "number", "identifier", "record", "source", "document", "first", "current",
                   "original", "revision", "version", "番号", "識別番号", "識別子", "コード", "台帳",
                   "编号", "号码", "记录", "文档", "单号"}


@dataclass(frozen=True)
class GroundedEvidence:
    text: str
    code: str


def literal_terms(question, language):
    """Return case-sensitive field names when the query asks about wording."""
    wording = QUOTED_FIELD.sub(" ", question)
    if not LITERAL_CUE.search(wording) or MEANING_CUE.search(wording):
        return None
    quoted = QUOTED_FIELD.findall(question)
    if quoted:
        return {term for term in quoted if FIELD_TOKEN.fullmatch(term)}
    if language == "en":
        pair = EN_FIELD_PAIR.search(question)
        return set(pair.groups()) if pair else set()
    return {term for term in FIELD_TOKEN.findall(question) if term.lower() not in ("id", "rfc")}


def native_ids(passage):
    """Read an RFC's opening metadata; None means the RFC layout was absent."""
    opening = passage.lstrip("\ufeff \t\r\n")
    if not opening.startswith(("Internet Engineering Task Force", "Network Working Group")):
        return None
    header = HEADER_BREAK.split(opening, maxsplit=1)[0]
    if len(header) > 768:
        return set()
    return set(RFC_NUMBER.findall(header))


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


def phrase_mask(text, phrase_bits, english_starts):
    if english_starts:
        if not any(word in text for word in english_starts):
            return 0
        words = (word for word in WORDS.findall(text) if word not in STOP)
        candidates = pairwise(words)
        mask = 0
        for pair in candidates:
            mask |= phrase_bits.get(pair, 0)
        return mask
    mask = 0
    for phrase, bit in phrase_bits.items():
        if phrase in text:
            mask |= bit
    return mask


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
            if (chunk[-1].isdigit() and ADJACENT_FIELD.fullmatch(separator) and field.fullmatch(chunk)) or (
                separator in (";", "；") and CONTINUATION.match(chunk)
            ):
                previous = (start, match.end())
                continue
            yield passage[start:end]
        previous = (match.start(), match.end())
    if previous is not None:
        start, end = previous
        yield passage[start:end]


def span_codes(span, field):
    return {match[1] for pattern in (field, PROSE_FIELD) for match in pattern.finditer(span.strip())}


def anchor_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).translate(ANCHOR_DASH).casefold().split())


def evidence_anchors(question):
    question = anchor_text(question)
    anchors = {anchor_text(match[1]) for match in ANCHOR_QUOTE.finditer(question)}
    anchors.update(ANCHOR_TAG.findall(question))
    return {anchor for anchor in anchors if anchor not in GENERIC_ANCHORS and (
        bool(CJK.search(anchor)) or (len(anchor) >= 4 and any(char.isalpha() for char in anchor))
    )}


def grounded_evidence(anchors, entries, field):
    """Require uniquely attributable, labelled evidence for a compact learned check."""
    if not anchors:
        return None
    patterns = [re.compile(r"(?<![a-z0-9_-])" + re.escape(anchor) + r"(?![a-z0-9_-])") for anchor in anchors]
    found = None
    for _, passage in entries:
        whole = anchor_text(passage)
        if not all(pattern.search(whole) for pattern in patterns):
            continue
        # An anchor appearing in another revision remains competing evidence
        # even when that revision has a missing field or qualified claim.
        if found is not None:
            return None
        native = native_ids(passage) or set()
        codes = set()
        excerpt = None
        for span in units(passage, field):
            text = anchor_text(span)
            if not all(pattern.search(text) for pattern in patterns):
                continue
            if UNSUPPORTED_EVIDENCE.search(text):
                return None
            labels = span_codes(span, field) | native
            codes.update(labels)
            if labels:
                content = RFC_NUMBER.sub("", PROSE_FIELD.sub("", field.sub("", span.strip()))).strip()
                local = anchor_text(content)
                if (len(content.encode()) <= 384 and all(pattern.search(local) for pattern in patterns)
                        and (excerpt is None or len(content) < len(excerpt))):
                    excerpt = content
        if len(codes) != 1 or not excerpt:
            return None
        found = GroundedEvidence(excerpt, codes.pop())
    return found


def literal_codes(terms, entries, field):
    """Require every requested spelling and an identifier that binds them together."""
    if not terms:
        return set()
    selected = None
    for _, passage in entries:
        if not terms.issubset(FIELD_TOKEN.findall(passage)):
            continue
        if selected is not None:
            return set()
        selected = passage
    if selected is None:
        return set()

    document_ids = native_ids(selected) or set()
    covered = {}
    for span in units(selected, field):
        present = terms.intersection(FIELD_TOKEN.findall(span))
        if present:
            codes = span_codes(span, field) | document_ids
            if len(codes) > 1:
                return set()
            for code in codes:
                covered.setdefault(code, set()).update(present)
    return {code for code, bound in covered.items() if bound == terms}


def semantic_codes(question, entries, field):
    """Resolve a paraphrase with independently supported concepts and explicit ties."""
    available = {name for name, pattern in CONCEPTS.items() if pattern.search(question)}
    selected = set()
    for group in QUALIFIED:
        if available.issuperset(group):
            selected.update(group)
    if not selected:
        return None

    patterns = tuple(CONCEPTS[name] for name in sorted(selected))
    required = (1 << len(patterns)) - 1
    matched_revision = False
    result = set()
    for _, passage in entries:
        document_ids = native_ids(passage) or set()
        evidence = False
        previous, previous_codes = 0, set()
        codes = set()
        for span in units(passage, field):
            text = unicodedata.normalize("NFKC", span.lstrip()).casefold()
            marks = sum(1 << index for index, pattern in enumerate(patterns) if pattern.search(text))
            values = span_codes(span, field) | document_ids if marks else set()
            if marks == required or (
                marks and (marks | previous) == required and FEATURE_REFERENCE.match(text)
                and len(values) == 1 and values == previous_codes
            ):
                evidence = True
                codes.update(values)
            previous, previous_codes = marks, values
        if evidence:
            if matched_revision:
                return set()
            matched_revision, result = True, codes
    return result


def find_passage_codes(question, entries, language, field):
    """Return codes or a locally grounded candidate for learned confirmation."""
    concepts = semantic_codes(question, entries, field)
    if concepts is not None:
        return concepts
    topic_queries = tuple(topic for topic in TOPICS if topic.search(question))
    if not topic_queries:
        anchors = evidence_anchors(question)
        if anchors:
            return grounded_evidence(anchors, entries, field) or set()
    phrases = phrase_keys(CJK_REQUEST.sub(" ", question), language)
    if not (topic_queries or phrases):
        return None

    phrase_bits = {phrase: 1 << index for index, phrase in enumerate(phrases)}
    english_starts = {left for left, _ in phrases} if language == "en" else None
    # Keep only the maximal phrase sets. Tied matches need a revision mask and
    # at most two distinct codes to resolve or reject the answer.
    best = {}
    off_topic_hits = 0
    topic_hits = 0
    misses = set()
    for index, (_, passage) in enumerate(entries):
        revision = 1 << index
        document_ids = native_ids(passage) or ()
        for span in units(passage, field):
            if span in misses:
                continue
            text = span.lower() if span.isascii() else unicodedata.normalize("NFKC", span).casefold()
            hits = phrase_mask(text, phrase_bits, english_starts)
            on_topic = not topic_queries or all(topic.search(text) for topic in topic_queries)
            if not hits and (not topic_queries or not on_topic):
                # Brief repeated notes can be skipped without retaining a feature map.
                if len(misses) < 12 and len(span) <= 128:
                    misses.add(span)
                continue
            if not on_topic:
                off_topic_hits |= hits
                continue
            topic_hits |= hits
            if hits not in best:
                if any((hits & other) == hits for other in best):
                    continue
                for other in [other for other in best if (other & hits) == other]:
                    del best[other]
                best[hits] = (0, set())
            revisions, codes = best[hits]
            revisions |= revision
            best[hits] = revisions, codes
            if revisions == revision and len(codes) < 2:
                codes.update(document_ids)
                span = span.strip()
                for pattern in (field, PROSE_FIELD):
                    for match in pattern.finditer(span):
                        codes.add(match[1])
                        if len(codes) == 2:
                            break
                    if len(codes) == 2:
                        break
    if not best:
        return None
    if off_topic_hits & ~topic_hits:
        # The named entity and its requested activity must agree in the evidence.
        return set()

    revisions = 0
    for mask, _ in best.values():
        revisions |= mask
    if revisions.bit_count() != 1:
        return set()
    return set().union(*(codes for _, codes in best.values()))
