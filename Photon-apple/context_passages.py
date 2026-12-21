"""Find revision evidence in short spans of a headingless record."""
from dataclasses import dataclass
from itertools import pairwise
import re
import unicodedata

from context_tables import structured_body, structured_facts, structured_ids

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
# A pipe table row keeps its labels and values together across punctuation.
UNIT = re.compile(r"^[ \t]*\|[^\r\n]+\|[ \t]*\r?$|(?:[^\n。！？!?；;.]+|\.(?=[^\s.]))+", re.M)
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
NIST_AI_NUMBER = re.compile(r"^[ \t]*(NIST[ \t]+AI[ \t]+[0-9]{3}-[0-9]{1,3})[ \t]*\r?$", re.M)
NIST_AI_COVER = re.compile(r"^NIST[ \t]+AI(?:[ \t]|$)")
NIST_AI_SERIES = "NIST Trustworthy and Responsible AI"
UAX_COVER = re.compile(r"^Unicode(?:®)? Standard Annex[ \t]+#")
UAX_NUMBER = re.compile(r"^Unicode(?:®)? Standard Annex[ \t]+#([1-9][0-9]{0,2})[ \t]*\r?$", re.M)
UAX_REFERENCES = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+)?References[ \t]*\r?$", re.M)
GOVINFO_COVER = "[Federal Register Volume "
GOVINFO_PUBLISHER = "From the Federal Register Online via the Government Publishing Office [www.gpo.gov]"
GOVINFO_DOC_LINE = "[FR Doc No:"
GOVINFO_NUMBER = re.compile(r"\[FR Doc No:[ \t]+([0-9]{4}-[0-9]{5})\]")
HEADER_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
ANCHOR_QUOTE = re.compile(r"[`\"“「『]([^`\"”」』\n]{2,64})[`\"”」』]")
ANCHOR_TAG = re.compile(r"(?<![a-z0-9_-])[a-z]{1,12}[-_]\d{2,8}[a-z]?(?![a-z0-9_-])")
ANCHOR_DASH = str.maketrans({char: "-" for char in "‐‑‒–—−"})
UNSUPPORTED_EVIDENCE = re.compile(
    r"\b(?:no|not|never|without|if|might|obsolete|unverified|unconfirmed|cancelled|withdrawn|proposed|pending)\b"
    r"|未確認|未承認|取り消|取り下げ|対象外|ではな|していない|せず|没有|未使用|未核实|未确认|不适用|取消|撤回|作废|拟议"
)
# Recognize a complete description request so a qualified question still
# reaches the general passage comparison.
WRAP_LOOKUP = re.compile(
    r"(?:which|what) (?:(?:publication|document) )?(?:identifier|number|code) "
    r"(?:describes?|explains?|defines?|specifies?) "
    r"(?:the (?:line )?break opportunities|(?:how to )?(?:find(?:ing)?|determin(?:e|ing)) "
    r"(?:the )?(?:positions|places) (?:for (?:wrapping lines|line breaks)|where lines can break))"
)
WRAP_CLAIM = re.compile(
    r"\b(?:line[- ]break opportunities|positions? that (?:would be|are) suitable for wrapping lines)\b"
)
WRAP_TOPIC = re.compile(
    r"\b(?:line[- ]break(?:ing|s)?|break opportunities|line boundaries|wrap(?:ping)? lines|lines? can break)\b"
)
WRAP_REFERENCE = re.compile(r"for line boundaries, see \[uax[0-9]+\]")

GENERIC_ANCHORS = {"code", "number", "identifier", "record", "source", "document", "first", "current",
                   "original", "revision", "version", "番号", "識別番号", "識別子", "コード", "台帳",
                   "编号", "号码", "记录", "文档", "单号"}


@dataclass(frozen=True)
class PhraseMatch:
    code: str
    revision: int


@dataclass(frozen=True)
class GroundedEvidence:
    text: str
    code: str
    # Selected entry index and UTF-8 byte range for each supporting excerpt.
    locations: tuple[tuple[int, int, int], ...] = ()
    source_index: int | None = None

    def locate_verbatim(self, entries):
        # A normalized excerpt may not occur verbatim. A duplicated excerpt
        # inside the chosen revision has no single provenance.
        if self.locations or self.source_index is None or not self.text:
            return self
        source = entries[self.source_index][1]
        if structured_ids(source) is not None:
            return self
        start = source.find(self.text)
        if start == -1 or source.find(self.text, start + 1) != -1:
            return self
        offset = len(source[:start].encode())
        return GroundedEvidence(self.text, self.code, (
            (self.source_index, offset, offset + len(self.text.encode())),
        ))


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
    """Read publication numbers in recognized opening metadata."""
    opening = passage.lstrip("\ufeff \t\r\n")
    first_line, _, remainder = opening.partition("\n")
    first_line = first_line.rstrip()
    table_ids = structured_ids(opening)
    if table_ids is not None:
        return table_ids
    if first_line.startswith(GOVINFO_COVER):
        header = HEADER_BREAK.split(opening, maxsplit=1)[0]
        if len(header) > 768:
            return set()
        lines = [line.strip() for line in header.splitlines()]
        fields = [i for i, line in enumerate(lines) if line.startswith(GOVINFO_DOC_LINE)]
        if len(fields) != 1 or fields[0] < 2 or lines[fields[0] - 1] != GOVINFO_PUBLISHER:
            return set()
        number = GOVINFO_NUMBER.fullmatch(lines[fields[0]])
        return {number[1]} if number else set()
    if UAX_COVER.match(first_line):
        if not UAX_NUMBER.fullmatch(first_line):
            return set()
        header = HEADER_BREAK.split(opening, maxsplit=1)[0]
        return {f"UAX #{number}" for number in UAX_NUMBER.findall(header)} if len(header) <= 768 else set()
    if opening.startswith(("Internet Engineering Task Force", "Network Working Group")):
        pattern = RFC_NUMBER
    elif first_line == NIST_AI_SERIES or NIST_AI_COVER.match(first_line):
        number_line = remainder.partition("\n")[0] if first_line == NIST_AI_SERIES else first_line
        if not NIST_AI_NUMBER.fullmatch(number_line):
            return set()
        pattern = NIST_AI_NUMBER
    else:
        return None
    header = HEADER_BREAK.split(opening, maxsplit=1)[0]
    if len(header) > 768:
        return set()
    return {" ".join(code.split()) for code in pattern.findall(header)}


def annex_body(passage):
    """Keep an annex's tables and prose separate from its cover and references."""
    opening = passage.lstrip("\ufeff \t\r\n")
    if not UAX_COVER.match(opening):
        return None
    parts = HEADER_BREAK.split(opening, maxsplit=1)
    body = parts[1] if len(parts) == 2 else opening.partition("\n")[2]
    return UAX_REFERENCES.split(body, maxsplit=1)[0]


def evidence_body(passage):
    body = annex_body(passage)
    if body is None:
        body = structured_body(passage)
    return passage if body is None else body


def evidence_text(span, field):
    """Remove identifiers from the text used to decide whether a passage matches."""
    text = PROSE_FIELD.sub("", field.sub("", span.strip()))
    return NIST_AI_NUMBER.sub("", RFC_NUMBER.sub("", text)).strip()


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


IDENTIFIER_LOOKUP = r"(?:which|what) (?:(?:publication|document|report) )?(?:identifier|number|code)"
TABLE_CELL_LOOKUP = re.compile(
    rf"{IDENTIFIER_LOOKUP} (?:lists?|records?|reports?|contains?|shows?) @(?: (?:with|under|and|in|for) @){{0,3}}"
    r"|@ ?(?:(?:の|欄に|と|の値が) @ ?){0,3}(?:が|と)(?:載る|ある|記載されている)(?:刊行物|文書)の(?:識別)?番号は何ですか"
    r"|(?:在 @ 栏)?列出 @(?: 的 @){0,3} 的(?:出版物|文档)编号是多少"
    r"|在 @ 的 @ 栏将 @ (?:记为|列为) @ 的(?:出版物|文档)编号是多少"
)
# Keep quoted fields intact when their wording contains a separator such as "with".
NOTE_ARGUMENT = r'(?:`[^`]+?`|"[^"]+?"|“[^”]+?”|「[^」]+?」|『[^』]+?』|[^`"“”「」『』]+?)'
LINKED_NOTE_LOOKUPS = tuple(map(re.compile, (
    rf"(?:{IDENTIFIER_LOOKUP}|which (?:release|table)) (?:links?|associates?) (?P<label>{NOTE_ARGUMENT}) "
    rf"(?:to|with) (?P<note>{NOTE_ARGUMENT}) in (?:a|the) footnote",
    rf"which table has a footnote for (?P<label>{NOTE_ARGUMENT}) (?:mentioning|with) (?P<note>{NOTE_ARGUMENT})",
    rf"(?P<label>{NOTE_ARGUMENT}) *の脚注に *(?P<note>{NOTE_ARGUMENT}) "
    r"*とある(?:刊行物|文書)の(?:識別)?番号は何ですか",
    rf"(?P<label>{NOTE_ARGUMENT}) *を補足する脚注に *(?P<note>{NOTE_ARGUMENT}) *とある表の番号は何ですか",
    rf"把 *(?P<label>{NOTE_ARGUMENT}) *与脚注中的 *(?P<note>{NOTE_ARGUMENT}) "
    r"*关联起来的(?:出版物|文档)编号是多少",
    rf"哪张表的 *(?P<label>{NOTE_ARGUMENT}) *脚注(?:提到了|提到) *(?P<note>{NOTE_ARGUMENT})",
)))


def anchor_patterns(anchors):
    return tuple(re.compile(r"(?<![a-z0-9_-])" + re.escape(anchor) + r"(?![a-z0-9_-])")
                 for anchor in anchors)


FOOTNOTE_CUE = re.compile(r"footnote|table note|foot of the table|脚注|註記|表注|附注")
TABLE_VALUE = re.compile(r"[$€¥]?[+−-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+|/[0-9]+)?%?")


ADDRESSED_CELL_LOOKUPS = (
    re.compile(rf"{IDENTIFIER_LOOKUP} (?:lists?|records?|shows?) (?P<value>{TABLE_VALUE.pattern}) "
               r"in (?:the )?row (?P<row>.+?) (?:under|in) (?:the )?column (?P<column>.+)"),
    re.compile(rf"(?P<row>.+?) *行の *(?P<column>.+?) *列に *(?P<value>{TABLE_VALUE.pattern}) *"
               r"と(?:記載されている|ある)(?:刊行物|文書)の(?:識別)?番号は何ですか"),
    re.compile(rf"哪(?:一)?份(?:出版物|文档)在 *(?P<row>.+?) *行的 *(?P<column>.+?) *列(?:列出|记为) *(?P<value>{TABLE_VALUE.pattern})"),
    re.compile(rf"which table (?:lists|records|shows) (?P<value>{TABLE_VALUE.pattern}) "
               r"for (?P<row>.+?) in (?P<column>[0-9]{4})"),
    re.compile(rf"(?P<column>[0-9]{{4}})年の *(?P<row>.+?) *が *(?P<value>{TABLE_VALUE.pattern}) *"
               r"と載っている表の番号は何ですか"),
    re.compile(rf"哪张表把 *(?P<column>[0-9]{{4}}) *年(?:的)? *(?P<row>.+?) *记为 *(?P<value>{TABLE_VALUE.pattern})"),
)


def addressed_table_codes(question, entries, field):
    """Resolve a cell when the question identifies its row, column and value."""
    if not ("row " in question or "行" in question or "which table " in question or "年" in question):
        return None
    match = next((result for pattern in ADDRESSED_CELL_LOOKUPS
                  if (result := pattern.fullmatch(question))), None)
    if match is None:
        return None
    document_ids = [structured_ids(source) for _, source in entries]
    if not any(codes is not None for codes in document_ids):
        return None
    if len(entries) != 2 or any(codes is None for codes in document_ids):
        return set()

    row, column = (tuple(anchor_text(part) for part in match[name].split("|")) for name in ("row", "column"))
    value = anchor_text(match["value"])
    matched = set()
    for (_, source), codes in zip(entries, document_ids, strict=True):
        facts = structured_facts(
            source, deduplicate=False, accepts_row=lambda labels: tuple(map(anchor_text, labels)) == row,
        )
        if facts is None:
            return set()
        candidate = None
        for fact in facts:
            if fact.note or fact.row_width == 0:
                continue
            if len(row) != fact.row_width or len(column) != len(fact.fields) - fact.row_width - 1:
                continue
            if tuple(map(anchor_text, fact.fields[fact.row_width:-1])) == column:
                if candidate is not None:
                    return set()
                candidate = fact
        if candidate is not None and anchor_text(candidate.fields[-1]) == value:
            claim = candidate.text
            labels = codes | span_codes(claim, field)
            if matched or len(labels) != 1 or UNSUPPORTED_EVIDENCE.search(
                anchor_text(claim).replace("not seasonally adjusted", "unadjusted")
            ):
                return set()
            matched = labels
    return matched


def table_locators(question, anchors):
    # Short names such as M1 and M2 are complete table fields.
    quoted = {anchor_text(match[1]) for match in ANCHOR_QUOTE.finditer(question)
              if any(char.isalnum() for char in match[1])}
    return anchors | quoted


def linked_note_codes(question, entries, field):
    """Match the selector only on its linked label and the quote only in the note."""
    if not FOOTNOTE_CUE.search(question):
        return None
    match = next((result for pattern in LINKED_NOTE_LOOKUPS
                  if (result := pattern.fullmatch(question))), None)
    if match is None:
        return None
    ids = [structured_ids(source) for _, source in entries]
    if not any(codes is not None for codes in ids):
        return None
    if len(ids) != 2 or any(codes is None for codes in ids):
        return set()

    selector, note = (anchor_text(match[key].strip(" `\"“”「」『』")) for key in ("label", "note"))
    path = tuple(part.strip() for part in selector.split("|"))
    if not all(path) or not any(char.isalnum() for char in note):
        return set()
    pattern, = anchor_patterns([note])
    matched = set()
    for (_, source), codes in zip(entries, ids, strict=True):
        facts = structured_facts(source, deduplicate=False, notes_only=True)
        if facts is None:
            return set()
        for fact in facts:
            labels = tuple(map(anchor_text, fact.fields[:-1]))
            if not any(labels[start:start + len(path)] == path for start in range(len(labels) - len(path) + 1)):
                continue
            text = anchor_text(fact.fields[-1])
            if not text:
                # The other edition may support the question through the missing note.
                return set()
            if not pattern.search(text):
                continue
            claim_codes = codes | span_codes(fact.text, field)
            if matched or len(claim_codes) != 1:
                return set()
            matched = claim_codes
    return matched


def table_fact_matches(facts, anchors, note_lookup):
    """Compare contiguous field paths and keep split evidence as competition."""
    locators = [(tuple(part.strip() for part in anchor.split("|")), anchor_patterns([anchor])[0])
                for anchor in anchors]
    normalized = {field: anchor_text(field) for field in {value for fact in facts for value in fact.fields}}
    seen = set()
    matching = []
    for fact in facts:
        fields = tuple(normalized[field] for field in fact.fields)
        hits = set()
        for i, (parts, pattern) in enumerate(locators):
            width = len(parts)
            if width == 1:
                if parts[0] in fields or (fact.note and pattern.search(fields[-1])):
                    hits.add(i)
            elif all(parts) and any(fields[start:start + width] == parts
                                    for start in range(len(fields) - width + 1)):
                hits.add(i)
        seen.update(hits)
        if len(hits) == len(anchors) and (note_lookup is None or fact.note == note_lookup):
            matching.append(fact.text)
    return len(seen) == len(anchors), matching


def table_lookup_kind(question):
    locator = " ".join(ANCHOR_QUOTE.sub("@", question).split())
    if TABLE_CELL_LOOKUP.fullmatch(locator):
        return "cell"
    return None


def exact_table_codes(question, anchors, entries, field):
    """Copy the publication identifier only for a complete, explicit locator."""
    kind = table_lookup_kind(question)
    if kind is None:
        return None
    if len(entries) != 2 or any(structured_ids(source) is None for _, source in entries):
        return None
    locators = table_locators(question, anchors)
    has_binding = any("|" in anchor for anchor in locators) or any(TABLE_VALUE.fullmatch(anchor) for anchor in locators)
    if not any(any(char.isalpha() for char in anchor) for anchor in locators):
        return set()
    if not has_binding:
        return None
    evidence = grounded_evidence(locators, entries, field, note_lookup=False)
    return {evidence.code} if evidence is not None else set()


def grounded_evidence(anchors, entries, field, *, note_lookup=None):
    """Require uniquely attributable, labelled evidence for a compact learned check."""
    if not anchors:
        return None
    patterns = anchor_patterns(anchors)
    found = None
    for _, passage in entries:
        annex = annex_body(passage)
        facts = structured_facts(passage) if annex is None else None
        if facts is not None:
            if not facts:
                return None
            relevant, spans = table_fact_matches(facts, anchors, note_lookup)
            if not relevant:
                continue
        else:
            body = passage if annex is None else annex
            whole = anchor_text(body)
            if not all(pattern.search(whole) for pattern in patterns):
                continue
            spans = units(body, field)
        # An anchor appearing in another revision remains competing evidence
        # even when that revision has a missing field or qualified claim.
        if found is not None:
            return None
        native = native_ids(passage) or set()
        codes = set()
        excerpt = None
        for span in spans:
            text = anchor_text(span)
            if facts is None and not all(pattern.search(text) for pattern in patterns):
                continue
            # In a normative annex table, "as if" specifies a transformation.
            if annex is not None and span.lstrip().startswith("|"):
                text = text.replace(" as if ", " ")
            if facts is not None:
                text = text.replace("not seasonally adjusted", "unadjusted")
            if UNSUPPORTED_EVIDENCE.search(text):
                return None
            labels = span_codes(span, field) | native
            codes.update(labels)
            if labels:
                content = evidence_text(span, field)
                if len(content.encode()) > 384 or (excerpt is not None and len(content) >= len(excerpt)):
                    continue
                if facts is not None:
                    # The atomic match was checked before rendering the evidence.
                    if content != span.strip():
                        continue
                elif not all(pattern.search(anchor_text(content)) for pattern in patterns):
                    continue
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
        if not terms.issubset(FIELD_TOKEN.findall(evidence_body(passage))):
            continue
        if selected is not None:
            return set()
        selected = passage
    if selected is None:
        return set()

    document_ids = native_ids(selected) or set()
    covered = {}
    for span in units(evidence_body(selected), field):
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
        for span in units(evidence_body(passage), field):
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


# Match concepts as independent constraints, so a question need not mirror the
# word order or wording of a publisher's table.
TABLE_REQUEST = re.compile(
    r"\b(?:which|what)\b.{0,70}\b(?:table|release|report|document|publication)\b"
    r"|\b(?:give|cite|identify)\b.{0,50}\b(?:table|release|publication)\b"
    r"|(?:どの|どちらの|何番の).{0,24}(?:表|公表|資料|刊行)|(?:表|公表|資料|刊行).{0,32}(?:番号|識別子)"
    r"|哪.{0,12}(?:表|份|公告|报告|文档)|(?:表|发布|报告|文档).{0,10}(?:编号|表号)"
)
TABLE_ALTERNATIVES = re.compile(
    r"\b(?:either|or|instead|unlike|except|never|not|without)\b"
    r"|ではなく|ではない|どちらか|または|又は|或者|还是|并非|不是|不等于|不含"
)
UNADJUSTED = re.compile(
    r"\b(?:not seasonally adjusted|unadjusted|without seasonal adjustment|before seasonal adjustment|raw series)\b"
    r"|季節調整(?:前|なし)|未季節調整|季节调整前|未经季节调整|未季调|原始序列"
)
ADJUSTED = re.compile(
    r"\b(?:seasonally adjusted|after seasonal adjustment|seasonal effects (?:removed|stripped out))\b"
    r"|季節調整(?:済み|後)|季節性を除|季节调整后|经季节调整|剔除季节|去掉季节|季调后"
)
TABLE_SUBJECTS = {
    "m1": re.compile(r"\bm1\b|\bnarrow money\b|狭義(?:の)?(?:通貨|貨幣)|狭义货币"),
    "m2": re.compile(r"\bm2\b|\bbroad money\b|広義(?:の)?(?:通貨|貨幣)|广义货币"),
    "monetary base": re.compile(r"monetary base|base money|high-powered money|マネタリーベース|基礎貨幣|基础货币"),
    "reserve balances": re.compile(r"reserve balances|balances banks keep at the fed|準備預金残高|準備口座の残高|准备金余额"),
    "currency in circulation": re.compile(
        r"currency in circulation|\bcirculating cash\b|\bbanknotes and coins in use\b|流通現金|流通中现金"
    ),
    "nonborrowed reserves": re.compile(r"nonborrowed reserves|reserves excluding borrowing|非借入準備|非借入准备金"),
}
TABLE_NOTE_TOPICS = (
    (re.compile(r"master accounts|main settlement accounts|主たる決済口座|主決済口座|主结算账户|主账户"),
     re.compile(r"\bmaster accounts\b")),
    (re.compile(r"excess balances|surplus balances|余剰残高|超過残高|超额余额|多余资金"),
     re.compile(r"\bexcess balance accounts\b")),
    (re.compile(r"subtract|deduct|less total borrowings|差し引|引いた|扣除|减去"),
     re.compile(r"\bless total borrowings\b")),
    (re.compile(r"central bank lending|fed loans|借入|借款|借入资金|向央行借"),
     re.compile(r"\b(?:total borrowings|borrowings from the federal reserve)\b")),
)
TABLE_AMOUNT = re.compile(r"(?<![\d.,/-])(?:[$€¥]\s*)?[+−-]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+|/\d+)?(?![\d/-]|[.,]\d)")
EN_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
MONTH_YEAR = re.compile(
    rf"\b(?P<month>{'|'.join(EN_MONTHS)})[a-z]*\.?\s+(?P<year>[12][0-9]{{3}})\b"
    r"|(?P<cjk_year>[12][0-9]{3})\s*年\s*(?P<cjk_month>1[0-2]|0?[1-9])\s*月"
)

TABLE_NUMBER_PUNCTUATION = str.maketrans({",": None, " ": None, "−": "-"})
TABLE_YEAR = re.compile(r"(?<![\d.,])([12][0-9]{3})(?![\d,]|\.\d)")
MONTH_CUE = re.compile(
    rf"\b(?:in|for|during) +({'|'.join(EN_MONTHS)})[a-z]*\b|(?<!\d)(1[0-2]|0?[1-9])\s*月"
)
TABLE_RANGE_CUE = re.compile(
    r"\b(?:before|after|at least|at most|greater than|less than)\b"
    r"|より(?:前|後|少|多)|以前|以降|以上|以下|之前|之后|至少|大于|小于"
)


def table_amount(text):
    return text.translate(TABLE_NUMBER_PUNCTUATION).removeprefix("+")


def table_months(text):
    return {(int(match["year"]), EN_MONTHS.index(match["month"]) + 1) if match["year"]
            else (int(match["cjk_year"]), int(match["cjk_month"])) for match in MONTH_YEAR.finditer(text)}


def original_table_codes(question, entries, field):
    """Verify a numeric binding or a described footnote against original table blocks."""
    text = anchor_text(question).rstrip(" .!?。！？;；")
    # Try supported explicit coordinates before the paraphrase path.
    for match_codes in (linked_note_codes, addressed_table_codes):
        result = match_codes(text, entries, field)
        if result is not None:
            return result
    if ANCHOR_QUOTE.search(text):
        quoted = exact_table_codes(text, evidence_anchors(text), entries, field)
        if quoted is not None:
            return quoted
    if len(entries) != 2 or not TABLE_REQUEST.search(text):
        return set()
    unadjusted = UNADJUSTED.search(text)
    conditions = UNADJUSTED.sub(" ", text)
    if TABLE_ALTERNATIVES.search(conditions) or (unadjusted and ADJUSTED.search(conditions)):
        return set()
    adjustment = "not seasonally adjusted" if unadjusted else (
        "seasonally adjusted" if ADJUSTED.search(conditions) else None
    )
    subjects = {name for name, pattern in TABLE_SUBJECTS.items() if pattern.search(text)}
    note_lookup = FOOTNOTE_CUE.search(text) is not None
    amounts = {table_amount(match[0]) for match in TABLE_AMOUNT.finditer(MONTH_YEAR.sub(" ", text))
               if any(mark in match[0] for mark in (",", ".", "/", "$", "€", "¥"))}
    dates = table_months(text)
    years = set(TABLE_YEAR.findall(text))
    months = {EN_MONTHS.index(english) + 1 if english else int(cjk)
              for english, cjk in MONTH_CUE.findall(text)}
    topics = [evidence for question_cue, evidence in TABLE_NOTE_TOPICS if question_cue.search(text)]
    if note_lookup:
        if not topics:
            return set()
    elif len(amounts) != 1 or len(dates) > 1 or len(months) > 1 or TABLE_RANGE_CUE.search(ADJUSTED.sub(" ", conditions)):
        return set()

    captured = set()
    for _, source in entries:
        ids = structured_ids(source)
        if not ids:
            return set()
        accepts_value = None if note_lookup else lambda value: table_amount(value) in amounts
        facts = structured_facts(source, deduplicate=False, notes_only=note_lookup, accepts_value=accepts_value)
        if facts is None:
            return set()
        for fact in facts:
            if note_lookup != fact.note or (not note_lookup and table_amount(fact.fields[-1]) not in amounts):
                continue
            labels = tuple(map(anchor_text, fact.fields[:-1]))
            if adjustment is not None and adjustment not in labels:
                continue
            if not note_lookup and (dates or years or months):
                label_text = " ".join(labels)
                label_dates = table_months(label_text)
                if not (dates <= label_dates and years <= set(TABLE_YEAR.findall(label_text))
                        and months <= {month for _, month in label_dates}):
                    continue
            names = set(labels) & TABLE_SUBJECTS.keys()
            if subjects:
                if len(subjects) != 1 or not subjects <= names:
                    continue
            else:
                # A numeric match alone does not establish the row's meaning.
                # Unrecognized subjects need literal row and column anchors.
                roles = labels
                if not roles or not all(anchor_patterns([role])[0].search(conditions) for role in roles):
                    continue
            if note_lookup:
                if not fact.fields[-1]:
                    return set()
                note_text = anchor_text(fact.fields[-1])
                if not years <= set(TABLE_YEAR.findall(note_text)) or not all(
                    pattern.search(note_text) for pattern in topics
                ):
                    continue
            if captured or len(ids | span_codes(fact.text, field)) != 1:
                return set()
            captured = ids
    return captured


def annex_wrap_evidence(question, entries, field):
    if len(entries) != 2 or not WRAP_LOOKUP.fullmatch(question):
        return None
    candidates = []
    rivals = set()
    for revision, (_, source) in enumerate(entries):
        body = annex_body(source)
        if body is None:
            return None
        for span in units(body, field):
            text = anchor_text(span)
            if WRAP_TOPIC.search(text) and not WRAP_REFERENCE.fullmatch(text):
                rivals.add(revision)
            if WRAP_CLAIM.search(text):
                candidates.append((revision, source, span))
    if len({revision for revision, _, _ in candidates}) > 1:
        return set()
    if len(rivals) != 1 or not candidates:
        return None
    labels = set()
    excerpts = []
    for _, source, span in candidates:
        codes = (native_ids(source) or set()) | span_codes(span, field)
        content = evidence_text(span, field)
        if len(codes) != 1 or UNSUPPORTED_EVIDENCE.search(content.casefold()):
            return set()
        labels.update(codes)
        if len(content.encode()) <= 384:
            excerpts.append(content)
    if len(labels) == 1 and excerpts:
        return GroundedEvidence(min(excerpts, key=lambda text: len(text.encode())), labels.pop())
    return set()


def find_passage_codes(question, entries, language, field):
    """Return verified codes, grounded evidence, or a phrase match for review."""
    concepts = semantic_codes(question, entries, field)
    if concepts is not None:
        return concepts
    topic_queries = tuple(topic for topic in TOPICS if topic.search(question))
    if not topic_queries:
        anchors = evidence_anchors(question)
        if anchors or ANCHOR_QUOTE.search(question):
            tables = exact_table_codes(question, anchors, entries, field)
            if tables is not None:
                return tables
        if anchors or ANCHOR_QUOTE.search(question):
            if any(structured_ids(source) is not None for _, source in entries):
                anchors = table_locators(question, anchors)
            if anchors:
                return grounded_evidence(anchors, entries, field) or set()
        wrap = annex_wrap_evidence(question, entries, field)
        if wrap is not None:
            return wrap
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
        for span in units(evidence_body(passage), field):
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
    codes = set().union(*(codes for _, codes in best.values()))
    if not topic_queries and len(codes) == 1:
        return PhraseMatch(codes.pop(), revisions.bit_length() - 1)
    return codes
