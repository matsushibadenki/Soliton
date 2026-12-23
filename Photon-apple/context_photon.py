"""Experimental PHOTON readout over separately encoded question and source passages."""
import hashlib
import json
from functools import lru_cache
import os
from pathlib import Path
import re
import unicodedata

import mlx.core as mx
import mlx.nn as nn

from context_passages import (
    ANCHOR_QUOTE, FIELD_TOKEN, LOOKUP_ALIASES, ORIENTATION_PAIR_EN, PROSE_FIELD, QUOTED_FIELD, GroundedEvidence, PhraseMatch,
    addressed_table_codes, evidence_anchors, evidence_body, exact_table_codes, find_passage_codes,
    linked_note_codes, literal_codes,
    literal_terms, native_ids, original_table_codes, table_lookup_kind,
)
from context_semantic import (
    SemanticLookup, SemanticReader, exact_measurement_evidence, lexical_phrase_confirmed, mask_measurement_conditions,
    measured_claim_evidence,
)
from context_public_layout import LAYOUT_LIMIT, layout_evidence, source_layout
from context_statistics import statistical_evidence
from context_tables import (
    COMPACT_SOURCE_BYTES, MAX_TABLE_SOURCE_BYTES, has_table_markup, original_table_request, structured_ids,
)
from numeric_evidence import mentions_label
from run import load
from temporal_terms import (
    CONDITIONAL, LOOKUP, NEGATED_PREFIX, NEGATED_SUFFIX_JA, NEGATION, ROLES,
    UNRESOLVED, compile_terms, lookup_clause, purpose_question,
)

MODEL = "photon-context-experimental"
CONTEXT = 8192
HERE = Path(__file__).resolve().parent
BASE = HERE / "checkpoints/long-reading-fp16.safetensors"
WEIGHTS = HERE / "checkpoints/context-readout.safetensors"
TERMS = HERE / "checkpoints/paper-subword/temporal-terms.json"
KINDS = ("inline", "coarse", "separate")
UNAVAILABLE = {"en": "Unknown", "ja": "不明", "zh": "未知"}
CODE = re.compile(r"(?<![0-9])[0-9]{4}(?![0-9])")
# Only discard specific numeric metadata. A second unexplained number
# must still prevent an explicit endpoint lookup from returning a code.
DATE_SUFFIX = re.compile(
    r"(?:(?P<sep>[-/])(?:0?[1-9]|1[0-2])(?P=sep)(?:0?[1-9]|[12][0-9]|3[01])(?![0-9])"
    r"|年(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12][0-9]|3[01])日)"
)
PRICE_SUFFIX = re.compile(r"(?:\.[0-9]{1,2})?[ \t]*(?:[円元](?![\u3400-\u9fff])|USD\b|JPY\b|CNY\b)")
PRICE_PREFIX = re.compile(r"[$¥￥][ \t]*\Z")
REVISION_CUES = {
    "en": (
        re.compile(
            r"\b(?:first(?!\s*[,;:]|\s+(?:tell|give|find|read|check)\b)|original|initial(?:ly)?|"
            r"at the outset|started with|pre-update|before the update)\b"
        ),
        re.compile(r"\b(?:current|latest|presently|right now|in effect|valid today|post-update|updated log|after the update)\b"),
    ),
    "ja": (
        re.compile(r"最初|初回|当初|初版|第一版|初登録|登録の初日|(?:更新|変更)(?:より)?前"),
        re.compile(r"最新|現行|現在|[い今]ま有効|更新済み|(?:更新|変更)後"),
    ),
    "zh": (
        re.compile(r"最初|首(?:次|版)|初(?:次|始|版)|第一[次版]|原来|(?:更新|改动)(?:以|之)?前"),
        re.compile(r"最新|现行|当前|目前|现在|(?:更新|改动)(?:以|之)?后"),
    ),
}
UNSUPPORTED_SCOPE = {
    "en": re.compile(
        r"\b(?:both|compare|side by side|difference|penultimate|"
        r"(?:previous|second|third|\d+(?:st|nd|rd|th)) (?:revision|version)|(?:revision|version)\s*#?\d+)\b"
        r"|\bbefore (?:the )?(?:latest|current) (?:revision|version)\b"
    ),
    "ja": re.compile(r"両方|双方|比較|それぞれ|前回|一つ前|第(?:\d+|[二三四五六七八九十]+)版"),
    "zh": re.compile(r"一并|两个(?:编号|号码)|同时|分别|比较|前一版|上一版|第(?:\d+|[二三四五六七八九十]+)版"),
}
UNANSWERABLE_SCOPE = object()
NEGATED_LOOKUP_EN = re.compile(
    r"\b(?:not|never)\s+(?:read|give(?:\s+me)?|use|copy|report|return|look up)\s+(?:the\s+)?$"
)
NEGATED_REVISION_JA = re.compile(r"^(?:の)?(?:改訂|版)(?:の)?(?:番号|コード)?(?:ではな[いく]|じゃな[いく]|以外)")
HEADING = re.compile(
    r"^[ \t]*(?:(?:#{1,6}[ \t]+|(?:document|section|文書名|資料名|文档名|附件名)[:：][ \t]*)"
    r"([^\n\r]+?)|\[([^\[\]\n\r]+)\]|【([^【】\n\r]+)】)[ \t]*\r?$",
    re.I | re.M,
)
FIELD = re.compile(
    r"(?:\b(?:record|reference|registration|intake|tracking|lookup|assigned)\s+(?:id|number|identifier|code|no\.)"
    r"|(?:^|\|)[ \t]*(?:[-*][ \t]+)?(?:(?:code|identifier|id)\b|番号|编号)"
    r"|(?:識別|照会|管理|追跡|受付|登録|参照|記録|割り当て)番号"
    r"|(?:记录|登记|识别|受理|查询|分配的)编号|(?:登记|识别|查询)码|登记号)"
    r"[ \t]*(?:(?:[:：=|]|\bis\b|は|为|是)[ \t]*|\t+)?"
    r"([0-9]{4})(?![0-9a-z_]|[.,/\-][0-9a-z])",
    re.I | re.M,
)


def prepare(content, default_language="en", *, selected_sources=None):
    """Select at most two revisions from the submitted evidence, without reading their codes."""
    try:
        case = json.loads(content)
    except (TypeError, ValueError) as error:
        raise ValueError("Use a JSON question, record and sources") from error
    if not isinstance(case, dict) or not isinstance(case.get("sources"), list):
        raise ValueError("Use a JSON question, record and sources")

    def text(value, limit):
        if not isinstance(value, str) or not value.strip() or len(value.encode()) > limit:
            raise ValueError("Invalid or oversized text field")
        return value

    question = text(case.get("question"), 512)
    record = text(case.get("record"), 120)
    language = case.get("language", default_language)
    if not isinstance(language, str) or language not in UNAVAILABLE:
        raise ValueError("Use language en, ja or zh")
    if len(case["sources"]) > 32:
        raise ValueError("Use at most 32 sources")
    candidates = {}
    for source in case["sources"]:
        if not isinstance(source, dict):
            raise ValueError("Invalid source")
        version = source.get("revision")
        if type(version) is not int or not 0 < version <= 2**31 - 1:
            raise ValueError("Source revision must be a positive integer")
        source_record = text(source.get("record"), 120)
        passage = text(source.get("text"), MAX_TABLE_SOURCE_BYTES)
        if source_layout(passage):
            if len(passage.encode()) > LAYOUT_LIMIT:
                raise ValueError("Oversized original document layout")
        elif len(passage.encode()) > COMPACT_SOURCE_BYTES and (
            structured_ids(passage) is None or not has_table_markup(passage)
        ):
            raise ValueError("Oversized non-table source")
        if source_record == record:
            if version in candidates:
                raise ValueError("Repeated revision for the requested record")
            candidates[version] = passage

    entries = []
    if candidates:
        first, last = min(candidates), max(candidates)
        for version, passage in candidates.items():
            if version in (first, last):
                entries.append(((int(version == first), int(version == last)), passage))
                if selected_sources is not None:
                    selected_sources.append((record, version, passage))
    return question, entries, language


class Readout(nn.Module):
    """Read from candidate revisions and choose a source or abstain."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width * 2, width)
        self.key = nn.Linear(width * 2 + 2, width)
        self.value = nn.Linear(width * 2 + 2, width)
        self.abstain = nn.Linear(width, 1)
        self.scale = width ** -0.5

    def project(self, query, sources, roles):
        inputs = mx.concatenate((sources, roles), axis=-1)
        return nn.gelu(self.query(query)), nn.gelu(self.key(inputs)), self.value(inputs)

    def __call__(self, query, sources, roles):
        query, keys, values = self.project(query, sources, roles)
        valid = roles.sum(axis=-1) > 0

        def scores(state):
            dots = mx.sum(keys * state[:, None], axis=-1) * self.scale
            return mx.concatenate((self.abstain(state), mx.where(valid, dots, -1e9)), axis=-1)

        attention = mx.softmax(scores(query), axis=-1)[:, 1:]
        enhanced = query + mx.sum(attention[..., None] * values, axis=1)
        return scores(enhanced)


def checkpoint_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def temporal_patterns():
    table = json.loads(TERMS.read_bytes())
    return table["tables"], table["margin"], compile_terms(table["tables"])


def revision_scope(question, language):
    """Resolve a single affirmative endpoint, or defer unrecognized phrasing to PHOTON."""
    text = unicodedata.normalize("NFKC", question).casefold()
    scope_text = ORIENTATION_PAIR_EN.sub(" ", text) if language == "en" else text
    if UNSUPPORTED_SCOPE[language].search(text) or UNRESOLVED.search(scope_text):
        return UNANSWERABLE_SCOPE
    affirmative = set()
    saw_cue = False
    for role, pattern in enumerate(REVISION_CUES[language]):
        for match in pattern.finditer(text):
            saw_cue = True
            if language == "ja":
                suffix = text[match.end():]
                excluded = NEGATED_SUFFIX_JA.match(suffix) or NEGATED_REVISION_JA.match(suffix)
            else:
                prefix = text[:match.start()]
                excluded = NEGATED_PREFIX[language].search(prefix) or (
                    language == "en" and NEGATED_LOOKUP_EN.search(prefix)
                )
            if not excluded:
                affirmative.add(role)
    if len(affirmative) == 1:
        return affirmative.pop()
    return UNANSWERABLE_SCOPE if saw_cue else None


def source_answer(passage, language):
    native = native_ids(passage)
    codes = list(native) if native is not None else CODE.findall(passage)
    return codes[0] if len(codes) == 1 else UNAVAILABLE[language]


def explicit_answer(passage, language):
    """Resolve a known endpoint while keeping ambiguous numeric evidence closed."""
    native = native_ids(passage)
    if native is not None:
        return next(iter(native)) if len(native) == 1 else UNAVAILABLE[language]
    candidate = None
    skipped = False
    for match in CODE.finditer(passage):
        if (
            DATE_SUFFIX.match(passage, match.end())
            or PRICE_SUFFIX.match(passage, match.end())
            or PRICE_PREFIX.search(passage, max(0, match.start() - 8), match.start())
        ):
            skipped = True
            continue
        if candidate is not None:
            return UNAVAILABLE[language]
        candidate = match
    if candidate is None:
        return UNAVAILABLE[language]
    # Preserve single-number records. When filtering changes the outcome,
    # require the surviving occurrence itself to be a recognized field.
    if skipped and not any(
        field.start(1) == candidate.start()
        for pattern in (FIELD, PROSE_FIELD) for field in pattern.finditer(passage)
    ):
        return UNAVAILABLE[language]
    return candidate[0]


def labelled_answer(passage, language):
    codes = set(FIELD.findall(evidence_body(passage))) | (native_ids(passage) or set())
    return codes.pop() if len(codes) == 1 else UNAVAILABLE[language]


def named_sections(question, entries):
    """Find explicitly named sections while keeping each revision independent."""
    for _, source in entries:
        if not HEADING.search(source):
            continue
        passage = evidence_body(source)
        start = None
        for heading in HEADING.finditer(passage):
            if start is not None:
                yield passage[start:heading.start()]
            name = next(label for label in heading.groups() if label is not None).strip()
            start = heading.end() if len(name) >= 2 and mentions_label(question, name) else None
        if start is not None:
            yield passage[start:]


def implicit_answer(question, entries, language, *, allow_semantic=False):
    """Use a matching document section or the purpose of an identifier lookup."""
    normalized = unicodedata.normalize("NFKC", question).rstrip(" .!?。！？;；")
    text = normalized.casefold()
    # Keep punctuation within a quoted table cell or column label.
    masked = ANCHOR_QUOTE.sub(lambda match: "_" * len(match[0]), text)
    wording = lookup_clause(masked)
    clause = text[len(text) - len(wording):]
    if LOOKUP.search(masked) or LOOKUP_ALIASES.search(masked):
        measured = measured_claim_evidence(normalized, entries, FIELD)
        if measured is not None:
            return measured if measured else UNAVAILABLE[language]
    if not (LOOKUP.search(wording) or LOOKUP_ALIASES.search(wording)) or any(
        p.search(wording) for p in (NEGATION, CONDITIONAL)
    ):
        return UNAVAILABLE[language]
    matches = list(named_sections(clause, entries))
    if matches:
        return labelled_answer(matches[0], language) if len(matches) == 1 else UNAVAILABLE[language]
    purpose = purpose_question(question, indirect=True, screen=True, language=language)
    if purpose is not None:
        scope = ROLES[purpose][1]
        passage = next(passage for roles, passage in entries if roles[scope])
        return labelled_answer(passage, language)
    codes = find_passage_codes(clause, entries, language, FIELD)
    if isinstance(codes, GroundedEvidence):
        return codes
    if isinstance(codes, PhraseMatch):
        if allow_semantic:
            return SemanticLookup(clause, codes.code, codes.revision)
        return codes.code if lexical_phrase_confirmed(clause, entries, FIELD, codes) else UNAVAILABLE[language]
    if codes is not None:
        if len(codes) == 1:
            return codes.pop()
        if not codes:
            evidence = exact_measurement_evidence(clause, entries, FIELD)
            if evidence is not None:
                return evidence
        return UNAVAILABLE[language]
    if allow_semantic:
        return SemanticLookup(clause)
    # A condition such as "after the reset" supplies no revision chronology.
    return UNAVAILABLE[language]


class Encoder:
    def __init__(self):
        self.model, encoded_ids = load(BASE)
        if encoded_ids or self.model.config.vocab != 256:
            raise ValueError("Expected a byte-level PHOTON checkpoint")
        mx.eval(self.model.parameters())
        self.width = self.model.config.width
        self.chunk = self.model.config.chunk
        self.block = self.chunk**2

    def sections(self, request):
        question, entries, _ = request
        texts = [f"Question: {question}\n"]
        layout = any(source_layout(passage) for _, passage in entries)
        model_entries = () if layout or original_table_request(entries) else entries
        for (first, last), passage in model_entries:
            position = "first and current" if first and last else "first" if first else "current"
            texts.append(f"Revision: {position}\n{passage}\n")
        return [value + b" " * (-len(value) % self.block) for value in map(str.encode, texts)]

    def encode(self, sections, kind):
        if kind == "inline":
            # Plain prompt append. All evidence is processed by the same causal stack.
            ids = mx.array([list(b"".join(sections))])
        else:
            # Batch independent sequences. Source positions and state are private to their rows.
            size = max(map(len, sections))
            ids = mx.array([list(section.ljust(size, b" ")) for section in sections])
        lower = self.model.encode_lower(ids)
        upper = self.model.encode_upper(lower)
        pooled = []
        position = 0
        for row, section in enumerate(sections):
            start, index = (position, 0) if kind == "inline" else (0, row)
            end = start + len(section)
            coarse = upper[index, start // self.block:end // self.block].astype(mx.float32).mean(axis=0)
            fine = lower[index, start // self.chunk:end // self.chunk].astype(mx.float32).mean(axis=0)
            if kind == "coarse" and row:
                fine = mx.zeros_like(fine)
            pooled.append(mx.concatenate((fine, coarse)))
            position += len(section)
        while len(pooled) < 3:
            pooled.append(mx.zeros_like(pooled[0]))
        return pooled[0], mx.stack(pooled[1:])

    def features(self, request, sections, kind):
        query, sources = self.encode(sections, kind)
        return query, sources, self.roles(request)

    def roles(self, request):
        roles = [role for role, _ in request[1]]
        return mx.array(roles + [(0, 0)] * (2 - len(roles)), dtype=mx.float32)


class Engine:
    def __init__(self, weights=WEIGHTS, kind="separate"):
        if kind not in KINDS:
            raise ValueError("Invalid PHOTON evidence layout")
        self.encoder = Encoder()
        self.readout = Readout(self.encoder.width)
        tensors, metadata = mx.load(str(weights), return_metadata=True)
        if metadata.get("format") != "soliton-photon-evidence-v1" or metadata.get("kind") != kind:
            raise ValueError("Incompatible evidence readout")
        if metadata.get("base_sha256") != checkpoint_digest(BASE):
            raise ValueError("Evidence readout belongs to a different PHOTON checkpoint")
        self.readout.load_weights(list(tensors.items()), strict=True)
        mx.eval(self.readout.parameters())
        self.kind = kind
        self.cached_sources = None
        semantic_directory = os.environ.get("SOLITON_PHOTON_SEMANTIC_DIR")
        self.semantic = SemanticReader(semantic_directory) if semantic_directory and kind == "separate" else None

    def count(self, sections):
        return sum(map(len, sections))

    def evidence_margin(self, question, evidence, language):
        """Check the same code-free passage under both endpoint roles."""
        request = (question, [((1, 1), evidence.text)], language)
        query, sources = self.encoder.encode(self.encoder.sections(request), "separate")
        query = mx.broadcast_to(query[None], (2, query.shape[0]))
        sources = mx.broadcast_to(sources[None], (2, *sources.shape))
        roles = mx.array([[[1, 0], [0, 0]], [[0, 1], [0, 0]]], dtype=mx.float32)
        logits = self.readout(query, sources, roles)
        return mx.min(logits[:, 1] - logits[:, 0]).item()

    def answer(self, request, sections, *, reuse=False, guarded=False, on_evidence=None):
        question, entries, language = request
        if not entries:
            return UNAVAILABLE[language]
        if any(source_layout(passage) for _, passage in entries):
            evidence = layout_evidence(question, entries, language) if guarded else None
            if evidence is None:
                return UNAVAILABLE[language]
            if on_evidence is not None:
                on_evidence(evidence)
            return evidence.code
        if original_table_request(entries):
            codes = original_table_codes(question, entries, FIELD) if guarded else set()
            return codes.pop() if len(codes) == 1 else UNAVAILABLE[language]
        implicit_scope = None
        if guarded:
            structured = any(structured_ids(passage) is not None for _, passage in entries)
            table_query = False
            if structured:
                text = unicodedata.normalize("NFKC", question).casefold().rstrip(" .!?。！？;；")
                lookup = " ".join(text.split())
                linked = linked_note_codes(lookup, entries, FIELD)
                if linked is not None:
                    return linked.pop() if len(linked) == 1 else UNAVAILABLE[language]
                addressed = addressed_table_codes(lookup, entries, FIELD)
                if addressed is not None:
                    return addressed.pop() if len(addressed) == 1 else UNAVAILABLE[language]
                table_query = table_lookup_kind(text) is not None
            terms = literal_terms(question, language)
            if terms is None:
                statistic = statistical_evidence(question, entries, FIELD)
                if statistic is not None:
                    if not statistic:
                        return UNAVAILABLE[language]
                    if on_evidence is not None:
                        on_evidence(statistic)
                    return statistic.code
            scope_question = question
            if terms:
                scope_question, quotes = QUOTED_FIELD.subn(" ", question)
                if not quotes:
                    scope_question = FIELD_TOKEN.sub(lambda m: " " if m[0] in terms else m[0], question)
            elif table_query:
                # A quoted column such as "Current assets" is a table label.
                scope_question = ANCHOR_QUOTE.sub(" ", text)
            scope = revision_scope(mask_measurement_conditions(scope_question) if terms is None else scope_question, language)
            if scope is UNANSWERABLE_SCOPE:
                return UNAVAILABLE[language]
            if terms is not None:
                if any(p.search(scope_question) for p in (NEGATION, CONDITIONAL)):
                    return UNAVAILABLE[language]
                eligible = [(roles, passage) for roles, passage in entries if scope is None or roles[scope]]
                text = unicodedata.normalize("NFKC", question).casefold()
                sections_named = list(named_sections(text, eligible))
                evidence = [((), passage) for passage in sections_named] if sections_named else eligible
                codes = literal_codes(terms, evidence, FIELD)
                return codes.pop() if len(codes) == 1 else UNAVAILABLE[language]
            if scope is not None:
                index, passage = next((i, passage) for i, (roles, passage) in enumerate(entries) if roles[scope])
                answer = explicit_answer(passage, language)
                if on_evidence is not None and answer != UNAVAILABLE[language]:
                    labels = {match.span() for field in (FIELD, PROSE_FIELD) for match in field.finditer(passage)
                              if match[1] == answer}
                    if len(labels) == 1:
                        start, end = labels.pop()
                        on_evidence(GroundedEvidence(passage[start:end], answer,
                                                     ((index, len(passage[:start].encode()),
                                                       len(passage[:end].encode())),)))
                return answer
            if table_query:
                codes = exact_table_codes(lookup, evidence_anchors(lookup), entries, FIELD)
                if codes is not None:
                    return codes.pop() if len(codes) == 1 else UNAVAILABLE[language]
            semantic = getattr(self, "semantic", None)
            result = implicit_answer(question, entries, language, allow_semantic=semantic is not None)
            if isinstance(result, str):
                return result
            if isinstance(result, SemanticLookup):
                if result.phrase_code is not None:
                    code = semantic.review_phrase(result.question, entries, FIELD, result.phrase_code, revision=result.phrase_revision)
                    return code or UNAVAILABLE[language]
                result = semantic.select(result.question, entries, FIELD)
                if result is None:
                    return UNAVAILABLE[language]
            if isinstance(result, GroundedEvidence):
                if self.kind == "separate" and self.evidence_margin(question, result, language) > 0:
                    if on_evidence is not None:
                        on_evidence(result.locate_verbatim(entries))
                    return result.code
                return UNAVAILABLE[language]
            implicit_scope = result
        cache_key = None
        if reuse and self.kind == "separate":
            # Same model and byte-identical, separately encoded sources only.
            # The worker retains one pair of feature vectors and no source text.
            key = tuple(hashlib.sha256(section).digest() for section in sections[1:])
            if self.cached_sources is not None and self.cached_sources[0] == key:
                query, _ = self.encoder.encode(sections[:1], self.kind)
                sources = self.cached_sources[1]
            else:
                query, sources = self.encoder.encode(sections, self.kind)
                cache_key = key
            roles = self.encoder.roles(request)
        else:
            query, sources, roles = self.encoder.features(request, sections, self.kind)
        logits = self.readout(query[None], sources[None], roles[None])
        if implicit_scope is not None:
            mask = mx.concatenate((mx.array([True]), roles[:, implicit_scope] > 0))
            logits = mx.where(mask, logits, -1e9)
        selected = mx.argmax(logits, axis=-1).item()
        if cache_key is not None:
            self.cached_sources = cache_key, sources
        if selected:
            if guarded:
                return labelled_answer(entries[selected - 1][1], language)
            return source_answer(entries[selected - 1][1], language)
        return UNAVAILABLE[language]
