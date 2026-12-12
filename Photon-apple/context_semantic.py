"""Bounded, optional multilingual passage retrieval for the PHOTON worker."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from context_passages import (
    GroundedEvidence, PROSE_FIELD, RFC_NUMBER, UNSUPPORTED_EVIDENCE, native_ids, span_codes, units,
)


MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
ASSETS = {
    "model_quantized.onnx": ("onnx/model_quantized.onnx",
                             "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "tokenizer.json": ("tokenizer.json",
                       "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}
MAX_PASSAGES = 24
MAX_TOKENS = 256
MAX_EVIDENCE_BYTES = 384
# These confidence bounds apply to the pinned, quantized encoder.
MIN_SCORE = 0.770
MIN_LEAD = 0.012
MIN_SIMILARITY_LEAD = 0.010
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


@dataclass(frozen=True)
class SemanticLookup:
    question: str


@dataclass(frozen=True)
class Passage:
    revision: int
    text: str
    code: str | None


def verified_asset(directory, filename):
    path = Path(directory) / filename
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ASSETS[filename][1]:
        raise ValueError(f"Unexpected multilingual semantic model digest: {filename}")
    return path


def passages(entries, field):
    """Keep unlabelled and withdrawn passages as competitors, never as answers."""
    rows = []
    for revision, (_, source) in enumerate(entries):
        inherited = native_ids(source) or set()
        for span in units(source, field):
            text = RFC_NUMBER.sub("", PROSE_FIELD.sub("", field.sub("", span.strip()))).strip()
            if not text or not any(character.isalpha() for character in text):
                continue
            codes = span_codes(span, field) | inherited
            eligible = len(codes) == 1 and not UNSUPPORTED_EVIDENCE.search(text.casefold())
            rows.append(Passage(revision, text, next(iter(codes)) if eligible else None))
            if len(rows) > MAX_PASSAGES:
                return []
    return rows


def rank_passages(rows, scores):
    if not scores or len(scores) != len(rows):
        return None
    best = max(range(len(rows)), key=scores.__getitem__)
    candidate, score = rows[best], scores[best]
    rival = max((value for row, value in zip(rows, scores, strict=True)
                 if row.revision != candidate.revision or row.code != candidate.code), default=None)
    return (candidate, score, score - rival) if rival is not None else None


def select_evidence(rows, scores):
    """Require agreement between both retrieval queries and symmetric similarity."""
    if len(scores) != 3:
        return None
    full, focused, similar = (rank_passages(rows, view) for view in scores)
    if full is None or focused is None or similar is None:
        return None
    original, original_score, original_lead = full
    candidate, focused_score, focused_lead = focused
    comparison, _, similarity_lead = similar
    confidence = min(original_score, focused_score)
    if (candidate.code is None or len(candidate.text.encode()) > MAX_EVIDENCE_BYTES
            or (candidate.revision, candidate.code) != (original.revision, original.code)
            or (candidate.revision, candidate.code) != (comparison.revision, comparison.code)
            or similarity_lead < MIN_SIMILARITY_LEAD
            or confidence < MIN_SCORE or min(original_lead, focused_lead) < MIN_LEAD):
        return None
    if confidence < 0.815 and max(original_lead, focused_lead) < 0.024:
        return None
    return GroundedEvidence(candidate.text, candidate.code)


def retrieval_question(question):
    # The embedding compares the information need rather than the answer's format.
    focused = CJK_LOOKUP.sub("", EN_LOOKUP.sub("", question)).strip(" ，,。！？?!")
    return focused or question


class SemanticReader:
    def __init__(self, directory):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        model_path = verified_asset(directory, "model_quantized.onnx")
        tokenizer_path = verified_asset(directory, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def scores(self, question, rows):
        if len({row.revision for row in rows}) < 2:
            return []
        focused = retrieval_question(question)
        distinct = focused != question
        questions = [question, focused] if distinct else [question]
        documents = [row.text for row in rows]
        batch = [*("query: " + item for item in questions),
                 *("passage: " + item for item in documents), *("query: " + item for item in documents)]
        tokens = self.tokenizer.encode_batch(batch)
        if len(tokens[0].ids) > MAX_TOKENS:
            return []
        np = self.np
        ids = np.asarray([item.ids for item in tokens], dtype=np.int64)
        masks = np.asarray([item.attention_mask for item in tokens], dtype=np.int64)
        hidden = self.session.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids),
        })[0]
        pooled = np.einsum("bth,bt->bh", hidden, masks.astype(np.float32))
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        first_passage = len(questions)
        first_comparison = first_passage + len(rows)
        retrieved = pooled[first_passage:first_comparison]
        scores = np.stack((retrieved @ pooled[0], retrieved @ pooled[first_passage - 1],
                           pooled[first_comparison:] @ pooled[first_passage - 1]))
        if not np.isfinite(scores).all():
            return []
        return scores.tolist()

    def select(self, question, entries, field):
        rows = passages(entries, field)
        return select_evidence(rows, self.scores(question, rows))
