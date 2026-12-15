"""Optional question-scope readout for two-turn, three-digit revision records."""

from temporal_terms import DIRECT, record_question

import mlx.core as mx
import mlx.nn as nn

MAX_IDS = 160


class TemporalHead(nn.Module):
    """Pool local token features over the complete question. Class zero abstains."""

    def __init__(self, width):
        super().__init__()
        self.filters = [nn.Conv1d(width, 48, k) for k in (1, 3, 5)]
        self.readout = nn.Linear(144, 7)

    def __call__(self, features, lengths):
        summaries = []
        for conv in self.filters:
            states = nn.relu(conv(features))
            valid = mx.arange(states.shape[1])[None, :] < lengths[:, None]
            summaries.append(mx.max(mx.where(valid[:, :, None], states, 0), axis=1))
        return self.readout(mx.concatenate(summaries, axis=-1))


def encode(question, tokenizer):
    ids = tokenizer.encode(question.strip(), add_special_tokens=False)
    if not ids or len(ids) > MAX_IDS:
        return None
    return ids + [0] * (MAX_IDS + 4 - len(ids)), len(ids)


def install(model, tokenizer, path, threshold):
    """The readout sees only question tokens. HierGen reads the actual history."""
    head = TemporalHead(model.config.width)
    head.load_weights(str(path))
    classify = mx.compile(
        lambda ids, n: mx.softmax(head(model.token_embedding(ids), n), axis=-1)
    )

    def prepare(prompt):
        question = record_question(prompt)
        if question is None:
            return prompt
        encoded = encode(question, tokenizer)
        if encoded is None:
            return prompt
        ids, n = encoded
        probabilities = classify(mx.array([ids]), mx.array([n]))[0].tolist()
        label = max(range(len(probabilities)), key=probabilities.__getitem__)
        if label and probabilities[label] >= threshold:
            lang, role = divmod(label - 1, 2)
            lines = prompt.split("\n")
            lines[4] = "User: " + DIRECT[lang][role]
            return "\n".join(lines)
        return prompt

    model.prepare_temporal_prompt = prepare
