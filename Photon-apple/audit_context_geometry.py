"""Offline excitation and transmission audit of Soliton's frozen PHOTON readout."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from compare_context_photon import cases, fit_readout, training_features
from context_photon import BASE, UNAVAILABLE, WEIGHTS, Engine, checkpoint_digest, prepare, source_answer
from test_context_passages import cases as long_cases

PAPER = "https://arxiv.org/html/2611.21596v1#S3.SS2"
GAMMA = 1.0
RIDGE = 0.01
ENERGY_FLOOR = 1e-12
SEEDS = (23, 29, 37)


def geometry(rows):
    rows = np.asarray(rows, dtype=np.float64)
    count, width = rows.shape
    if count < 2 or width == 0:
        raise ValueError("Excitation requires at least two nonempty rows")
    centered = rows - rows.mean(axis=0)
    spectrum = np.linalg.svd(centered, compute_uv=False) ** 2 / count
    variance = float(spectrum.sum())
    energy = max(float(np.mean(rows ** 2)), ENERGY_FLOOR)
    modes = min(width, count - 1)
    weights = spectrum[spectrum > 0] / variance if variance > 0 else []
    return {
        "samples": count,
        "width": width,
        "variationFraction": variance / (width * energy),
        "effectiveRank": float(np.exp(-np.sum(weights * np.log(weights)))) if len(weights) else 0.0,
        "excitation": float(np.log1p(GAMMA * spectrum / energy).sum()
                            / (modes * np.log1p(GAMMA * width / modes))),
    }


def transmission(inputs, outputs):
    """Equation 5 with a covariance-relative ridge on each side."""
    if len(inputs) != len(outputs) or len(inputs) < 2:
        raise ValueError("Transmission requires aligned samples in both matrices")
    count = len(inputs)
    left, right = (np.asarray(rows, dtype=np.float64) for rows in (inputs, outputs))
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    a, b = left.T @ left / count, right.T @ right / count
    cross = left.T @ right / count
    for covariance in (a, b):
        width = len(covariance)
        covariance.flat[::width + 1] += RIDGE * max(float(np.trace(covariance)) / width, ENERGY_FLOOR)
    whitened_left = np.linalg.solve(np.linalg.cholesky(a), cross)
    whitened = np.linalg.solve(np.linalg.cholesky(b), whitened_left.T).T
    sigma = np.linalg.svd(whitened, compute_uv=False)
    modes = min(a.shape[0], b.shape[0], count - 1)
    return float(np.log1p(GAMMA * sigma ** 2).sum() / (modes * np.log1p(GAMMA)))


def controls():
    rng = np.random.default_rng(119)
    rows = rng.normal(size=(128, 6))
    rotated = rows @ np.linalg.qr(rng.normal(size=(6, 6)))[0]
    constant = np.ones_like(rows)
    same = transmission(rows, rotated)
    shuffled = transmission(rows, rotated[rng.permutation(len(rows))])
    assert geometry(constant)["excitation"] == transmission(rows, constant) == 0.0
    assert np.isclose(geometry(4 * rows)["excitation"], geometry(rotated)["excitation"])
    assert np.isclose(same, transmission(rows * 3, rotated * 0.2))
    assert geometry(rows + 20)["excitation"] < geometry(rows)["excitation"]
    assert np.isclose(geometry(rows + 20)["effectiveRank"], geometry(rows)["effectiveRank"])
    assert np.isclose(same, transmission(rows + 20, rotated - 10))
    assert shuffled < same
    return {"constantExcitation": 0.0, "constantTransmission": 0.0,
            "alignedTransmission": same, "shuffledTransmission": shuffled}


def collect(encoder, corpus):
    samples, answers = [], []
    for _, case, expected in corpus:
        request = prepare(json.dumps(case, ensure_ascii=False))
        _, entries, language = request
        vector = encoder.features(request, encoder.sections(request), "separate")
        mx.eval(vector)
        samples.append(vector)
        answers.append((language, expected, [UNAVAILABLE[language],
                                             *(source_answer(passage, language) for _, passage in entries)]))
    return tuple(mx.stack(items) for items in zip(*samples, strict=True)), answers


def geometry_by_language(readout, data, answers, width):
    query, sources, roles = data
    summary = {}
    for lang in UNAVAILABLE:
        select = mx.array([i for i, (language, _, _) in enumerate(answers) if language == lang])
        questions = query[select]
        mask = np.asarray(roles[select].sum(axis=-1)).reshape(-1) > 0
        context = mx.array(np.asarray(sources[select]).reshape(-1, width * 2)[mask])
        # Fix the two explicit role inputs for this probe so they cannot
        # explain transmission. The encoder still sees the revision prefix.
        queries, keys, values = readout.project(questions, context, mx.zeros((len(context), 2)))
        summary[lang] = {}
        for name, pooled, projections in (
            ("question", questions, {"query": queries}),
            ("source", context, {"key": keys, "value": values}),
        ):
            metrics = {stage: geometry(rows) for stage, rows in
                       (("fine", pooled[:, :width]), ("coarse", pooled[:, width:]), ("pooled", pooled))}
            for stage, endpoint in projections.items():
                metrics[stage] = {**geometry(endpoint), "transmissionFromPooled": transmission(pooled, endpoint)}
            summary[lang][name] = metrics
    return summary


def classification(model, features, answers):
    predictions = mx.argmax(model(*features), axis=-1).tolist()
    counts = {}
    for lang in UNAVAILABLE:
        pairs = [(expected, options[index]) for (language, expected, options), index
                 in zip(answers, predictions, strict=True) if language == lang]
        counts[lang] = {
            "cases": len(pairs),
            "correct": sum(expected == answer for expected, answer in pairs),
            "wrongIdentifiers": sum(answer != expected and answer != UNAVAILABLE[lang] for expected, answer in pairs),
            "correctAbstentions": sum(expected == answer == UNAVAILABLE[lang] for expected, answer in pairs),
        }
    return counts


def training_trial(encoder, probes):
    features, targets = training_features(encoder, "separate")
    q, s, roles = features
    valid = (roles.sum(axis=-1) > 0)[..., None]
    query_mean = q.mean(axis=0)
    source_mean = (s * valid).sum(axis=(0, 1)) / valid.sum()
    centered = (q - query_mean, s - source_mean, roles)
    trials = []
    for index, seed in enumerate(SEEDS):
        arms = (("baseline", features), ("centered", centered))
        for arm, inputs in arms if not index % 2 else reversed(arms):
            started = perf_counter()
            model, loss = fit_readout(encoder.width, inputs, targets, seed=seed)
            duration = perf_counter() - started
            drift = None
            if arm == "centered":
                reference, _ = probes["revision"]
                center_q, center_s, center_roles = reference
                before = model(center_q - query_mean, center_s - source_mean, center_roles)
                mx.eval(before)
                # Fold the fixed translation into linear biases for export.
                model.query.bias -= model.query.weight @ query_mean
                for layer in (model.key, model.value):
                    layer.bias -= layer.weight[:, :len(source_mean)] @ source_mean
                after = model(*reference)
                drift = float(mx.max(mx.abs(before - after)).item())
                assert drift < 1e-3 and bool(mx.all(mx.argmax(before, -1) == mx.argmax(after, -1)).item())
            trials.append({"seed": seed, "arm": arm, "fitSeconds": duration, "finalBatchLoss": loss,
                           "maxFoldedLogitDifference": drift,
                           "quality": {name: classification(model, *probe) for name, probe in probes.items()}})
    return trials


def audit(trial):
    report = {
        "paper": PAPER,
        "mlxVersion": version("mlx"),
        "numpyVersion": np.__version__,
        "backboneSha256": checkpoint_digest(BASE),
        "readoutSha256": checkpoint_digest(WEIGHTS),
        "gamma": GAMMA,
        "relativeRidge": RIDGE,
        "controls": controls(),
        "protocol": {
            "corpora": {"revision": "72 existing held-out revision requests",
                        "headingless": "78 existing headingless long-record requests"},
            "geometry": "Separate pooled PHOTON features with post-GELU queries and keys, linear values. "
                        "Source key and value "
                        "hold the two explicit role inputs at zero; the encoder still sees the revision prefix. "
                        "Padding-only source slots are excluded.",
            "quality": "Unguarded learned source selection with the original source-answer extraction.",
        },
    }
    engine = Engine()
    probes = {"revision": collect(engine.encoder, cases(True)), "headingless": collect(engine.encoder, long_cases())}
    report["geometry"] = {name: geometry_by_language(engine.readout, *probe, engine.encoder.width)
                          for name, probe in probes.items()}
    report["frozenReadoutQuality"] = {name: classification(engine.readout, *probe) for name, probe in probes.items()}
    if trial:
        report["protocol"]["training"] = (
            "A frozen encoder, 144 existing training requests, three matched seeds and identical minibatch "
            "orders and optimizer settings. The centered arm subtracts training-only means separately "
            "for question and valid source features. The means are folded into the query, key and value "
            "projection biases before evaluation."
        )
        report["centeredTraining"] = training_trial(engine.encoder, probes)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-trial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.training_trial), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(result + "\n")
    else:
        print(result)
