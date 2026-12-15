"""Prepare a compact copy of the pinned PHOTON encoder for memory-mapped lookup."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from context_semantic import EMBEDDING_INPUT, verified_asset


def prepare(directory):
    import numpy as np
    import onnx

    source = verified_asset(directory, "model_quantized.onnx")
    model = onnx.load(source)
    table = next(tensor for tensor in model.graph.initializer
                 if tensor.name == "embeddings.word_embeddings.weight_quantized")
    lookup = next(node for node in model.graph.node if table.name in node.input)
    attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in lookup.attribute}
    if (lookup.op_type != "Gather" or tuple(lookup.input) != (table.name, "input_ids")
            or tuple(lookup.output) != (EMBEDDING_INPUT,) or attributes not in ({}, {"axis": 0})):
        raise ValueError("Unexpected token embedding lookup in the pinned model")
    embeddings = onnx.numpy_helper.to_array(table)
    model.graph.input.append(onnx.helper.make_tensor_value_info(
        EMBEDDING_INPUT, onnx.TensorProto.UINT8, ["batch_size", "sequence_length", embeddings.shape[1]],
    ))
    model.graph.initializer.remove(table)
    model.graph.node.remove(lookup)
    onnx.checker.check_model(model)

    # Validate both temporary files before replacing the installed copies.
    with TemporaryDirectory(dir=directory, prefix=".prepare-") as temporary:
        stage = Path(temporary)
        onnx.save(model, stage / "model_compact.onnx")
        np.save(stage / "word_embeddings.npy", embeddings, allow_pickle=False)
        for name in ("model_compact.onnx", "word_embeddings.npy"):
            verified_asset(stage, name)
        for name in ("model_compact.onnx", "word_embeddings.npy"):
            (stage / name).replace(directory / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(args.directory)
