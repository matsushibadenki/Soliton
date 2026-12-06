#!/usr/bin/env python3
"""Check the intended compiler AIR change for the BF16-only MLX SDPA patch."""

import argparse
import hashlib
import json
from pathlib import Path
import re


EXPECTED = "sdpa_vector_2pass_1_bfloat16_t_512_512"
DEFINITION = re.compile(
    r"^define [^\n]*? @(sdpa_vector_[A-Za-z0-9_]+)\([^\n]*\{\n.*?^\}",
    re.MULTILINE | re.DOTALL,
)


def read_air(path):
    data = path.read_bytes()
    text = data.decode()
    definitions = {}
    for match in DEFINITION.finditer(text):
        name = match[1]
        if name in definitions:
            raise ValueError(f"Duplicate SDPA definition: {name}")
        definitions[name] = hashlib.sha256(match[0].encode()).hexdigest()
    target = re.search(r'^target triple = "([^"]+)"$', text, re.MULTILINE)
    compiler = re.search(r'^!\d+ = !\{!"(Apple metal version [^"]+)"\}$', text, re.MULTILINE)
    # The reviewed translation unit has 82 vector kernels across three dtypes.
    if len(definitions) != 82 or not target or not compiler:
        raise ValueError(f"Expected complete Metal compiler AIR for SDPA: {path}")
    attributes = tuple(line for line in text.splitlines() if line.startswith("attributes #"))
    if not attributes:
        raise ValueError(f"Missing function attributes: {path}")
    return {"sha256": hashlib.sha256(data).hexdigest(), "target": target[1],
            "compiler": compiler[1], "definitions": definitions, "attributes": attributes}


def compare(base, candidate):
    for key in ("target", "compiler", "attributes"):
        if base[key] != candidate[key]:
            raise ValueError(f"Different compiler AIR {key}")
    left, right = base["definitions"], candidate["definitions"]
    if left.keys() != right.keys():
        raise ValueError("The vector SDPA kernel inventories differ")
    changed = sorted(name for name in left if left[name] != right[name])
    if changed != [EXPECTED]:
        raise ValueError(f"Unexpected changed AIR definitions: {changed}")
    return {"scope": "Textual compiler AIR function definitions; machine code and spills unmeasured",
            "compiler": base["compiler"], "target": base["target"],
            "kernelCount": len(left), "identicalKernels": len(left) - len(changed),
            "changedKernels": changed,
            "filesSha256": {"base": base["sha256"], "candidate": candidate["sha256"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(read_air(args.base), read_air(args.candidate)), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
