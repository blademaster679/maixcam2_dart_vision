#!/usr/bin/env python3
"""Check the selected V1 source/config/model contract without accessing a device."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-model", action="store_true",
                        help="Require the separately supplied V6 model binary as well as source/metadata")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "config/baselines/v1.json").read_text())
    problems = []

    def check(relative, expected):
        path = ROOT / relative
        if not path.is_file():
            problems.append("missing: " + relative)
        elif sha(path) != expected:
            problems.append("SHA256 differs: " + relative)

    for group in ("source_sha256", "test_source_sha256"):
        for relative, expected in manifest[group].items():
            check(relative, expected)
    profile = manifest["configuration"]
    check(profile["file"], profile["sha256"])
    model = manifest["model"]
    check(model["manifest_file"], model["manifest_sha256"])
    absent_binaries = []
    for relative, expected in model["files_sha256"].items():
        if relative.endswith(".axmodel") and not (ROOT / relative).is_file() and not args.require_model:
            absent_binaries.append(relative)
            continue
        check(relative, expected)
    if problems:
        print("V1 baseline check failed:")
        for problem in problems:
            print("  " + problem)
        return 1
    print("Stable V1/V6 source/config contract matches the selected profile (27 sources, 2 tests).")
    if absent_binaries:
        print("V6 binary absent; runtime model was not verified. Supply it and rerun with --require-model.")
    else:
        print("V6 runtime model hashes match. This check does not validate real-time camera behavior.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
