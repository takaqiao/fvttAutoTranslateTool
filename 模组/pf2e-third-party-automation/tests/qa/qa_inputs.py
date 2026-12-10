import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(root, entry):
    file = (root / entry["path"]).resolve()
    if digest(file) != entry["sha256"]:
        raise SystemExit(f"Frozen SHA-256 differs: {file}")
    return file


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="QA input paths and expected SHA-256 values")
    parser.add_argument("--output", type=Path, help="result directory (default: directory containing inputs)")
    parser.add_argument("--label", default="final", help="candidate result file stem")
    return parser


def locations(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        raise SystemExit("Invalid label")
    root = args.inputs.resolve().parent
    inputs = json.loads(args.inputs.read_bytes())
    source = (root / inputs["source"]).resolve(strict=True)
    output = args.output.resolve() if args.output else root
    if output == source or source in output.parents:
        raise SystemExit("Choose an output directory outside the tested module")
    output.mkdir(exist_ok=True, parents=True)
    return inputs, root, source, output


def tests_at(source):
    return {path.relative_to(source).as_posix() for folder in ("tests", "tools")
            for path in (source / folder).rglob("*.test.mjs") if path.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
