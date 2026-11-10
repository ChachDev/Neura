"""Run the Neura trainer with a strict, completed-run inventory receipt.

Python only checks/copies artifacts and invokes Neura. It neither computes
gradients nor encodes native state. This is not a recovery journal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

FORMAT = "neura-custom-training-inventory"
VERSION = 1
OUTPUTS = {"training.nstate", "model.safetensors", "run.json", "_invoke.nr",
           "check.jsonl", "train.stdout.txt", "train.stderr.txt"}
MAX_BYTES = 64 * 1024 * 1024
MAX_FILES = 256
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(source: Path) -> dict[str, str]:
    files = {}
    size = 0
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"input symlinks are unsupported: {path}")
        if not path.is_file() or path.relative_to(source).as_posix() in OUTPUTS:
            continue
        size += path.stat().st_size
        if size > MAX_BYTES or len(files) >= MAX_FILES:
            raise ValueError("input inventory exceeds 256 files / 64 MiB")
        files[path.relative_to(source).as_posix()] = digest(path)
    if not {"main.nr", "model.nr", "train.csv", "validation.csv"} <= files.keys():
        raise ValueError("source needs main.nr, model.nr, train.csv and validation.csv")
    return files


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate receipt key: {key}")
        result[key] = value
    return result


def read_receipt(parent: Path) -> dict:
    receipt_path = parent / "run.json"
    if receipt_path.is_symlink() or receipt_path.stat().st_size > 256 * 1024:
        raise ValueError("receipt must be a regular file <= 256 KiB")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"),
                         object_pairs_hook=unique_object)
    keys = {"format", "version", "source_files", "neura_sha256", "launcher_sha256",
            "artifacts", "epochs_this_run", "parent_receipt_sha256", "driver_sha256"}
    if type(receipt) is not dict or set(receipt) != keys:
        raise ValueError("unknown receipt structure")
    if receipt["format"] != FORMAT or type(receipt["version"]) is not int or receipt["version"] != VERSION:
        raise ValueError("unknown receipt version/format")
    if type(receipt["epochs_this_run"]) is not int or receipt["epochs_this_run"] < 0:
        raise ValueError("invalid receipt epoch count")
    for field in ("neura_sha256", "launcher_sha256", "driver_sha256"):
        if type(receipt[field]) is not str or not HEX.fullmatch(receipt[field]):
            raise ValueError(f"invalid receipt hash: {field}")
    if receipt["parent_receipt_sha256"] is not None and (
        type(receipt["parent_receipt_sha256"]) is not str
        or not HEX.fullmatch(receipt["parent_receipt_sha256"])
    ):
        raise ValueError("invalid parent receipt hash")
    files = receipt["source_files"]
    if type(files) is not dict or not files or len(files) > MAX_FILES:
        raise ValueError("invalid receipt input inventory")
    for name, sha in files.items():
        if (not name or "\\" in name or ":" in name or name.startswith("/")
            or any(part in ("", ".", "..") for part in name.split("/"))
            or name in OUTPUTS or type(sha) is not str or not HEX.fullmatch(sha)):
            raise ValueError("invalid receipt input path/hash")
    if type(receipt["artifacts"]) is not dict or set(receipt["artifacts"]) != {"training.nstate", "model.safetensors"}:
        raise ValueError("unknown receipt artifact structure")
    for name, sha in receipt["artifacts"].items():
        artifact = parent / name
        if (type(sha) is not str or not HEX.fullmatch(sha) or artifact.is_symlink()
            or artifact.stat().st_size > MAX_BYTES or digest(artifact) != sha):
            raise ValueError(f"saved artifact hash mismatch: {name}")
    if digest(parent / "_invoke.nr") != receipt["driver_sha256"]:
        raise ValueError("saved invocation source hash mismatch")
    if inventory(parent) != files:
        raise ValueError("saved source inventory changed")
    return receipt


def run(args) -> Path:
    source = args.source.resolve(strict=True)
    neura = args.neura.resolve(strict=True)
    if args.destination.exists() or args.destination.is_symlink():
        raise ValueError("new run directory already exists")
    destination = args.destination.resolve()
    if not source.is_dir() or not neura.is_file():
        raise ValueError("source must be a directory and --neura an executable file")
    if destination == source or source in destination.parents:
        raise ValueError("new run must be outside the source directory")
    if destination.exists():
        raise ValueError("new run directory already exists")
    files = inventory(source)
    binary_sha = digest(neura)
    launcher_sha = digest(Path(__file__).resolve())
    parent = args.resume.resolve(strict=True) if args.resume else None
    parent_sha = None
    if parent:
        old = read_receipt(parent)
        if old["source_files"] != files:
            raise ValueError("model/trainer/data/settings inventory changed; start a fresh run")
        if old["neura_sha256"] != binary_sha or old["launcher_sha256"] != launcher_sha:
            raise ValueError("Neura executable or launcher changed; start a fresh run")
        parent_sha = digest(parent / "run.json")
        if destination == parent or parent in destination.parents:
            raise ValueError("new run must be outside its parent run")
    # No destination or executable process exists before identity checks pass.
    destination.mkdir()
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    if inventory(destination) != files:
        raise ValueError("source changed while copying")
    if parent:
        shutil.copyfile(parent / "training.nstate", destination / "training.nstate")
    # A native source invocation is the control interface; native state is
    # created/decoded exclusively by Neura save_state/load_state.
    epochs = "recipe()[3]" if args.epochs is None else str(args.epochs)
    driver = "from main import fit, verify\nfrom model import recipe\n\nfn main() -> unit:\n"
    driver += f"    fit({'true' if parent else 'false'}, {epochs})\n"
    if args.verify:
        driver += "    verify()\n"
    (destination / "_invoke.nr").write_text(driver, encoding="utf-8")
    checked = subprocess.run([str(neura), "check", "_invoke.nr", "--json"],
                             cwd=destination, capture_output=True)
    (destination / "check.jsonl").write_bytes(checked.stdout + checked.stderr)
    if checked.returncode:
        raise ValueError(f"static model/trainer check failed; see {destination / 'check.jsonl'}")
    trained = subprocess.run([str(neura), "run", "_invoke.nr", "--device", "cpu"],
                             cwd=destination, capture_output=True)
    (destination / "train.stdout.txt").write_bytes(trained.stdout)
    (destination / "train.stderr.txt").write_bytes(trained.stderr)
    if trained.returncode:
        raise ValueError(f"Neura training failed; incomplete run retained at {destination}")
    if inventory(source) != files or inventory(destination) != files or digest(neura) != binary_sha:
        raise ValueError("source/data/executable changed during training; receipt withheld")
    if parent and (digest(parent / "run.json") != parent_sha or read_receipt(parent) != old):
        raise ValueError("parent changed during training; receipt withheld")
    receipt = {"format": FORMAT, "version": VERSION, "source_files": files,
               "neura_sha256": binary_sha, "launcher_sha256": launcher_sha,
               "artifacts": {name: digest(destination / name) for name in ("training.nstate", "model.safetensors")},
               "epochs_this_run": args.epochs,
               "parent_receipt_sha256": parent_sha,
               "driver_sha256": digest(destination / "_invoke.nr")}
    # Resolve default epochs from the native counter, for receipt information
    # only. This is a reader of the existing format, not a state serializer.
    if args.epochs is None:
        payload = json.loads((destination / "training.nstate").read_text())["payload"]["items"]
        previous = 0
        if parent:
            previous = json.loads((parent / "training.nstate").read_text())["payload"]["items"][3]["value"]
        receipt["epochs_this_run"] = payload[3]["value"] - previous
    with (destination / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(trained.stdout.decode("utf-8", errors="replace"), end="")
    print(f"Completed run: {destination}")
    return destination


def main() -> int:
    # Native Neura and this launcher's captured streams use UTF-8 even when
    # Windows defaults redirected Python output to a legacy code page.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="model source directory (also accepts neura new output)")
    parser.add_argument("destination", type=Path, help="new, separate run directory")
    parser.add_argument("--neura", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="additional complete epochs; default from model.recipe")
    parser.add_argument("--resume", type=Path, help="successfully completed launcher run")
    parser.add_argument("--verify", action="store_true", help="enforce model validation cap after training")
    args = parser.parse_args()
    if args.epochs is not None and not 0 <= args.epochs <= 1_000_000:
        parser.error("--epochs must be between 0 and 1000000")
    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"custom trainer: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
