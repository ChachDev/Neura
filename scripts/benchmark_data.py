"""Compare Neura streaming and eager CSV scans in fresh processes.

Uses only the Python standard library. Both modes must use the same numeric
decoder, projection and checksum. This is not a comparison with other tools.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"x{i}" for i in range(1, 9)]
TARGETS = ["y"]
PERIOD = 257
COMMAND_TIMEOUT_SECONDS = 60
EAGER_VALUE_LIMIT = 32_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def display_path(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def source_fingerprints():
    files = {
        ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "rust-toolchain.toml",
        Path(__file__).resolve(),
    }
    extensions = {".rs", ".toml", ".nr", ".html", ".js", ".css", ".md"}
    files.update(path for path in (ROOT / "crates").rglob("*")
                 if path.is_file() and path.suffix in extensions)
    files.update((ROOT / "spec").glob("*.json"))
    return {display_path(path): digest(path) for path in sorted(files) if path.is_file()}


def write_dataset(path, rows):
    """Every number is a dyadic rational exactly representable as f32.

    x[j] = (((row * (2*j+1) + 17*j) mod 257) - 128) / 8,
    y = 2*x[0] - x[1]/2 + x[2] + 1/4. Row and j start at zero.
    """
    cycle = []
    checksums_n16 = []
    for row in range(PERIOD):
        numerators = [((row * (2 * j + 1) + 17 * j) % PERIOD) - 128
                      for j in range(len(FEATURES))]
        target_n16 = 4 * numerators[0] - numerators[1] + 2 * numerators[2] + 4
        values = [format(value / 8, ".8g") for value in numerators]
        values.append(format(target_n16 / 16, ".8g"))
        cycle.append((",".join(values) + "\n").encode("ascii"))
        checksums_n16.append(2 * sum(numerators) + target_n16)
    with path.open("xb", buffering=1024 * 1024) as output:
        output.write((",".join(FEATURES + TARGETS) + "\n").encode("ascii"))
        for row in range(rows):
            output.write(cycle[row % PERIOD])
    complete, remainder = divmod(rows, PERIOD)
    expected = (complete * sum(checksums_n16) + sum(checksums_n16[:remainder])) / 16
    return {
        "rows": rows, "feature_columns": FEATURES, "target_columns": TARGETS,
        "dtype": "f32", "encoding": "ASCII (UTF-8 subset)", "line_ending": "LF",
        "period_rows": PERIOD, "seed": None,
        "generator": "neura-dyadic-csv-v1",
        "feature_formula": "x[j]=(((row*(2*j+1)+17*j)%257)-128)/8; row,j start at 0",
        "target_formula": "y=2*x[0]-x[1]/2+x[2]+1/4",
        "checksum_definition": "sum of all projected feature and target f32 values, accumulated in f64",
        "expected_checksum": expected, "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def numeric(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"invalid {label}: {value!r}")
    return value


def run_scan(binary, dataset, mode, rows, batch_size, expected_checksum, repeat, order):
    command = [str(binary), "data", "scan", str(dataset), "--features", ",".join(FEATURES),
               "--targets", ",".join(TARGETS), "--batch", str(batch_size), "--mode", mode,
               "--json"]
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", timeout=COMMAND_TIMEOUT_SECONDS)
    wall_ms = (time.perf_counter() - started) * 1000
    require(result.returncode == 0,
            f"{mode} scan failed ({result.returncode}): {result.stderr} {result.stdout}")
    message = json.loads(result.stdout)
    require(isinstance(message, dict), "scanner output must be one JSON object")
    require(message.get("message_type") == "data_scan" and message.get("schema_version") == 1,
            "wrong scanner record/schema")
    require(message.get("mode") == mode, "scanner returned the wrong mode")
    expected_batches = (rows + batch_size - 1) // batch_size
    require(message.get("rows") == rows and message.get("batches") == expected_batches,
            f"{mode}: not all input rows/batches were consumed")
    checksum = numeric(message.get("checksum"), "checksum")
    require(checksum == expected_checksum,
            f"{mode}: checksum {checksum} differs from independent generator {expected_checksum}")
    numeric(message.get("elapsed_ms"), "elapsed_ms")
    require(message["elapsed_ms"] >= 0, "negative scanner time")
    peak = message.get("peak_working_set_bytes")
    require(peak is None or (isinstance(peak, int) and not isinstance(peak, bool) and peak > 0),
            "invalid OS peak memory metric")
    stats = message.get("stats", {})
    require(isinstance(stats, dict), "reader stats must be one JSON object")
    width = len(FEATURES) + len(TARGETS)
    require(stats.get("rows_read") == rows and stats.get("batches_read") == expected_batches,
            "reader counters do not match the scan")
    require(stats.get("numeric_values_copied") == rows * width,
            "numeric copy count does not cover the projected data")
    require(stats.get("batch_capacity_elements") == batch_size * width,
            "unexpected per-batch payload bound")
    require(stats.get("peak_batch_rows") == min(rows, batch_size),
            "unexpected largest batch row count")
    require(stats.get("bytes_read") == dataset.stat().st_size
            and stats.get("bytes_consumed") == dataset.stat().st_size,
            "reader did not consume the complete CSV byte stream")
    return {"repeat": repeat, "order": order, "mode": mode, "wall_ms": wall_ms,
            "inside_ms": message["elapsed_ms"], "peak_working_set_bytes": peak,
            "scanner": message, "stderr": result.stderr}


def spread(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summarize(records, mode):
    selected = [record for record in records if record["mode"] == mode]
    peaks = [record["peak_working_set_bytes"] for record in selected
             if record["peak_working_set_bytes"] is not None]
    return {"runs": len(selected), "wall_ms": spread([r["wall_ms"] for r in selected]),
            "inside_ms": spread([r["inside_ms"] for r in selected]),
            "peak_working_set_bytes": {"available_runs": len(peaks),
                                        **(spread(peaks) if peaks else {"median": None, "min": None, "max": None})},
            "batch_payload_bound_bytes": selected[0]["scanner"]["stats"]["batch_capacity_elements"] * 4}


def atomic_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "dist/neura.exe")
    parser.add_argument("--rows", type=positive_int, default=1_000_000)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--batch", type=positive_int, default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/data-benchmark.json")
    args = parser.parse_args()
    require(args.batch <= 65_536, "batch exceeds the reader limit")
    require(args.rows * (len(FEATURES) + len(TARGETS)) <= EAGER_VALUE_LIMIT,
            f"requested rows exceed the eager reference limit of {EAGER_VALUE_LIMIT} values")
    binary = args.binary.resolve(strict=True)
    require(binary.is_file(), "--binary must name an executable file")
    binary_hash = digest(binary)
    source_hashes = source_fingerprints()
    version = subprocess.run([str(binary), "--version"], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", timeout=COMMAND_TIMEOUT_SECONDS)
    require(version.returncode == 0, "cannot read Neura version")
    scratch = Path(tempfile.mkdtemp(prefix="neura-data-benchmark-"))
    dataset = scratch / "generated.csv"
    records = []
    try:
        configuration = write_dataset(dataset, args.rows)
        for repeat in range(1, args.repeats + 1):
            modes = ["stream", "eager"] if repeat % 2 else ["eager", "stream"]
            for mode in modes:
                record = run_scan(binary, dataset, mode, args.rows, args.batch,
                                  configuration["expected_checksum"], repeat, len(records) + 1)
                records.append(record)
                print(f"repeat {repeat}: {mode}, wall {record['wall_ms']:.1f} ms, "
                      f"inside {record['inside_ms']:.1f} ms, OS peak {record['peak_working_set_bytes']}",
                      file=sys.stderr)
        require(digest(dataset) == configuration["sha256"], "input dataset changed during trials")
        require(digest(binary) == binary_hash, "binary changed during trials")
        require(source_fingerprints() == source_hashes, "source files changed during trials")
        summaries = {mode: summarize(records, mode) for mode in ["stream", "eager"]}
        report = {
            "schema_version": 1, "status": "passed",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "same Neura CSV decoder/projection/checksum; streaming vs retained batches",
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(), "binary": display_path(binary),
            "binary_sha256": binary_hash, "binary_version": version.stdout.strip(),
            "source_sha256": source_hashes, "dataset": configuration,
            "batch_size": args.batch, "repeats_per_mode": args.repeats,
            "fresh_process_per_trial": True, "child_timeout_seconds": COMMAND_TIMEOUT_SECONDS,
            "cache_policy": "OS file cache is not flushed; mode order alternates between repeats",
            "memory_metric": "OS process high-water RSS/working set reported at scan completion; not allocator bytes",
            "summary": summaries, "trials": records,
        }
        atomic_report(args.output.resolve(), report)
        print(json.dumps({"status": "passed", "report": str(args.output.resolve()),
                          "rows": args.rows, "summary": summaries}, indent=2))
    finally:
        # Remove exactly the file and directory created by this run; never recurse.
        dataset.unlink(missing_ok=True)
        scratch.rmdir()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"data benchmark failed: {error}", file=sys.stderr)
        sys.exit(1)
