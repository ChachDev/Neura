"""Resident f32 LLM acceptance, with a CPU-only default and no implicit GPU probe.

This small fixture checks execution contracts, resume, checkpoints, GQA/KV cache,
and LoRA. It does not establish model quality, large-model fit or GPU performance.
Pass an explicit wgpu-resident:N only on a machine where hardware testing is wanted.
Python 3.10+, standard library only.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import re
import time

from verify_lm_extensions import Runner, workflow, adaptation, digest, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="portable-cpu")
    parser.add_argument("--native-gqa", action="store_true", help="Exercise compact grouped attention")
    parser.add_argument("--stateless-shuffle", action="store_true", help="Exercise versioned stateless window order")
    parser.add_argument("--loss-chunk-size", type=int, default=0, help="Exercise fused vocabulary-chunked loss (1..65536)")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if args.device != "portable-cpu" and not re.fullmatch(r"wgpu-resident:[0-9]+", args.device):
        parser.error("Use portable-cpu or an explicit wgpu-resident:N")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be finite and positive")
    if not 0 <= args.loss_chunk_size <= 65536:
        parser.error("Loss chunk size must be 0 (disabled) or 1..65536")
    output = args.output.resolve()
    root = output.with_suffix("").with_name(output.stem + "-artifacts")
    root.mkdir(parents=True, exist_ok=False)
    runner = Runner(args.binary.resolve(), root, args.timeout)
    report = {
        "schema_version": 1,
        "contract": "neura.portable-f32.v1",
        "requested_device": args.device,
        "hardware_requested": args.device.startswith("wgpu-resident:"),
        "hardware_tested": False,
        "platform": platform.platform(),
        "binary_sha256": digest(args.binary.resolve()),
        "scope": "tiny deterministic software contract fixture; not quality or large-model fit",
        "native_gqa": args.native_gqa,
        "stateless_shuffle": args.stateless_shuffle,
        "loss_chunk_size": args.loss_chunk_size,
    }
    started = time.monotonic()
    try:
        corpus = root / "documents.jsonl"
        documents = [
            {"split": "train", "text": "small models learn from clear examples. " * 2},
            {"split": "train", "text": "a language can describe a tensor and its gradient. " * 2},
            {"split": "validation", "text": "a clear example describes a small model."},
            {"split": "test", "text": "this held out document checks generation."},
        ]
        corpus.write_text("".join(json.dumps(x) + "\n" for x in documents), encoding="utf-8")
        options = ["--architecture", "modern", "--kv-heads", 1, "--tie-embeddings", "on", "--ffn-width", 16]
        if args.native_gqa:
            options.extend(["--native-gqa", "on"])
        if args.stateless_shuffle:
            options.extend(["--corpus-profile", "scalable", "--shuffle", "stateless"])
        if args.loss_chunk_size:
            options.extend(["--loss-chunk-size", args.loss_chunk_size])
        full, report["modern"] = workflow(
            runner, root, corpus, args.device, "modern-gqa",
            options,
        )
        train = report["modern"]["train"]
        capabilities = train["capabilities"]
        if capabilities["numerical_contract"] != report["contract"] or capabilities["error_fallback"]:
            raise AssertionError("Wrong arithmetic contract or hidden fallback")
        if capabilities["full_gpu_execution"] != report["hardware_requested"]:
            raise AssertionError("Reference execution must not claim GPU coverage")
        stats = train["portable_stats"]
        if stats["dispatches"] == 0 or stats["peak_bytes"] < stats["live_bytes"]:
            raise AssertionError("Missing or inconsistent resident allocation/dispatch counters")
        report["hardware_tested"] = report["hardware_requested"]
        report["lora"] = adaptation(runner, root, full, args.device)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["command_count"] = len(runner.commands)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "commands": report["command_count"], "report": str(output)}))


if __name__ == "__main__":
    main()
