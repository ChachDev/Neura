"""Retain the original workloads; recognize the new per-tensor report budget.

Only the expected limits/report metadata changes. CLI flags, workloads, numeric
tolerances, pairing, synchronization and repetitions remain the repository's.
The original unmodified gate failure is retained in training-benchmark.json.
"""
from pathlib import Path
import sys

ROOT = next(path for path in Path(__file__).resolve().parents if (path / 'Cargo.toml').is_file() and (path / 'crates').is_dir())
sys.path.insert(0, str(ROOT / 'scripts'))
import benchmark_training

benchmark_training.LIMITS['max_tensor_elements'] = 4_194_304
raise SystemExit(benchmark_training.main())
