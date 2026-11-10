"""Probe existing Neura behavior for the November 2026 architecture review.

Uses only the built local executable and disposable source files. Invocation
latencies are recorded for reproducibility and are not training benchmarks.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def normalize(value, stage):
    if isinstance(value, str):
        return value.replace(str(stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
    if isinstance(value, list):
        return [normalize(item, stage) for item in value]
    if isinstance(value, dict):
        return {key: normalize(item, stage) for key, item in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'dist/neura.exe')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/direction-probes.json')
    args = parser.parse_args()
    binary = args.binary.resolve()
    cases = [
        ('static_shape_error', 'check', [], 1, 'NR-SHAPE-001', '''fn main() -> unit:
    let x = tensor([[1.0, 2.0]])
    let w = tensor([[1.0, 2.0]])
    print(x @ w)
'''),
        ('check_without_source_io', 'check', [], 0, None, '''fn main() -> unit:
    let data = data_batches("does-not-exist.csv", "x", "y", 16)
    print("CHECK_MUST_NOT_EXECUTE")
'''),
        ('grad_effect_restriction', 'check', [], 1, 'NR-UNSUPPORTED-011', '''fn loss(p: Tensor[f32, 1]) -> Tensor[f32]:
    for step in range(1):
        print("NO")
    return sum(p * p)
fn main() -> unit:
    let p = tensor([1.0])
    print(value_and_grad(loss, p))
'''),
        ('rank_three_matmul', 'check', [], 1, 'NR-SHAPE-001', '''fn main() -> unit:
    let x = tensor([[[1.0, 2.0]]])
    let w = tensor([[[1.0], [2.0]]])
    print(x @ w)
'''),
        ('allocation_budget_control', 'run', ['--max-steps', '1000000'], 0, None, '''fn main() -> unit:
    var x = zeros(128, 128)
    for step in range(1100):
        x = x + 0.0
    assert(item(sum(x)) == 0.0)
'''),
        ('cumulative_allocation_not_live_memory', 'run', ['--max-steps', '1000000'], 1, 'NR-RUNTIME-003', '''fn main() -> unit:
    var x = zeros(256, 256)
    for step in range(1100):
        x = x + 0.0
    assert(item(sum(x)) == 0.0)
'''),
    ]
    source_files = [
        'Cargo.lock', 'Cargo.toml', 'crates/neura-core/src/check.rs',
        'crates/neura-runtime/src/interpreter.rs', 'crates/neura-runtime/src/tensor.rs',
        'crates/neura-runtime/src/params.rs', 'crates/neura-data/src/annotations.rs',
    ]
    report = {
        'schema_version': 1,
        'status': 'running',
        'scope': 'Existing release behavior only. No GPU, live-memory measurement, performance comparison or agent evaluation.',
        'binary': {'path': binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else binary.name,
                   'sha256': digest(binary.read_bytes())},
        'test_file': {'path': 'research/direction_probe.py', 'sha256': digest(Path(__file__).read_bytes())},
        'source_sha256': {name: digest((ROOT / name).read_bytes()) for name in source_files},
        'platform': platform.platform(),
        'cases': [],
    }
    try:
        with tempfile.TemporaryDirectory(prefix='direction-', dir=ROOT / 'target') as temp:
            stage = Path(temp)
            for name, verb, options, expected_exit, expected_code, program in cases:
                source = stage / (name + '.nr')
                source.write_bytes(program.encode('utf-8'))
                command = [str(binary), verb, str(source), *options, '--json']
                started = time.perf_counter()
                result = subprocess.run(command, cwd=stage, capture_output=True, text=True,
                                        encoding='utf-8', timeout=15)
                elapsed = (time.perf_counter() - started) * 1000
                streams = {}
                diagnostics = []
                summaries = []
                for stream, contents in [('stdout', result.stdout), ('stderr', result.stderr)]:
                    messages = [json.loads(line) for line in contents.splitlines() if line]
                    streams[stream] = normalize(messages, stage)
                    for message in messages:
                        if message.get('message_type') == 'diagnostic':
                            span = message['primary_span']
                            require(span is not None, name + ': source diagnostic has no span')
                            require(span['source_sha256'] == digest(source.read_bytes()), name + ': source hash')
                            require(0 <= span['byte_start'] <= span['byte_end'] <= len(source.read_bytes()), name + ': span bounds')
                            diagnostics.append(message)
                        elif message.get('message_type') == 'summary':
                            summaries.append(message)
                require(result.returncode == expected_exit, name + ': unexpected exit code')
                if expected_code:
                    require(any(item['code'] == expected_code for item in diagnostics), name + ': expected diagnostic absent')
                else:
                    require(not diagnostics, name + ': unexpected diagnostic')
                if name == 'check_without_source_io':
                    require(len(summaries) == 1 and summaries[0]['status'] == 'verified', name + ': not verified')
                if name == 'cumulative_allocation_not_live_memory':
                    require(any('Cumulative tensor allocation budget exhausted' in item['message'] for item in diagnostics), name + ': wrong runtime failure')
                report['cases'].append({
                    'name': name, 'status': 'passed', 'program': program,
                    'program_sha256': digest(source.read_bytes()),
                    'command': ['neura', verb, '${STAGE}/' + source.name, *options, '--json'],
                    'expected_exit_code': expected_exit, 'exit_code': result.returncode,
                    'invocation_latency_ms_not_benchmark': round(elapsed, 3), **streams,
                })
        require(digest(binary.read_bytes()) == report['binary']['sha256'], 'Binary changed during probes')
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['count'] = len(report['cases'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': report['status'], 'count': report['count'], 'report': str(args.output)}))


if __name__ == '__main__':
    main()
