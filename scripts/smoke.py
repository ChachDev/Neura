"""Run the built Neura binary against shipped examples and record provenance.

This checks the executable; it does not replace cargo test or claim performance.
Usage: python scripts/smoke.py --binary dist/neura.exe
"""

import argparse
import ast
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_diagnostic(message):
    require(message['message_type'] == 'diagnostic', 'wrong message type')
    require(message['schema_version'] == 1, 'wrong schema version')
    require(re.fullmatch(r'NR-[A-Z]+-[0-9]{3}', message['code']), 'invalid code')
    span = message['primary_span']
    if span is None:
        require(message['phase'] in ('cli', 'load', 'internal'), 'source error lacks span')
        return
    source = ROOT / span['path']
    data = source.read_bytes()
    require(digest(source) == span['source_sha256'], 'source hash mismatch')
    require(0 <= span['byte_start'] <= span['byte_end'] <= len(data), 'invalid source range')
    data[:span['byte_start']].decode('utf-8')
    data[:span['byte_end']].decode('utf-8')
    require(span['line_start'] >= 1 and span['column_start'] >= 1, 'invalid location')
    for field in ('expected', 'actual'):
        if field in message:
            require(isinstance(message[field], dict), 'structured metadata must be an object')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/neura-smoke.json')
    args = parser.parse_args()
    binary = args.binary.resolve()
    cases = [
        (['--version'], 0),
        (['run', 'examples/hello.nr'], 0),
        (['run', 'examples/functions.nr'], 0),
        (['run', 'examples/tensors.nr'], 0),
        (['run', 'examples/linear_regression.nr'], 0),
        (['run', 'examples/train_mlp.nr'], 0),
        (['run', 'examples/modular'], 0),
        (['check', 'examples/modular', '--json'], 0),
        (['check', 'examples/data_training', '--json'], 0),
        (['check', 'examples/data_training/predict.nr', '--json'], 0),
        (['check', 'examples/unified_data', '--json'], 0),
        (['check', 'examples/next_token', '--json'], 0),
        (['check', 'examples/next_token/predict.nr', '--json'], 0),
        (['run', 'examples/unified_data'], 0),
        (['run', 'tests/fixtures/mlp_gradient.nr'], 0),
        (['check', 'examples/hello.nr', '--json'], 0),
        (['check', 'examples/shape_error.nr', '--json'], 1),
        (['check', 'examples/dynamic_guard.nr', '--json'], 0),
        (['check', 'examples/dynamic_guard.nr', '--json', '--strict'], 1),
        (['run', 'examples/dynamic_guard.nr', '--json'], 1),
    ]
    records = []

    def run_case(command, expected):
        result = subprocess.run([str(binary), *command], cwd=ROOT, capture_output=True,
                                text=True, encoding='utf-8', timeout=30)
        require(result.returncode == expected, f'{command}: {result.stderr} {result.stdout}')
        if '--json' in command:
            stream = result.stdout if command[0] == 'check' or (command[0] == 'new' and expected == 0) else result.stderr
            messages = [json.loads(line) for line in stream.splitlines()]
            require(messages, f'{command}: missing JSON records')
            for message in messages:
                if message['message_type'] == 'diagnostic':
                    validate_diagnostic(message)
                elif message['message_type'] == 'project_created':
                    require(message['schema_version'] == 1, 'wrong creation schema')
                    require(message['files'] == ['main.nr', 'model.nr', 'train.csv', 'validation.csv', 'predict.nr', 'README.md'], 'bad project files')
                    require(Path(message['path']).is_dir(), 'project was not created')
                else:
                    require(message['message_type'] == 'summary', 'unexpected JSON message')
                    require(message['schema_version'] == 1, 'wrong summary schema')
                    require(message['status'] in ('verified', 'guarded', 'invalid', 'unsupported'), 'bad check status')
            if command[0] == 'check':
                require(not result.stderr, 'check JSON leaked to stderr')
                require(messages[-1]['message_type'] == 'summary', 'missing final summary')
                require(all(m['message_type'] == 'diagnostic' for m in messages[:-1]),
                        'check requires diagnostics followed by one summary')
                summary = messages[-1]
                require(summary['diagnostics'] == len(messages) - 1, 'wrong diagnostic count')
                if summary['status'] in ('invalid', 'unsupported'):
                    require(len(messages) > 1, 'failed check lacks diagnostics')
                if expected == 0:
                    require(summary['status'] in ('verified', 'guarded'), 'successful check has rejected status')
            elif command[0] == 'new' and expected == 0:
                require(not result.stderr, 'new success has stderr')
                require(len(messages) == 1 and messages[0]['message_type'] == 'project_created',
                        'new requires one creation record')
            else:
                require(not result.stdout, 'failed run/new leaked stdout')
                require(all(m['message_type'] == 'diagnostic' for m in messages),
                        'failed run/new requires diagnostic records')
        records.append({'args': command, 'exit_code': result.returncode,
                        'stdout': result.stdout, 'stderr': result.stderr})

    for command, expected in cases:
        run_case(command, expected)
    with tempfile.TemporaryDirectory(prefix='neura-smoke-') as scratch:
        project = Path(scratch) / 'model with spaces'
        run_case(['new', str(project), '--json'], 0)
        generated_hashes = {p.name: digest(p) for p in sorted(project.iterdir())}
        run_case(['check', str(project), '--json'], 0)
        run_case(['run', str(project)], 0)
        run_case(['run', str(project / 'predict.nr')], 0)
        before_recreate = {p.name: digest(p) for p in sorted(project.iterdir())}
        run_case(['new', str(project), '--json'], 2)
        require(before_recreate == {p.name: digest(p) for p in sorted(project.iterdir())},
                'existing project was modified')
        next_token = Path(scratch) / 'next-token'
        next_token.mkdir()
        for name in ('main.nr', 'model.nr', 'predict.nr', 'train.csv', 'validation.csv'):
            shutil.copyfile(ROOT / 'examples/next_token' / name, next_token / name)
        run_case(['run', str(next_token)], 0)
        run_case(['run', str(next_token / 'predict.nr')], 0)
    output = next(record['stdout'] for record in records if record['args'] == ['run', 'examples/train_mlp.nr'])
    final_mse = float(re.search(r'final MSE:\s*(\S+)', output).group(1))
    predictions = ast.literal_eval(re.search(r'values=(\[[^\]]*\])', output).group(1))
    require(final_mse < 0.001, 'MLP loss target failed')
    require(len(predictions) == 4, 'wrong prediction count')
    require(all(abs(a - b) < 0.05 for a, b in zip(predictions, [-1, 1, 1, -1])), 'XOR predictions failed')
    modular = next(record['stdout'] for record in records if record['args'] == ['run', 'examples/modular'])
    require(modular == output, 'module boundaries changed MLP results')
    sources = sorted([*ROOT.glob('crates/**/*.rs'), *ROOT.glob('crates/**/Cargo.toml'),
                      *ROOT.glob('crates/neura-cli/templates/*'), *ROOT.glob('crates/neura-cli/assets/*'),
                      *ROOT.glob('examples/**/*.nr'), *ROOT.glob('examples/**/*.csv'),
                      *ROOT.glob('examples/**/*.tsv'), *ROOT.glob('examples/**/*.jsonl'),
                      *ROOT.glob('tests/fixtures/*.nr'), ROOT / 'scripts/smoke.py',
                      ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml'])
    binary_label = binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else str(binary)
    report = {'schema_version': 1, 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'passed', 'scope': 'built binary smoke; cargo test/fmt/clippy recorded separately',
              'platform': platform.platform(), 'binary': binary_label,
              'binary_sha256': digest(binary),
              'source_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
              'generated_project_sha256': generated_hashes,
              'mlp_final_mse': final_mse, 'mlp_predictions': predictions, 'cases': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'passed', 'cases': len(records), 'mlp_final_mse': final_mse,
                      'mlp_predictions': predictions, 'report': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
