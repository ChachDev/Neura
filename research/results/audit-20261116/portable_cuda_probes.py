"""Independent CPU/CUDA portable primitive acceptance; Python standard library only.

Each fixture/device runs in its own process. Failures, unavailable hardware and
timeouts are retained and never suppress the remaining probes. Use --cpu-only
to validate the fixtures without attempting CUDA initialization.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import struct
import subprocess
import time


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', rounded))[0]


def add(a, b):
    return f32(a + b)


def mul(a, b):
    return f32(a * b)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor(shape, values):
    return {'shape': shape, 'values': values}


def fixture(name, source, expected, exact=False):
    return {'name': name, 'source': source, 'expected': expected,
            'atol': 0.0 if exact else 3e-6,
            'rtol': 0.0 if exact else 3e-6,
            'oracle': 'Python scalar arithmetic; explicit f32/BF16 rounding; no tensor library'}


def rope_reference(values, time, offset, gradient=False):
    """Flattened [B,H,T,4], adjacent pairs and independently computed angles."""
    result = []
    coefficients = [1.0, -2.0, 3.0, -4.0]
    for row in range(len(values) // 4):
        position = offset + row % time
        for pair in range(2):
            angle = position * 10000.0 ** (-pair / 2.0)
            cosine, sine = f32(math.cos(angle)), f32(math.sin(angle))
            index = row * 4 + pair * 2
            if gradient:
                a, b = coefficients[pair * 2:pair * 2 + 2]
                result.extend([add(mul(cosine, a), mul(sine, b)),
                               add(-mul(sine, a), mul(cosine, b))])
            else:
                a, b = values[index:index + 2]
                result.extend([add(mul(cosine, a), -mul(sine, b)),
                               add(mul(sine, a), mul(cosine, b))])
    return result


def probes():
    cases = []
    values = [257.0 / 256.0, 259.0 / 256.0, f32(-0.78), f32(0.007)]
    weights = [f32(v) for v in [2.01, 0.7, -3.02, 1.3]]
    output = [bf16(add(mul(bf16(values[r * 2]), bf16(weights[c])),
                       mul(bf16(values[r * 2 + 1]), bf16(weights[c + 2]))))
              for r in range(2) for c in range(2)]
    gradient = [bf16(add(bf16(weights[0]), bf16(weights[1]))),
                bf16(add(bf16(weights[2]), bf16(weights[3])))] * 2
    cases.append(fixture('bf16_2x2_rounding_and_gradient', '''fn loss(p: Tensor[f32,2,2]) -> Tensor[f32]:
    return sum(matmul_bf16(p,tensor([[2.01,0.7],[-3.02,1.3]])))
fn main() -> unit:
    let p=tensor([[1.00390625,1.01171875],[-0.78,0.007]])
    print("output",matmul_bf16(p,tensor([[2.01,0.7],[-3.02,1.3]])))
    let (value,gradient)=value_and_grad(loss,p)
    print("gradient",gradient)
''', {'output': tensor([2, 2], output),
      'gradient': tensor([2, 2], gradient)}, exact=True))

    scale = bf16(f32(1.2))
    # Both per-batch products and the BF16 broadcast reduction round before
    # the final cast back to the selected f32 parameter's dtype.
    broadcast_gradient = bf16(add(bf16(mul(bf16(f32(1.1)), scale)),
                                  bf16(mul(bf16(f32(1.2)), scale))))
    assert broadcast_gradient == 2.78125
    cases.append(fixture('bf16_broadcast_rounds_gradient_before_reduction', '''fn loss(p:Tensor[f32,1,1]) -> Tensor[f32]:
    return sum(matmul_bf16(p,tensor([[[1.1]],[[1.2]]])) * 1.2)
fn main() -> unit:
    let p=tensor([[1.0]])
    print("output",matmul_bf16(p,tensor([[[1.1]],[[1.2]]])))
    let (value,gradient)=value_and_grad(loss,p)
    print("gradient",gradient)
''', {'output': tensor([2, 1, 1], [bf16(f32(1.1)), bf16(f32(1.2))]),
      'gradient': tensor([1, 1], [broadcast_gradient])}, exact=True))

    for mode in ['ordinary', 'bf16']:
        for empty_kind, left, right, shape, expected in [
            ('contraction_zero', 'zeros(2,0)', 'zeros(0,3)', [2, 3], [0.0] * 6),
            ('batch_zero', 'zeros(0,2,2)', 'zeros(2,3)', [0, 2, 3], []),
        ]:
            expression = f'{left} @ {right}' if mode == 'ordinary' else f'matmul_bf16({left},{right})'
            cases.append(fixture(f'{mode}_{empty_kind}',
                                 f'fn main() -> unit:\n    print("output",{expression})\n',
                                 {'output': tensor(shape, expected)}, exact=True))

    values = [f32(i / 5.0 - 1.0) for i in range(16)]
    literal = ','.join(repr(v) for v in values)
    for offset in [0, 3, 999999]:
        source = f'''fn loss(p:Tensor[f32,2,2,1,4]) -> Tensor[f32]:
    return sum(rope(p,{offset},10000.0) * reshape(tensor([1.0,-2.0,3.0,-4.0]),1,1,1,4))
fn main() -> unit:
    let p=reshape(tensor([{literal}]),2,2,1,4)
    print("output",rope(p,{offset},10000.0))
    let (value,gradient)=value_and_grad(loss,p)
    print("gradient",gradient)
'''
        cases.append(fixture(f'rope_offset_{offset}_forward_and_weighted_gradient', source,
                             {'output': tensor([2, 2, 1, 4], rope_reference(values, 1, offset)),
                              'gradient': tensor([2, 2, 1, 4], rope_reference(values, 1, offset, True))}))

    transposed = [1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0]
    transposed_gradient = rope_reference(transposed, 2, 2, True)
    original_gradient = [transposed_gradient[t * 4 + width]
                         for width in range(4) for t in range(2)]
    cases.append(fixture('rope_transposed_input_forward_and_weighted_gradient', '''fn loss(p:Tensor[f32,1,1,4,2]) -> Tensor[f32]:
    return sum(rope(transpose(p,2,3),2,10000.0) * reshape(tensor([1.0,-2.0,3.0,-4.0]),1,1,1,4))
fn main() -> unit:
    let p=reshape(tensor([1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]),1,1,4,2)
    print("output",rope(transpose(p,2,3),2,10000.0))
    let (value,gradient)=value_and_grad(loss,p)
    print("gradient",gradient)
''', {'output': tensor([1, 1, 2, 4], rope_reference(transposed, 2, 2)),
      'gradient': tensor([1, 1, 4, 2], original_gradient)}))
    return cases


def strict_selection(stderr, requested):
    events = []
    problems = []
    for number, line in enumerate(stderr.splitlines(), 1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except (TypeError, ValueError):
            problems.append(f'stderr line {number} is not JSON: {line}')
    selections = [event.get('device') for event in events
                  if isinstance(event, dict) and event.get('message_type') == 'execution_device']
    if len(selections) != 1:
        problems.append(f'Expected exactly one execution_device event; got {len(selections)}')
    else:
        selected = selections[0]
        expected = 'cpu' if requested == 'cpu' else 'cuda'
        if selected.get('requested') != requested or selected.get('selected') != expected:
            problems.append(f'Strict device selection mismatch: {selected}')
        if selected.get('fallback_reason') is not None:
            problems.append(f'Unexpected device fallback: {selected}')
        if requested.startswith('cuda:') and (
                selected.get('ordinal') != int(requested.split(':')[1])
                or selected.get('cuda_compiled') is not True
                or selected.get('backend') != 'candle-cuda'):
            problems.append(f'CUDA ordinal/backend/build mismatch: {selected}')
    diagnostics = [event for event in events if not isinstance(event, dict)
                   or event.get('message_type') not in ('execution_device', 'metric')]
    if diagnostics:
        problems.append(f'Runtime diagnostics: {diagnostics}')
    return events, problems


def printed_tensors(stdout):
    result = {}
    pattern = re.compile(r'^([a-z_]+) Tensor\(shape=(\[[^\]]*\]), values=(\[[^\]]*\])\)$')
    for line in stdout.splitlines():
        match = pattern.fullmatch(line.strip())
        if not match:
            raise AssertionError(f'Unrecognized tensor output: {line}')
        label = match.group(1)
        if label in result:
            raise AssertionError(f'Duplicate output label: {label}')
        result[label] = tensor(ast.literal_eval(match.group(2)), ast.literal_eval(match.group(3)))
    return result


def compare_tensors(actual, expected, atol, rtol):
    problems = []
    if actual.keys() != expected.keys():
        problems.append(f'Output labels differ: actual={list(actual)}, expected={list(expected)}')
    maximum_error = 0.0
    for label, reference in expected.items():
        if label not in actual:
            continue
        observed = actual[label]
        if observed['shape'] != reference['shape']:
            problems.append(f'{label}: shape {observed["shape"]} != {reference["shape"]}')
        if len(observed['values']) != len(reference['values']):
            problems.append(f'{label}: wrong element count')
        for index, (value, target) in enumerate(zip(observed['values'], reference['values'])):
            error = abs(value - target)
            maximum_error = max(maximum_error, error)
            if not math.isfinite(value) or error > atol + rtol * abs(target):
                problems.append(f'{label}[{index}]: {value} != {target}; atol={atol}, rtol={rtol}')
    return problems, maximum_error


def run_case(binary, directory, case, device, timeout):
    directory.mkdir()
    source = directory / 'main.nr'
    source.write_text(case['source'], encoding='utf-8')
    command = [str(binary), 'run', str(source), '--device', device, '--json']
    record = {'name': case['name'], 'requested_device': device, 'command': command,
              'source': str(source), 'source_sha256': sha256(source),
              'expected': case['expected'], 'oracle': case['oracle'],
              'atol': case['atol'], 'rtol': case['rtol'], 'returncode': None,
              'stdout': '', 'stderr': '', 'status': 'failed', 'problems': []}
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=directory, capture_output=True,
                                encoding='utf-8', errors='replace', timeout=timeout)
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        events, selection_errors = strict_selection(result.stderr, device)
        record['stderr_events'] = events
        record['problems'].extend(selection_errors)
        if result.returncode != 0:
            record['problems'].append(f'Process failed with exit code {result.returncode}; retained stderr is authoritative')
        else:
            actual = printed_tensors(result.stdout)
            record['actual'] = actual
            problems, maximum_error = compare_tensors(actual, case['expected'], case['atol'], case['rtol'])
            record['maximum_absolute_oracle_error'] = maximum_error
            record['problems'].extend(problems)
        if not record['problems']:
            record['status'] = 'passed'
    except subprocess.TimeoutExpired as error:
        def decoded(value):
            return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value or ''
        record.update(timed_out=True, stdout=decoded(error.stdout), stderr=decoded(error.stderr))
        record['problems'].append(f'Process exceeded timeout {timeout}s')
    except Exception as error:
        record['problems'].append(f'{type(error).__name__}: {error}')
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        (directory / 'stdout.txt').write_text(record['stdout'], encoding='utf-8')
        (directory / 'stderr.txt').write_text(record['stderr'], encoding='utf-8')
        (directory / 'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--timeout', default=60.0, type=float)
    parser.add_argument('--cpu-only', action='store_true', help='Fixture/oracle verification only; do not start CUDA processes')
    args = parser.parse_args()
    if not re.fullmatch(r'cuda:[0-9]+', args.device) or int(args.device.split(':')[1]) > 2147483647:
        parser.error('--device must strictly select cuda:N with a supported nonnegative ordinal')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive and finite')
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = output.with_name(output.stem + '-artifacts')
    if output.exists() or artifacts.exists():
        parser.error('Report/artifacts already exist; select a new --output path')
    artifacts.mkdir()
    cases = probes()
    report = {'format': 'neura.audit.portable.cuda.primitives.v1', 'status': 'running',
              'binary': str(binary), 'binary_sha256': sha256(binary),
              'script': str(Path(__file__).resolve()), 'script_sha256': sha256(Path(__file__)),
              'platform': platform.platform(), 'python': platform.python_version(),
              'requested_device': args.device, 'cuda_attempted': not args.cpu_only,
              'cpu_only': args.cpu_only, 'scope': 'Small independent correctness and empty tensor probes; no throughput/memory claim',
              'artifacts': str(artifacts), 'processes': [], 'comparisons': []}
    started = time.monotonic()
    for index, case in enumerate(cases, 1):
        records = {}
        for device in ['cpu'] + ([] if args.cpu_only else [args.device]):
            record = run_case(binary, artifacts / f'{index:02}_{case["name"]}_{device.replace(":", "_")}',
                              case, device, args.timeout)
            report['processes'].append(record)
            records[device] = record
            print(f'{case["name"]} {device}: {record["status"]}', flush=True)
        if not args.cpu_only:
            cpu, cuda = records['cpu'], records[args.device]
            comparison = {'name': case['name'], 'status': 'failed', 'problems': []}
            if cpu['status'] == cuda['status'] == 'passed':
                problems, error = compare_tensors(cuda['actual'], cpu['actual'], case['atol'], case['rtol'])
                comparison.update(status='failed' if problems else 'passed', problems=problems,
                                  maximum_absolute_cpu_cuda_error=error)
            else:
                comparison['problems'].append('CPU/CUDA comparison not accepted because at least one process failed its independent oracle/device contract')
            report['comparisons'].append(comparison)
        report['elapsed_seconds'] = time.monotonic() - started
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    report['binary_unchanged'] = sha256(binary) == report['binary_sha256']
    failures = [row for row in report['processes'] + report['comparisons'] if row['status'] != 'passed']
    report['status'] = 'passed' if not failures and report['binary_unchanged'] else 'failed'
    report['failed_processes'] = sum(row['status'] != 'passed' for row in report['processes'])
    report['failed_comparisons'] = sum(row['status'] != 'passed' for row in report['comparisons'])
    report['elapsed_seconds'] = time.monotonic() - started
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'processes': len(report['processes']),
                      'failed_processes': report['failed_processes'], 'failed_comparisons': report['failed_comparisons'],
                      'report': str(output)}, ensure_ascii=False))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
