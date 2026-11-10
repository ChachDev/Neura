"""Independent mathematical first-order gradient checks for actual Neura CLI.

The ten fixed cases, coefficients and tolerances are the original audit probe.
Python float64 functions and central differences (h=1e-5) form the reference;
they do not call Neura or a tensor library to calculate expected derivatives.
CPU-only success explicitly does not establish CUDA correctness. A requested
CUDA binary must select CUDA successfully, without a fallback or skipped check.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from verify_device_execution import (ROOT, digest, display, events, read_weights,
                                     require, sources, validate_device)

ATOL, RTOL, DIFFERENCE_STEP = 2e-5, 1e-4, 1e-5


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def nr(values):
    return '[' + ', '.join(repr(x) for x in values) + ']'


p = list(map(f32, [-1.2, -.3, .8, 1.4, -.7, .2]))
matrix = 'tensor([' + nr(p[:3]) + ',' + nr(p[3:]) + '])'


def ce(logits, targets):
    loss = 0.
    for start in range(0, 6, 3):
        row = logits[start:start + 3]
        maximum = max(row)
        normal = math.log(sum(math.exp(x - maximum) for x in row))
        loss -= sum(t * (x - maximum - normal)
                    for x, t in zip(row, targets[start:start + 3])) / 2
    return loss


prob = list(map(f32, [.2, .3, .5, .1, .7, .2]))
prob_nr = 'tensor([' + nr(prob[:3]) + ',' + nr(prob[3:]) + '])'
target = list(map(f32, [.2, -.1, .5, .6, -.3, .4]))
coef = list(map(f32, [.3, -.4, .7, 1.1]))
CASES = [
    ('tanh_rational', 'Tensor[f32, 2, 3]', matrix, p,
     'mean(tanh((p * 1.3 + 0.2) / (p * p + 2.0)))',
     lambda a: sum(math.tanh((x * f32(1.3) + f32(.2)) / (x * x + 2)) for x in a) / 6),
    ('gram_shared_uses', 'Tensor[f32, 2, 3]', matrix, p,
     'sum(transpose(p) @ p)', lambda a: sum(sum(a[i:i + 3]) ** 2 for i in [0, 3])),
    ('weighted_gram', 'Tensor[f32, 2, 3]', matrix, p,
     'mean((p @ transpose(p)) * tensor([[0.3, -0.4], [0.7, 1.1]]))',
     lambda a: sum(coef[i * 2 + j] * sum(a[i * 3 + k] * a[j * 3 + k]
                                       for k in range(3)) for i in range(2) for j in range(2)) / 4),
    ('strided_reshape', 'Tensor[f32, 2, 3]', matrix, p,
     'mse(reshape(transpose(p), 6), tensor([0.2, -0.1, 0.5, 0.6, -0.3, 0.4]))',
     lambda a: sum((a[i] - t) ** 2 for i, t in zip([0, 3, 1, 4, 2, 5], target)) / 6),
    ('strided_broadcast_division', 'Tensor[f32, 2, 3]', matrix, p,
     'sum((transpose(p) + tensor([0.4, 0.6])) / (transpose(p) * transpose(p) + 2.0))',
     lambda a: sum((a[i * 3 + j] + f32([.4, .6][i])) / (a[i * 3 + j] ** 2 + 2)
                   for j in range(3) for i in range(2))),
    ('relu_rational', 'Tensor[f32, 2, 3]', matrix, p,
     'sum(relu(p * 1.7 + 0.15) / (p * p + 1.0))',
     lambda a: sum(max(x * f32(1.7) + f32(.15), 0) / (x * x + 1) for x in a)),
    ('empty_matmul', 'Tensor[f32, 2, 3]', matrix, p,
     'sum(p @ zeros(3, 0))', lambda a: 0.),
    ('scalar_broadcast', 'Tensor[f32]', 'tensor(0.7)', [f32(.7)],
     f'mean(tanh(p * {matrix}))', lambda a: sum(math.tanh(a[0] * x) for x in p) / 6),
    ('ce_logits', 'Tensor[f32, 2, 3]', matrix, p,
     f'cross_entropy(p, {prob_nr})', lambda a: ce(a, prob)),
    ('ce_soft_targets', 'Tensor[f32, 2, 3]', prob_nr, prob,
     f'cross_entropy({matrix}, p)', lambda a: ce(p, a)),
]


def program_and_references():
    functions, main, outputs, expected = [], ['fn main() -> unit:'], [], []
    for i, (name, ty, initial, values, expression, oracle) in enumerate(CASES):
        functions.append(f'fn loss_{i}(p: {ty}) -> Tensor[f32]:\n    return {expression}\n')
        main.append(f'    let (v{i}, g{i}) = value_and_grad(loss_{i}, {initial})')
        outputs.extend([f'v{i}', f'g{i}'])
        derivatives = []
        for j in range(len(values)):
            plus, minus = values.copy(), values.copy()
            plus[j] += DIFFERENCE_STEP
            minus[j] -= DIFFERENCE_STEP
            derivatives.append((oracle(plus) - oracle(minus)) / (2 * DIFFERENCE_STEP))
        expected.append((oracle(values), derivatives))
    main.append('    save_tensors("gradients.safetensors", (' + ', '.join(outputs) + '))')
    return ''.join(functions) + '\n'.join(main) + '\n', expected


def verify_run(binary, device, directory, source, expected, report):
    directory.mkdir()
    program = directory / 'main.nr'
    program.write_text(source, encoding='utf-8', newline='\n')
    arguments = ['run', str(program), '--device', device, '--json',
                 '--max-total-elements', '2000000']
    result = subprocess.run([str(binary), *arguments], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', timeout=60)
    record = {'binary': display(binary), 'device_request': device,
              'arguments': [x.replace(str(directory.parent), '${STAGE}') for x in arguments],
              'exit_code': result.returncode,
              'stdout': result.stdout.replace(str(directory.parent), '${STAGE}'),
              'stderr': result.stderr.replace(str(directory.parent), '${STAGE}')}
    report['commands'].append(record)
    require(result.returncode == 0, f'{device}: CLI failed: {record["stderr"]}')
    stderr = events(result.stderr)
    require(len(stderr) == 1 and stderr[0]['message_type'] == 'execution_device',
            f'{device}: expected exactly one device selection')
    info = stderr[0]['device']
    validate_device(info)
    selected = 'cuda' if device.startswith('cuda') else 'cpu'
    require(info['selected'] == selected, f'{device}: selected a different backend')
    report['cuda_exercised'] |= info['selected'] == 'cuda'
    weights = read_weights(directory / 'gradients.safetensors')
    require(set(weights) == {f'tuple.{i}' for i in range(2 * len(CASES))},
            'Mathematical output inventory differs')
    run = {'device': info, 'binary_sha256': digest(binary), 'checks': []}
    report['runs'].append(run)
    for i, case in enumerate(CASES):
        loss = weights[f'tuple.{2 * i}']['values'][0]
        gradient = weights[f'tuple.{2 * i + 1}']['values']
        want, derivatives = expected[i]
        require(weights[f'tuple.{2 * i}']['shape'] == [], 'Loss is not rank zero')
        expected_shape = [] if case[1] == 'Tensor[f32]' else [2, 3]
        require(weights[f'tuple.{2 * i + 1}']['shape'] == expected_shape,
                f'{case[0]}: gradient shape differs')
        require(len(gradient) == len(derivatives), f'{case[0]}: gradient size differs')
        require(abs(loss - want) <= ATOL + RTOL * abs(want),
                f'{case[0]}: loss {loss} differs from independent reference {want}')
        error = max(abs(x - y) for x, y in zip(gradient, derivatives))
        require(all(abs(x - y) <= ATOL + RTOL * abs(y) for x, y in zip(gradient, derivatives)),
                f'{case[0]}: gradient {gradient} differs from independent reference {derivatives}')
        run['checks'].append({'case': case[0], 'status': 'passed', 'loss': loss,
                              'reference_loss': want, 'max_gradient_abs_error': error,
                              'gradient': gradient, 'reference_gradient': derivatives})
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'dist/neura.exe')
    parser.add_argument('--cuda-binary', type=Path)
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/numerical-audit.json')
    args = parser.parse_args()
    cuda_requested = args.cuda_binary is not None or args.require_cuda
    binaries = [('cpu', args.binary.resolve())]
    if cuda_requested:
        binaries.append(('cuda:0', (args.cuda_binary or args.binary).resolve()))
    report = {'schema_version': 1, 'status': 'failed', 'cuda_requested': cuda_requested,
              'cuda_exercised': False, 'count': 0, 'runs': [], 'commands': [],
              'scope': 'Ten fixed mathematical first-order gradient cases per requested backend; no performance, universal accuracy or second-order AD claim.',
              'oracle': 'Independent Python float64 mathematical functions and central finite differences; f32 inputs and coefficient values; finite inputs away from ReLU kinks. Soft-target CE uses its documented unconstrained derivative.',
              'atol': ATOL, 'rtol': RTOL, 'central_difference_step': DIFFERENCE_STEP,
              'test_files': {display(Path(__file__).resolve()): digest(Path(__file__)),
                             'scripts/verify_device_execution.py': digest(ROOT / 'scripts/verify_device_execution.py')}}
    try:
        snapshot = sources()
        report['source_sha256'] = snapshot
        report['binaries'] = [{'device_request': device, 'path': display(binary),
                               'sha256': digest(binary)} for device, binary in binaries]
        source, expected = program_and_references()
        report['program_sha256'] = hashlib.sha256(source.encode('utf-8')).hexdigest()
        with tempfile.TemporaryDirectory(prefix='neura-numerical-audit-', dir=ROOT / 'target') as temp:
            stage = Path(temp).resolve()
            require(stage.parent == (ROOT / 'target').resolve(), 'Unexpected owned temporary directory')
            for device, binary in binaries:
                info = verify_run(binary, device, stage / device.replace(':', '-'),
                                  source, expected, report)
                report['cuda_exercised'] |= info['selected'] == 'cuda'
                report['count'] += len(CASES)
        require(report['cuda_exercised'] or not cuda_requested, 'Requested CUDA was not exercised')
        require(sources() == snapshot, 'Source changed during mathematical verification')
        for item in report['binaries']:
            require(digest(ROOT / item['path']) == item['sha256'], 'Binary changed during verification')
        for name, checksum in report['test_files'].items():
            require(digest(ROOT / name) == checksum, 'Verifier changed during verification')
        report['status'] = 'passed'
    except Exception as error:
        report['error'] = str(error)
        report['count'] = sum(len(run['checks']) for run in report['runs'])
    report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if report['status'] != 'passed':
        print(report.get('error', 'Mathematical verification failed'), file=sys.stderr)
        return 1
    print(f'{report["count"]} mathematical case/device checks passed; CUDA exercised: {report["cuda_exercised"]}; {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
