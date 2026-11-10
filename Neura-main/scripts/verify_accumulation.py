"""Independent float64 oracle for actual Neura gradient accumulation.

Fixed row-mean cross entropy, microbatches with unchanged parameters, and small
SGD/AdamW updates. No tensor library, throughput or general token-batch claim.
CPU-only success does not establish CUDA correctness; requested CUDA is strict.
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

ATOL, RTOL = 2e-5, 1e-4
LR = .03
HYPER = (.03, .9, .999, 1e-8, .01)


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def literal(value):
    if isinstance(value, (tuple, list)):
        return '[' + ', '.join(literal(x) for x in value) + ']'
    return repr(f32(value))


ROWS = [(1., .2, 0), (-.7, 1., 1), (.3, -.9, 0), (.8, .6, 1),
        (-.2, -.4, 1), (1.2, -.3, 0), (-1., .1, 1), (.1, 1.3, 0),
        (.5, -.6, 1), (-.4, .8, 0), (.9, .4, 0), (-.8, -.5, 1), (.2, -.7, 1)]
ROWS = [(f32(a), f32(b), c) for a, b, c in ROWS]
INITIAL = list(map(f32, [.2, -.3, .4, .1, .05, -.02]))
FUNCTIONS = """fn loss[B](p: (Tensor[f32, 2, 2], Tensor[f32, 2]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 2]) -> Tensor[f32]:
    return cross_entropy(x @ p[0] + p[1], y)

"""


def gradient(params, rows):
    """Analytic derivative of independent float64 row-mean CE."""
    result = [0.] * 6
    for a, b, label in rows:
        logits = [a * params[c] + b * params[2 + c] + params[4 + c] for c in range(2)]
        maximum = max(logits)
        exp = [math.exp(x - maximum) for x in logits]
        normal = math.fsum(exp)
        for c in range(2):
            delta = (exp[c] / normal - float(c == label)) / len(rows)
            result[c] += a * delta
            result[2 + c] += b * delta
            result[4 + c] += delta
    return result


def accumulate(mean, count, incoming, items):
    """Specified per-add f64 convex combination, then round stored mean to f32."""
    if count == 0:
        return list(map(f32, incoming)), items
    total = count + items
    return [f32(old * (count / total) + new * (items / total))
            for old, new in zip(mean, incoming)], total


def sgd(params, gradients):
    rate = f32(LR)
    return [f32(p - f32(rate * g)) for p, g in zip(params, gradients)]


def adamw(params, gradients, moments, step):
    rate, beta1, beta2, epsilon, decay = map(f32, HYPER)
    old_m, old_v = moments
    step += 1
    new_p, new_m, new_v = [], [], []
    for p, g, m, v in zip(params, gradients, old_m, old_v):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        correction = (m / (1 - beta1 ** step)) / (math.sqrt(v / (1 - beta2 ** step)) + epsilon)
        new_p.append(f32(p - rate * (correction + decay * p)))
        new_m.append(f32(m))
        new_v.append(f32(v))
    return new_p, (new_m, new_v), step


def tensors(rows):
    x = literal([[a, b] for a, b, _ in rows])
    y = literal([[float(label == c) for c in range(2)] for _, _, label in rows])
    return f'tensor({x})', f'tensor({y})'


def initial_nr():
    return f'(tensor({literal([INITIAL[:2], INITIAL[2:4]])}), tensor({literal(INITIAL[4:])}))'


def program_and_reference():
    main, outputs, checks = ['fn main() -> unit:'], [], []

    def line(text):
        main.append('    ' + text)

    def capture(check, name, expression, shape, expected):
        index = len(outputs)
        variable = f'output_{index}'
        line(f'let {variable} = {expression}')
        outputs.append(variable)
        check['tensors'].append({'name': name, 'key': f'tuple.{index}',
                                 'shape': shape, 'reference': list(expected)})
        return f'tuple.{index}'

    # A sum-based f32 implementation would overflow these finite operands.
    large = f32(3e38)
    line(f'let huge_a = tensor({literal([large, -large])})')
    line(f'let huge_b = tensor({literal([-large, large])})')
    line('let huge_state = grad_accum_add(grad_accum_add(grad_accum_init(huge_a), huge_a, 4), huge_b, 1)')
    line('assert(huge_state[1] == 5)')
    check = {'name': 'tensor_weighted_4_plus_1_finite_extremes', 'tensors': []}
    mean, _ = accumulate([large, -large], 4, [-large, large], 1)
    capture(check, 'mean', 'grad_accum_mean(huge_state)', [2], mean)
    checks.append(check)

    line(f'let initial = {initial_nr()}')
    # Distinct microbatch counts make an unweighted mean visibly wrong.
    x4, y4 = tensors(ROWS[:4])
    x1, y1 = tensors(ROWS[4:5])
    x5, y5 = tensors(ROWS[:5])
    line(f'let (loss_four, g_four) = value_and_grad(loss, initial, {x4}, {y4})')
    line(f'let (loss_one, g_one) = value_and_grad(loss, initial, {x1}, {y1})')
    line(f'let (loss_five, g_five) = value_and_grad(loss, initial, {x5}, {y5})')
    line('let uneven_state = grad_accum_add(grad_accum_add(grad_accum_init(initial), g_four, 4), g_one, 1)')
    line('assert(uneven_state[1] == 5)')
    line('let uneven_mean = grad_accum_mean(uneven_state)')
    full = gradient(INITIAL, ROWS[:5])
    wrong = [(a + b) / 2 for a, b in zip(gradient(INITIAL, ROWS[:4]), gradient(INITIAL, ROWS[4:5]))]
    require(max(abs(a - b) for a, b in zip(wrong, full)) > .05,
            'Uneven fixture does not distinguish wrong unweighted averaging')
    check = {'name': 'tuple_ce_gradient_uneven_4_plus_1', 'tensors': [], 'equivalent_pairs': []}
    for leaf, shape, begin, end in [(0, [2, 2], 0, 4), (1, [2], 4, 6)]:
        a = capture(check, f'accumulated_{leaf}', f'uneven_mean[{leaf}]', shape, full[begin:end])
        b = capture(check, f'full_batch_{leaf}', f'g_five[{leaf}]', shape, full[begin:end])
        check['equivalent_pairs'].append([a, b])
    checks.append(check)

    # Thirteen rows, microbatch=4, accumulation=3: windows 12 and 1 each epoch.
    # This covers a short last microbatch AND a short final accumulation window.
    for optimizer in ['sgd', 'adamw']:
        line(f'var {optimizer}_p = initial')
        if optimizer == 'adamw':
            line('var optimizer_state = adamw_init(adamw_p)')
        params, moments, step = INITIAL.copy(), ([0.] * 6, [0.] * 6), 0
        for epoch in range(2):
            for window_index, rows in enumerate([ROWS[:12], ROWS[12:]]):
                prefix = f'{optimizer}_{epoch}_{window_index}'
                line(f'var {prefix}_acc = grad_accum_init({optimizer}_p)')
                running, count = [0.] * 6, 0
                for micro_index, begin in enumerate(range(0, len(rows), 4)):
                    micro = rows[begin:begin + 4]
                    x, y = tensors(micro)
                    line(f'let {prefix}_x{micro_index} = {x}')
                    line(f'let ({prefix}_loss{micro_index}, {prefix}_g{micro_index}) = value_and_grad(loss, {optimizer}_p, {prefix}_x{micro_index}, {y})')
                    line(f'{prefix}_acc = grad_accum_add({prefix}_acc, {prefix}_g{micro_index}, dim({prefix}_x{micro_index}, 0))')
                    running, count = accumulate(running, count, list(map(f32, gradient(params, micro))), len(micro))
                line(f'assert({prefix}_acc[1] == {len(rows)})')
                line(f'let {prefix}_mean = grad_accum_mean({prefix}_acc)')
                x, y = tensors(rows)
                line(f'let ({prefix}_full_loss, {prefix}_full_g) = value_and_grad(loss, {optimizer}_p, {x}, {y})')
                check = {'name': f'{optimizer}_epoch_{epoch}_window_{window_index}',
                         'rows': len(rows), 'microbatch_rows': [len(rows[i:i + 4]) for i in range(0, len(rows), 4)],
                         'tensors': [], 'equivalent_pairs': []}
                full = gradient(params, rows)
                for leaf, shape, begin, end in [(0, [2, 2], 0, 4), (1, [2], 4, 6)]:
                    a = capture(check, f'accumulated_{leaf}', f'{prefix}_mean[{leaf}]', shape, running[begin:end])
                    b = capture(check, f'full_batch_{leaf}', f'{prefix}_full_g[{leaf}]', shape, full[begin:end])
                    check['equivalent_pairs'].append([a, b])
                if optimizer == 'sgd':
                    params = sgd(params, running)
                    line(f'sgd_p = sgd(sgd_p, {prefix}_mean, {repr(f32(LR))})')
                else:
                    params, moments, step = adamw(params, running, moments, step)
                    hyper = ', '.join(repr(f32(v)) for v in HYPER)
                    line(f'let ({prefix}_next_p, {prefix}_next_state) = adamw(adamw_p, {prefix}_mean, optimizer_state, {hyper})')
                    line(f'adamw_p = {prefix}_next_p')
                    line(f'optimizer_state = {prefix}_next_state')
                    line(f'assert(optimizer_state[2] == {step})')
                    check['optimizer_step'] = step
                for leaf, shape, begin, end in [(0, [2, 2], 0, 4), (1, [2], 4, 6)]:
                    capture(check, f'parameters_{leaf}', f'{optimizer}_p[{leaf}]', shape, params[begin:end])
                    if optimizer == 'adamw':
                        capture(check, f'moment_m_{leaf}', f'optimizer_state[0][{leaf}]', shape, moments[0][begin:end])
                        capture(check, f'moment_v_{leaf}', f'optimizer_state[1][{leaf}]', shape, moments[1][begin:end])
                checks.append(check)
        if optimizer == 'adamw':
            line('save_state("adamw.nstate", (adamw_p, optimizer_state))')
    line('save_tensors("outputs.safetensors", (' + ', '.join(outputs) + '))')
    return FUNCTIONS + '\n'.join(main) + '\n', checks


def close(actual, expected, name):
    require(len(actual) == len(expected), f'{name}: output size differs')
    require(all(map(math.isfinite, actual)), f'{name}: nonfinite output')
    error = max((abs(a - b) for a, b in zip(actual, expected)), default=0.)
    require(all(abs(a - b) <= ATOL + RTOL * abs(b) for a, b in zip(actual, expected)),
            f'{name}: max error {error}; actual={actual}, expected={expected}')
    return error


def verify(binary, device, directory, source, references, report):
    directory.mkdir()
    entry = directory / 'main.nr'
    entry.write_text(source, encoding='utf-8', newline='\n')
    command = [str(binary), 'run', str(entry), '--device', device, '--json',
               '--max-steps', '1000000', '--max-total-elements', '10000000',
               '--max-matmul-work', '10000000']
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding='utf-8', timeout=180)
    report['commands'].append({'arguments': [x.replace(str(directory.parent), '${STAGE}') for x in command],
                               'exit_code': result.returncode, 'stdout': result.stdout,
                               'stderr': result.stderr.replace(str(directory.parent), '${STAGE}')})
    require(result.returncode == 0, f'{device}: execution failed: {result.stderr}')
    event = events(result.stderr)
    require(len(event) == 1 and event[0]['message_type'] == 'execution_device', 'Unexpected diagnostics or missing device event')
    info = event[0]['device']
    validate_device(info)
    require(info['selected'] == ('cuda' if device.startswith('cuda') else 'cpu'), 'Requested backend was not exercised')
    report['cuda_exercised'] |= info['selected'] == 'cuda'
    actual = read_weights(directory / 'outputs.safetensors')
    expected_keys = {tensor['key'] for check in references for tensor in check['tensors']}
    require(set(actual) == expected_keys, 'Output inventory differs')
    run = {'device': info, 'binary_sha256': digest(binary), 'checks': []}
    report['runs'].append(run)
    for reference in references:
        errors = []
        for tensor in reference['tensors']:
            data = actual[tensor['key']]
            require(data['shape'] == tensor['shape'], f'{reference["name"]}: shape mismatch')
            errors.append(close(data['values'], tensor['reference'], reference['name'] + '/' + tensor['name']))
        for left, right in reference.get('equivalent_pairs', []):
            close(actual[left]['values'], actual[right]['values'], reference['name'] + '/micro-versus-full')
        run['checks'].append({'name': reference['name'], 'status': 'passed',
                              'max_abs_error': max(errors),
                              'rows': reference.get('rows'), 'microbatch_rows': reference.get('microbatch_rows'),
                              'optimizer_step': reference.get('optimizer_step')})
    state = json.loads((directory / 'adamw.nstate').read_text(encoding='utf-8'))
    require(state['format'] == 'neura-state' and state['version'] == 1, 'Unexpected state format')
    require(state['payload']['items'][1]['items'][2] == {'kind': 'i64', 'value': 4},
            'Serialized AdamW step does not match four completed windows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'dist/neura.exe')
    parser.add_argument('--cuda-binary', type=Path)
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/accumulation-numerics.json')
    args = parser.parse_args()
    requested = args.cuda_binary is not None or args.require_cuda
    binaries = [('cpu', args.binary.resolve())]
    if requested:
        binaries.append(('cuda:0', (args.cuda_binary or args.binary).resolve()))
    report = {'schema_version': 1, 'status': 'failed', 'cuda_requested': requested,
              'cuda_exercised': False, 'count': 0, 'runs': [], 'commands': [],
              'scope': 'Fixed row-mean CE: uneven4+1, finite extreme means, SGD/AdamW two epochs with13 rows, microbatch4, accumulation3 and trailing12+1 windows. No general token-batch, throughput or memory-savings claim.',
              'oracle': 'Independent Python float64 analytic softmax CE gradients, convex weighted running mean with per-add f32 storage, SGD and AdamW updates with f32 parameter/moment storage.',
              'atol': ATOL, 'rtol': RTOL,
              'test_files': {display(Path(__file__).resolve()): digest(Path(__file__)),
                             'scripts/verify_device_execution.py': digest(ROOT / 'scripts/verify_device_execution.py')}}
    try:
        snapshot = sources()
        report['source_sha256'] = snapshot
        report['binaries'] = [{'device_request': device, 'path': display(binary), 'sha256': digest(binary)}
                               for device, binary in binaries]
        source, references = program_and_reference()
        report['program_sha256'] = hashlib.sha256(source.encode()).hexdigest()
        with tempfile.TemporaryDirectory(prefix='neura-accumulation-', dir=ROOT / 'target') as temp:
            stage = Path(temp).resolve()
            require(stage.parent == (ROOT / 'target').resolve(), 'Unexpected owned probe directory')
            for device, binary in binaries:
                verify(binary, device, stage / device.replace(':', '-'), source, references, report)
                report['count'] += len(references)
        require(report['cuda_exercised'] or not requested, 'Requested CUDA was not exercised')
        require(sources() == snapshot, 'Source changed during verification')
        for binary in report['binaries']:
            require(digest(ROOT / binary['path']) == binary['sha256'], 'Binary changed during verification')
        for file, sha in report['test_files'].items():
            require(digest(ROOT / file) == sha, 'Verifier changed during verification')
        report['status'] = 'passed'
    except Exception as error:
        report['error'] = str(error)
        report['count'] = sum(len(run['checks']) for run in report['runs'])
    report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if report['status'] != 'passed':
        print(report.get('error', 'Accumulation verification failed'), file=sys.stderr)
        return 1
    print(f'{report["count"]} accumulation case/device checks passed; CUDA exercised: {report["cuda_exercised"]}; {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
