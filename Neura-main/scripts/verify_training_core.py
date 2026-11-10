"""Independent stdlib-only numeric checks of the actual Neura CLI.

Correctness fixtures, not a quality, speed, memory, GPU or general-resume claim.
No Python tensor library and no calls into Neura's implementation are used by
the reference arithmetic. Every runtime result is read from an owned probe file.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MASK = (1 << 64) - 1
ALGORITHM = 'splitmix64-box-muller-f64-v1'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def bits(value):
    return struct.pack('<f', value).hex()


def close(actual, expected, tolerance=2e-6):
    require(len(actual) == len(expected), 'Numeric output length differs')
    error = max((abs(a - e) for a, e in zip(actual, expected)), default=0.0)
    require(all(map(math.isfinite, actual)) and error <= tolerance,
            f'Numeric mismatch: max abs error {error}, limit {tolerance}; {actual} vs {expected}')
    return error


def normal(seed, count):
    """Specified SplitMix64 integer recurrence and independent math Box-Muller."""
    state = seed

    def draw():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    output = []
    while len(output) < count:
        a, b = draw(), draw()
        u1, u2 = ((a >> 11) + 1.0) * 2.0 ** -53, (b >> 11) * 2.0 ** -53
        radius, theta = math.sqrt(-2.0 * math.log(u1)), math.tau * u2
        output.extend([f32(radius * math.cos(theta)), f32(radius * math.sin(theta))])
    return output[:count]


def ce(logits, targets):
    """Mean soft-target cross entropy, and derivatives in both operands."""
    rows, width = len(logits), len(logits[0])
    loss, dx, dy = 0.0, [], []
    for x, y in zip(logits, targets):
        maximum = max(x)
        log_partition = math.log(math.fsum(math.exp(v - maximum) for v in x))
        log_prob = [v - maximum - log_partition for v in x]
        loss -= math.fsum(q * lp for q, lp in zip(y, log_prob)) / rows
        dx.extend((math.fsum(y) * math.exp(lp) - q) / rows for lp, q in zip(log_prob, y))
        dy.extend(-lp / rows for lp in log_prob)
    require(width > 0, 'Empty reference class axis')
    return f32(loss), list(map(f32, dx)), list(map(f32, dy))


def adam(params, gradients, moments, step, hyper):
    lr, beta1, beta2, epsilon, decay = map(f32, hyper)
    m, v = moments
    step += 1
    next_params, next_m, next_v = [], [], []
    for p, g, old_m, old_v in zip(params, gradients, m, v):
        moment = beta1 * old_m + (1.0 - beta1) * g
        variance = beta2 * old_v + (1.0 - beta2) * g * g
        update = (moment / (1.0 - beta1 ** step)) / (math.sqrt(variance / (1.0 - beta2 ** step)) + epsilon)
        next_params.append(f32(p - lr * (update + decay * p)))
        next_m.append(f32(moment))
        next_v.append(f32(variance))
    return next_params, (next_m, next_v), step


def weights(path):
    data = path.read_bytes()
    require(len(data) >= 10, 'Truncated safetensors file')
    header_bytes = struct.unpack('<Q', data[:8])[0]
    require(2 <= header_bytes <= 1024 * 1024 and 8 + header_bytes <= len(data), 'Bad safetensors header')
    header = json.loads(data[8:8 + header_bytes])
    payload, result, intervals = data[8 + header_bytes:], {}, []
    for key, tensor in header.items():
        if key == '__metadata__':
            continue
        require(tensor['dtype'] == 'F32', 'Probe output is not F32')
        count = math.prod(tensor['shape'])
        begin, end = tensor['data_offsets']
        require(0 <= begin <= end <= len(payload) and end - begin == count * 4, 'Invalid tensor offsets')
        values = list(struct.unpack(f'<{count}f', payload[begin:end]))
        require(all(map(math.isfinite, values)), 'Nonfinite probe output')
        result[key] = {'shape': tensor['shape'], 'values': values, 'bits': payload[begin:end].hex()}
        intervals.append((begin, end))
    require(all(a[1] <= b[0] for a, b in zip(sorted(intervals), sorted(intervals)[1:])), 'Overlapping tensors')
    return result


def literal(value):
    if isinstance(value, list):
        return '[' + ', '.join(literal(item) for item in value) + ']'
    value = f32(value)
    require(math.isfinite(value), 'Only finite fixture literals are emitted')
    return repr(value) if '.' in repr(value) or 'e' in repr(value) else repr(value) + '.0'


class Probes:
    def __init__(self, binary, directory):
        self.binary, self.directory = binary, directory
        self.commands, self.assertions, self.counter = [], [], 0

    def run(self, body, functions='', expected=0, code=None):
        self.counter += 1
        path = self.directory / f'probe-{self.counter}.nr'
        source = functions + '\nfn main() -> unit:\n' + ''.join('    ' + line + '\n' for line in body)
        path.write_text(source, encoding='utf-8', newline='\n')
        arguments = [str(self.binary), 'run', str(path)] + (['--json'] if expected else [])
        output = subprocess.run(arguments, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=60)
        require(output.returncode == expected,
                f'Probe {self.counter}: exit {output.returncode}, expected {expected}: {output.stdout} {output.stderr}\n{source}')
        diagnostic = None
        if expected:
            diagnostic = json.loads(output.stderr)
            require(diagnostic['message_type'] == 'diagnostic' and diagnostic['phase'] != 'internal', 'Not a localized user diagnostic')
            if code:
                require(diagnostic['code'] == code, f'Wrong diagnostic: {diagnostic}')
            span = diagnostic.get('primary_span')
            require(span and span['source_sha256'] == sha(source.encode()), 'Diagnostic is not bound to the probe source')
        else:
            require(not output.stderr, f'Unexpected stderr: {output.stderr}')
        self.commands.append({'probe': path.name, 'source_sha256': sha(source.encode()), 'exit_code': output.returncode, 'diagnostic_code': diagnostic['code'] if diagnostic else None})
        return output

    def record(self, name, **details):
        self.assertions.append({'name': name, 'status': 'passed', **details})

    def cli(self, *arguments):
        output = subprocess.run([str(self.binary), *map(str, arguments), '--json'], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=60)
        require(output.returncode == 0 and not output.stderr, f'Workflow failed: {output.stdout} {output.stderr}')
        self.commands.append({'arguments':[str(arg).replace(str(self.directory), '${PROBE}') for arg in arguments], 'exit_code':output.returncode})
        return json.loads(output.stdout)


def verify_random(probe):
    probe.run(['let a = randn(42, 2, 3)', 'let repeated = randn(42, 2, 3)',
               'let odd = randn(42, 3)', 'let scalar = randn(42)', 'let other = randn(43, 6)',
               'let empty = randn(42, 0)', 'save_tensors("random.safetensors", (a, repeated, odd, scalar, other, empty))'])
    saved = weights(probe.directory / 'random.safetensors')
    error = close(saved['tuple.0']['values'], normal(42, 6), 2e-7)
    close(saved['tuple.4']['values'], normal(43, 6), 2e-7)
    require(saved['tuple.0']['bits'] == saved['tuple.1']['bits'], 'Same explicit seed changed')
    require(saved['tuple.2']['bits'] == saved['tuple.0']['bits'][:3 * 8], 'Odd shape changed draw order')
    require(saved['tuple.3']['shape'] == [] and saved['tuple.3']['bits'] == saved['tuple.0']['bits'][:8], 'Scalar seed draw differs')
    require(saved['tuple.5']['shape'] == [0] and saved['tuple.5']['values'] == [], 'Zero dimension not retained')
    require(saved['tuple.0']['bits'] != saved['tuple.4']['bits'], 'Different seeds produced identical fixture')
    probe.record('seeded RNG matches independent SplitMix64/Box-Muller vectors, scalar/odd/empty shapes and stateless repeatability', algorithm=ALGORITHM, seed42=normal(42, 6), max_abs_error=error, cross_platform_bitwise_promised=False)
    probe.run(['let value = draw(-1)'], 'fn draw(seed: i64) -> Tensor[f32, 2]:\n    return randn(seed, 2)\n', 1, 'NR-RANDOM-101')
    probe.record('negative dynamic random seed is rejected at the real runtime boundary')


def verify_ce(probe):
    x = [[f32(v) for v in row] for row in [[1.25, -.75, .5], [.125, 2.5, -1.5]]]
    y = [[f32(v) for v in row] for row in [[.2, .3, .5], [.6, .1, .3]]]
    functions = 'fn loss(p: (Tensor[f32, 2, 3], Tensor[f32, 2, 3])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\n'
    body = [f'let x = tensor({literal(x)})', f'let y = tensor({literal(y)})', 'let (value, grad) = value_and_grad(loss, (x, y))', 'save_tensors("ce.safetensors", (value, grad[0], grad[1]))']
    probe.run(body, functions)
    saved = weights(probe.directory / 'ce.safetensors')
    expected = ce(x, y)
    errors = [close(saved[f'tuple.{index}']['values'], [value] if index == 0 else value) for index, value in enumerate(expected)]
    probe.record('cross entropy forward and both logits/soft-target gradients match stable independent f64 reference', max_abs_errors=errors)
    step, expressions, derivatives = .02, [], []
    for row in range(2):
        for column in range(3):
            for sign in [1, -1]:
                changed = [list(values) for values in x]
                changed[row][column] = f32(changed[row][column] + sign * step)
                expressions.append(f'cross_entropy(tensor({literal(changed)}), y)')
            derivatives.append(saved['tuple.1']['values'][row * 3 + column])
    for row in range(2):
        for column in [0, 1]:
            for sign in [1, -1]:
                changed = [list(values) for values in y]
                changed[row][column] = f32(changed[row][column] + sign * step)
                changed[row][2] = f32(changed[row][2] - sign * step)
                expressions.append(f'cross_entropy(x, tensor({literal(changed)}))')
            derivatives.append(saved['tuple.2']['values'][row * 3 + column] - saved['tuple.2']['values'][row * 3 + 2])
    body = [f'let x = tensor({literal(x)})', f'let y = tensor({literal(y)})']
    body += [f'let result{index} = {expression}' for index, expression in enumerate(expressions)]
    body += ['save_tensors("differences.safetensors", (' + ', '.join(f'result{i}' for i in range(len(expressions))) + '))']
    probe.run(body)
    saved_diff = weights(probe.directory / 'differences.safetensors')
    finite_diff = [(saved_diff[f'tuple.{i}']['values'][0] - saved_diff[f'tuple.{i+1}']['values'][0]) / (2 * step) for i in range(0, len(expressions), 2)]
    error = close(finite_diff, derivatives, 6e-5)
    probe.record('actual CLI central differences validate every logit and probability-preserving soft-target directions', step=step, derivative_count=len(derivatives), max_abs_error=error, tolerance=6e-5)
    shifted = [[f32(v + 1000) for v in row] for row in x]
    extreme_x, extreme_y = [[1000., -1000., 0.], [-1000., 1000., 0.]], [[0., 1., 0.], [1., 0., 0.]]
    probe.run([f'let (shifted, gs) = value_and_grad(loss, (tensor({literal(shifted)}), tensor({literal(y)})))', f'let (extreme, ge) = value_and_grad(loss, (tensor({literal(extreme_x)}), tensor({literal(extreme_y)})))', 'save_tensors("stable.safetensors", (shifted, gs[0], gs[1], extreme, ge[0], ge[1]))'], functions)
    stable = weights(probe.directory / 'stable.safetensors')
    for index, value in enumerate(expected):
        close(stable[f'tuple.{index}']['values'], [value] if index == 0 else value)
    for index, value in enumerate(ce(extreme_x, extreme_y)):
        close(stable[f'tuple.{index+3}']['values'], [value] if index == 0 else value)
    probe.record('cross entropy is invariant to a large row shift and finite on extreme wrong-class logits', extreme_loss=stable['tuple.3']['values'][0])
    for target in ['[[0.0, 0.0, 0.0]]', '[[-0.1, 0.1, 1.0]]']:
        probe.run([f'let result = cross_entropy(zeros(1, 3), tensor({target}))'], expected=1, code='NR-LOSS-103')
    probe.run(['let result = cross_entropy(tensor([[1.0 / 0.0, 0.0, 0.0]]), tensor([[1.0, 0.0, 0.0]]))'], expected=1)
    probe.record('invalid probability rows and nonfinite logits fail with source-bound diagnostics')
    selected = 'fn selected(p: (Tensor[f32, 1, 2], Tensor[f32, 1, 2])) -> Tensor[f32]:\n    return cross_entropy(p[0], p[1])\n'
    probe.run(['let result = value_and_grad(selected, (tensor([[3e38, -3e38]]), tensor([[1.0, 0.0]])))'], selected, 1, 'NR-LOSS-105')
    unselected = 'fn only_logits(p: Tensor[f32, 1, 2]) -> Tensor[f32]:\n    return cross_entropy(p, tensor([[1.0, 0.0]]))\n'
    probe.run(['let (value, gradient) = value_and_grad(only_logits, tensor([[3e38, -3e38]]))', 'save_tensors("selected.safetensors", (value, gradient))'], unselected)
    saved = weights(probe.directory / 'selected.safetensors')
    close(saved['tuple.0']['values'], [0.])
    close(saved['tuple.1']['values'], [0., 0.])
    probe.record('CE gradient overflow rejects selected soft targets while finite selected logits-only gradients remain valid')


def adam_body(custom=False, checkpoint=False, suffix='adam'):
    params = [1., -2., .5]
    gradients = [[.1, -.2, .3], [-.25, .4, -.1], [.7, -.6, .125]]
    hyper = [.03, .8, .95, 1e-6, .07] if custom else [.01, .9, .999, 1e-8, .01]
    arguments = ', '.join(literal(v) for v in hyper) if custom else literal(hyper[0])
    body = [f'var p = tensor({literal(params)})', 'var state = adamw_init(p)']
    for index, gradient in enumerate(gradients):
        body += [f'let (next{index}, state{index}) = adamw(p, tensor({literal(gradient)}), state, {arguments})', f'p = next{index}', f'state = state{index}', f'save_tensors("{suffix}-{index}.safetensors", (p, state[0], state[1]))']
    if checkpoint:
        body += [f'save_state("{suffix}.json", (p, state))', 'print(state[2])']
    return body, params, gradients, hyper


def verify_adam(probe):
    for custom in [False, True]:
        suffix = 'custom' if custom else 'default'
        body, params, gradients, hyper = adam_body(custom, suffix=suffix)
        probe.run(body)
        moments, step, maximum = ([0.] * 3, [0.] * 3), 0, 0.
        for index, gradient in enumerate(gradients):
            params, moments, step = adam(params, list(map(f32, gradient)), moments, step, hyper)
            saved = weights(probe.directory / f'{suffix}-{index}.safetensors')
            for key, expected in [('tuple.0', params), ('tuple.1', moments[0]), ('tuple.2', moments[1])]:
                maximum = max(maximum, close(saved[key]['values'], expected, 3e-6))
        probe.record(f'AdamW {suffix} hyperparameters match independent multistep parameter and moment arithmetic', steps=step, max_abs_error=maximum)
    bad = ['adamw(p, p, s, 0.0)', 'adamw(p, p, s, 0.1, 1.0, 0.999, 0.00000001, 0.01)', 'adamw(p, p, s, 0.1, 0.9, 0.999, 0.00000001, -0.01)']
    for expression in bad:
        probe.run(['let p = tensor([1.0, 2.0])', 'let s = adamw_init(p)', f'let result = {expression}'], expected=1, code='NR-OPTIM-103')
    for state in ['(p, p, -1)', '(p, p, 9223372036854775807)', '(p, tensor([-1.0, 0.0]), 0)']:
        probe.run(['let p = tensor([1.0, 2.0])', f'let result = adamw(p, p, {state}, 0.01)'], expected=1, code='NR-OPTIM-102')
    probe.record('AdamW rejects invalid hyperparameters, negative/overflowing steps and negative second moments')


def verify_resume(probe):
    args = '0.03, 0.8, 0.95, 0.000001, 0.07'
    body, _, gradients, _ = adam_body(True, True, 'uninterrupted')
    uninterrupted = probe.run(body)
    require(uninterrupted.stdout.strip() == '3', 'Uninterrupted step is not three')
    first = ['let p = tensor([1.0, -2.0, 0.5])', 'let state = adamw_init(p)', f'let (next, s) = adamw(p, tensor({literal(gradients[0])}), state, {args})', 'save_state("prefix.json", (next, s))', 'print(s[2])']
    require(probe.run(first).stdout.strip() == '1', 'Saved prefix step is not one')
    second = ['let prototype = (zeros(3), adamw_init(zeros(3)))', 'let (initial, initial_state) = load_state("prefix.json", prototype)', 'var p = initial', 'var state = initial_state']
    for index, gradient in enumerate(gradients[1:]):
        second += [f'let (next{index}, state{index}) = adamw(p, tensor({literal(gradient)}), state, {args})', f'p = next{index}', f'state = state{index}']
    second += ['save_state("resumed.json", (p, state))', 'save_tensors("resumed.safetensors", (p, state[0], state[1]))', 'print(state[2])']
    require(probe.run(second).stdout.strip() == '3', 'Resumed step is not three')
    require((probe.directory / 'uninterrupted.json').read_bytes() == (probe.directory / 'resumed.json').read_bytes(), 'Separate-process resumed state differs bit-for-bit')
    resumed, full = weights(probe.directory / 'resumed.safetensors'), weights(probe.directory / 'uninterrupted-2.safetensors')
    require(all(resumed[key]['bits'] == full[key]['bits'] for key in resumed), 'Resumed parameters/moments differ')
    probe.record('explicit parameters and AdamW state resume exactly across separate CLI processes', steps_before_save=1, steps_after_resume=3, state_file_sha256=sha((probe.directory / 'resumed.json').read_bytes()), complete_training_environment_checkpoint=False)
    require(probe.run(['save_state("bits.json", (tensor([-0.0, 1.25]), 9223372036854775807))']).returncode == 0, 'State save failed')
    loaded = probe.run(['let (p, counter) = load_state("bits.json", (zeros(2), 0))', 'save_tensors("bits.safetensors", p)', 'print(counter)'])
    require(loaded.stdout.strip() == '9223372036854775807', 'i64 lost precision')
    require(weights(probe.directory / 'bits.safetensors')['tensor']['bits'] == struct.pack('<ff', -0., 1.25).hex(), 'State lost signed-zero or f32 bits')
    probe.record('checkpoint preserves signed zero, exact f32 bits and full-width i64 across processes')
    good = json.loads((probe.directory / 'bits.json').read_text())
    wrong = dict(good, unknown=True)
    (probe.directory / 'malformed.json').write_text(json.dumps(wrong), encoding='utf-8')
    for content in [json.dumps(wrong), '{"format":"neura-state","version":1,"version":1,"payload":{"kind":"i64","value":0}}', json.dumps({'format':'neura-state','version':1,'payload':{'kind':'tensor','shape':[1],'bits':'7f800000'}})]:
        path = probe.directory / 'malformed.json'
        path.write_text(content, encoding='utf-8')
        before = path.read_bytes()
        probe.run(['let value = load_state("malformed.json", (zeros(2), 0))'], expected=1)
        require(path.read_bytes() == before, 'Rejected state was modified')
    probe.run(['let value = load_state("bits.json", (zeros(3), 0))'], expected=1)
    probe.record('strict malformed/nonfinite checkpoint and prototype mismatch rejection leave source files untouched')


def verify_effects(probe):
    for operation in ['randn(42, 1)', 'adamw_init(p)', 'adamw(p, p, (p, p, 0), 0.1)', 'save_state("missing", (p, 0))', 'load_state("missing", (p, 0))']:
        functions = f'fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let ignored = {operation}\n    return sum(p)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return helper(p)\n'
        probe.run(['let result = value_and_grad(loss, zeros(1))'], functions, 1, 'NR-UNSUPPORTED-012')
    probe.record('randomness, optimizer mutation and state I/O are rejected transitively inside autodiff')


def decode_state(node):
    if node['kind'] == 'tuple':
        return [decode_state(value) for value in node['items']]
    if node['kind'] == 'i64':
        return node['value']
    require(node['kind'] == 'tensor', 'Unknown checkpoint node')
    encoded = node['bits']
    require(len(encoded) == math.prod(node['shape']) * 8, 'Checkpoint bit count differs')
    values = [struct.unpack('<f', struct.pack('<I', int(encoded[i:i+8], 16)))[0] for i in range(0, len(encoded), 8)]
    require(all(map(math.isfinite, values)), 'Nonfinite checkpoint tensor')
    return {'shape':node['shape'], 'values':values}


def read_training_table(path, classes):
    with path.open(encoding='utf-8', newline='') as stream:
        table = list(csv.reader(stream))
    require(table[0] == [f'x{i}' for i in range(256)] + [f'y{i}' for i in range(classes)], 'Recipe CSV columns differ')
    rows = [[f32(float(cell)) for cell in row] for row in table[1:]]
    require(all(len(row) == 256 + classes for row in rows), 'Recipe CSV width differs')
    return [(row[:256], row[256:]) for row in rows]


def linear_logits(rows, params, classes):
    matrix, bias = params
    return [[f32(math.fsum(x[i] * matrix[i * classes + c] for i in range(256)) + bias[c]) for c in range(classes)] for x, _ in rows]


def verify_recipe(probe):
    prepared, run = probe.directory / 'recipe-data', probe.directory / 'recipe-run'
    fixture = ROOT / 'examples/text_classification/labeled.json'
    generated = probe.cli('text', 'prepare', fixture, prepared, '--epochs', '1', '--batch', '64')
    settings = generated['generation_settings']
    require(settings['schema_version'] == 4 and settings['generated_trainer_version'] == 1 and settings['accumulation_steps'] == 1 and settings['recipe'] == 'adamw' and settings['init_seed'] == 42 and settings['initialization_algorithm'] == ALGORITHM, 'Default recipe initialization metadata differs')
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    classes = len(manifest['classes'])
    require(classes == 3, 'Synthetic fixture class count differs')
    rows = read_training_table(prepared / 'train.csv', classes)
    require(0 < len(rows) <= 64, 'One-update recipe fixture no longer fits one batch')
    initial = ([f32(value * f32(.05)) for value in normal(42, 256 * classes)], [0.] * classes)
    logits = linear_logits(rows, initial, classes)
    targets = [y for _, y in rows]
    initial_ce, dx, _ = ce(logits, targets)
    matrix_gradient = [f32(math.fsum(rows[row][0][feature] * dx[row * classes + category] for row in range(len(rows)))) for feature in range(256) for category in range(classes)]
    bias_gradient = [f32(math.fsum(dx[row * classes + category] for row in range(len(rows)))) for category in range(classes)]
    flattened = initial[0] + initial[1]
    expected, moments, step = adam(flattened, matrix_gradient + bias_gradient, ([0.] * len(flattened), [0.] * len(flattened)), 0, [settings['lr'], .9, .999, 1e-8, .01])
    trained = probe.cli('text', 'train', prepared, run)
    state_file = json.loads((run / 'optimizer.nstate').read_text(encoding='utf-8'))
    require(state_file['format'] == 'neura-state' and state_file['version'] == 1, 'Recipe state version differs')
    params, state = decode_state(state_file['payload'])
    m, v, actual_step = state
    require(actual_step == step == 1, 'One-epoch full-batch recipe did not make exactly one update')
    errors = [close(params[0]['values'] + params[1]['values'], expected, 4e-6), close(m[0]['values'] + m[1]['values'], moments[0], 2e-7), close(v[0]['values'] + v[1]['values'], moments[1], 2e-7)]
    saved = weights(run / 'model.safetensors')
    actual_params = (saved['tuple.0']['values'], saved['tuple.1']['values'])
    require(actual_params == (params[0]['values'], params[1]['values']), 'Inference model and optimizer checkpoint parameters differ')
    receipt = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    require(receipt['schema_version'] == 5 and receipt['files']['optimizer.nstate'] == sha((run / 'optimizer.nstate').read_bytes()), 'Recipe receipt does not pin optimizer state')
    one_update_ce = ce(linear_logits(rows, actual_params, classes), targets)[0]
    require(one_update_ce < initial_ce, 'Default recipe CE did not decrease on the fixture')
    probe.record('new default text recipe matches independent RNG42 initialization, analytic CE gradient and one AdamW update for all 771 parameters/moments', parameter_count=len(flattened), max_abs_errors=errors, step=actual_step, initial_train_ce=initial_ce, one_update_train_ce=one_update_ce, train_accuracy=trained['train']['accuracy'])
    long_data, long_run = probe.directory / 'long-data', probe.directory / 'long-run'
    probe.cli('text', 'prepare', fixture, long_data, '--epochs', '20', '--batch', '16')
    long_result = probe.cli('text', 'train', long_data, long_run)
    long_saved = weights(long_run / 'model.safetensors')
    long_params = (long_saved['tuple.0']['values'], long_saved['tuple.1']['values'])
    long_ce = ce(linear_logits(rows, long_params, classes), targets)[0]
    require(long_ce < initial_ce - .05, 'Longer default training failed to lower fixture CE')
    evaluated = probe.cli('text', 'evaluate', long_run, '--split', 'test')
    test_rows = read_training_table(long_run / 'test.csv', classes)
    prediction = linear_logits(test_rows, long_params, classes)
    confusion = [[0] * classes for _ in range(classes)]
    for scores, (_, target) in zip(prediction, test_rows):
        actual = max(range(classes), key=lambda c: target[c])
        predicted = max(range(classes), key=lambda c: scores[c])
        confusion[actual][predicted] += 1
    require(evaluated['metrics']['confusion'] == confusion, 'Default recipe CLI metrics differ from independent predictions')
    probe.record('longer default AdamW/CE training lowers loss and reports correct synthetic-fixture metrics', epochs=20, initial_train_ce=initial_ce, final_train_ce=long_ce, train_accuracy=long_result['train']['accuracy'], test_accuracy=evaluated['metrics']['accuracy'], real_world_quality_claim=False)


def verify_shipped_example(probe):
    directory = probe.directory / 'shipped-example'
    directory.mkdir()
    originals = {}
    for name in ['main.nr', 'continue.nr', 'model.nr']:
        original = ROOT / 'examples/training_state' / name
        originals[original] = sha(original.read_bytes())
        (directory / name).write_bytes(original.read_bytes())
    losses, previous_state = [], None
    for name, expected_step in [('main.nr', 20), ('continue.nr', 40)]:
        output = subprocess.run([str(probe.binary), 'run', str(directory / name)], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=60)
        require(output.returncode == 0 and not output.stderr, f'Shipped example failed: {output.stdout} {output.stderr}')
        lines = output.stdout.splitlines()
        require(len(lines) == 4 and lines[0] == 'optimizer step' and int(lines[1]) == expected_step, 'Shipped example did not report the continued optimizer step')
        reported_loss = float(lines[3])
        state_bytes = (directory / 'training.nstate').read_bytes()
        payload = json.loads(state_bytes)
        require(payload['format'] == 'neura-state' and payload['version'] == 1, 'Shipped checkpoint version differs')
        params, state = decode_state(payload['payload'])
        require(state[2] == expected_step and params[0]['shape'] == [2, 2] and params[1]['shape'] == [2], 'Shipped checkpoint has wrong types/shapes/step')
        x, y = [[1., 0.], [0., 1.], [.9, .1], [.1, .9]], [[1., 0.], [0., 1.], [1., 0.], [0., 1.]]
        logits = [[f32(math.fsum(f32(row[i]) * params[0]['values'][i * 2 + c] for i in range(2)) + params[1]['values'][c]) for c in range(2)] for row in x]
        close([reported_loss], [ce(logits, y)[0]])
        if previous_state is not None:
            require(state_bytes != previous_state, 'Continuation did not update the checkpoint')
        previous_state = state_bytes
        losses.append(reported_loss)
        probe.commands.append({'arguments':['run', '${PROBE}/shipped-example/' + name], 'source_sha256':sha((directory / name).read_bytes()), 'exit_code':0, 'optimizer_step':expected_step})
    require(losses[1] < losses[0], 'Continuation failed to decrease loss on the four-row fixture')
    require(all(sha(path.read_bytes()) == expected for path, expected in originals.items()), 'Repository example was modified')
    probe.record('actual shipped main/continue examples run in fresh processes at steps 20/40 and update valid state with decreasing four-row loss', steps=[20,40], losses=losses, repository_examples_unchanged=True, synthetic_fixture_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'target/debug/neura.exe')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/training-core.json')
    args = parser.parse_args()
    binary = args.binary.resolve()
    binary_hash = sha(binary.read_bytes())
    with tempfile.TemporaryDirectory(prefix='neura-training-core-', dir=ROOT / 'target') as temporary:
        directory = Path(temporary).resolve()
        require(directory.parent == (ROOT / 'target').resolve(), 'Unexpected probe directory')
        probe = Probes(binary, directory)
        verify_random(probe)
        verify_ce(probe)
        verify_adam(probe)
        verify_resume(probe)
        verify_effects(probe)
        verify_recipe(probe)
        verify_shipped_example(probe)
        require(sha(binary.read_bytes()) == binary_hash, 'Binary changed during verification')
        sources = ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml'] + sorted(str(path.relative_to(ROOT)).replace('\\', '/') for path in (ROOT / 'crates').rglob('*.rs')) + sorted(str(path.relative_to(ROOT)).replace('\\', '/') for path in (ROOT / 'examples/training_state').glob('*.nr'))
        report = {'schema_version':1, 'generated_at_utc':datetime.now(timezone.utc).isoformat(), 'status':'passed',
                  'scope':'Actual CLI CPU numerical correctness and explicit optimizer-state persistence; not a quality, performance, GPU or complete training-resume benchmark.',
                  'binary':{'path':(str(binary.relative_to(ROOT)) if binary.is_relative_to(ROOT) else str(binary)).replace('\\', '/'), 'sha256':binary_hash},
                  'test_file':{'path':'scripts/verify_training_core.py','sha256':sha(Path(__file__).read_bytes())},
                  'source_sha256':{name:sha((ROOT/name).read_bytes()) for name in sources},
                  'environment':{'platform':platform.platform(),'python_version':platform.python_version()},
                  'assertions':probe.assertions,'count':len(probe.assertions),'commands':probe.commands}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f"{len(report['assertions'])} training-core assertions passed; {args.output}")


if __name__ == '__main__':
    main()
