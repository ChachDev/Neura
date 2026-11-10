"""Independent stdlib-only proof of the deterministic custom-model trainer.

The oracle contains explicit dense tanh network derivatives, a finite-difference
cross-check, and the documented native optimizers. It never calls Neura code to
compute a reference. Runtime tensors are decoded from native state files.
This is a CPU fixture proof, not arbitrary-program or crash recovery support.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ATOL, RTOL = 4e-6, 4e-5
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def literal(value):
    if isinstance(value, (tuple, list)):
        return '[' + ', '.join(map(literal, value)) + ']'
    value = f32(value)
    require(math.isfinite(value), 'Fixture literal must be finite')
    return repr(value)


def native_state(path):
    wire = read_json(path)
    require(set(wire) == {'format', 'version', 'payload'} and
            wire['format'] == 'neura-state' and wire['version'] == 1,
            'Unexpected native state envelope')

    def decode(node):
        if node['kind'] == 'i64':
            require(type(node['value']) is int, 'State integer has wrong type')
            return node['value']
        if node['kind'] == 'tuple':
            require(node['items'], 'State has empty tuple')
            return tuple(map(decode, node['items']))
        require(node['kind'] == 'tensor', 'Unknown native state node')
        bits, shape = node['bits'], node['shape']
        require(len(bits) == math.prod(shape) * 8, 'Native tensor bit count differs')
        values = [struct.unpack('>f', bytes.fromhex(bits[index:index + 8]))[0]
                  for index in range(0, len(bits), 8)]
        require(all(map(math.isfinite, values)), 'Native tensor is nonfinite')
        return {'shape': shape, 'bits': bits, 'values': values}
    return decode(wire['payload'])


def flat(parameters):
    return [value for leaf in parameters for value in leaf['values']]


def close(actual, expected, name, atol=ATOL, rtol=RTOL):
    require(len(actual) == len(expected), f'{name}: output count differs')
    maximum = max((abs(a - b) for a, b in zip(actual, expected)), default=0.)
    require(all(math.isfinite(a) and abs(a - b) <= atol + rtol * abs(b)
                for a, b in zip(actual, expected)),
            f'{name}: max error {maximum}; actual={actual}, reference={expected}')
    return maximum


def network(parameters, dimensions, rows, objective):
    """Independent f64 forward and analytic backprop for one dense tanh layer.

    The parameter ordering is row-major W1, b1, W2, b2. MSE averages
    over every row/output element. CE averages rows and accepts soft targets.
    """
    inputs, hidden, outputs = dimensions
    a = inputs * hidden
    b = a + hidden
    c = b + hidden * outputs
    require(len(parameters) == c + outputs, 'Reference parameter count differs')
    w1, b1, w2, b2 = parameters[:a], parameters[a:b], parameters[b:c], parameters[c:]
    gradients = [0.] * len(parameters)
    loss, predictions = 0., []
    for features, target in rows:
        require(len(features) == inputs and len(target) == outputs,
                'Reference row shape differs')
        activation = [math.tanh(math.fsum(features[i] * w1[i * hidden + h]
                                         for i in range(inputs)) + b1[h])
                      for h in range(hidden)]
        prediction = [math.fsum(activation[h] * w2[h * outputs + o]
                                for h in range(hidden)) + b2[o]
                      for o in range(outputs)]
        predictions.extend(prediction)
        if objective == 'mse':
            loss += math.fsum((v - y) ** 2 for v, y in zip(prediction, target)) / (len(rows) * outputs)
            delta = [2 * (v - y) / (len(rows) * outputs)
                     for v, y in zip(prediction, target)]
        else:
            require(objective == 'cross_entropy', 'Unknown reference objective')
            maximum = max(prediction)
            log_partition = math.log(math.fsum(math.exp(v - maximum) for v in prediction))
            log_probability = [v - maximum - log_partition for v in prediction]
            loss -= math.fsum(y * lp for y, lp in zip(target, log_probability)) / len(rows)
            delta = [(math.exp(lp) * math.fsum(target) - y) / len(rows)
                     for lp, y in zip(log_probability, target)]
        hidden_delta = [(1 - activation[h] ** 2) *
                        math.fsum(w2[h * outputs + o] * delta[o] for o in range(outputs))
                        for h in range(hidden)]
        for i in range(inputs):
            for h in range(hidden):
                gradients[i * hidden + h] += features[i] * hidden_delta[h]
        for h in range(hidden):
            gradients[a + h] += hidden_delta[h]
            for o in range(outputs):
                gradients[b + h * outputs + o] += activation[h] * delta[o]
        for o in range(outputs):
            gradients[c + o] += delta[o]
    return loss, predictions, gradients


def finite_difference(parameters, dimensions, rows, objective):
    analytic = network(parameters, dimensions, rows, objective)[2]
    differences = []
    epsilon = 1e-5
    for index in range(len(parameters)):
        plus, minus = parameters.copy(), parameters.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        differences.append((network(plus, dimensions, rows, objective)[0] -
                            network(minus, dimensions, rows, objective)[0]) / (2 * epsilon))
    return close(differences, analytic, 'Analytic gradient vs central finite differences',
                 atol=2e-8, rtol=2e-7)


def accumulate(mean, count, incoming, items):
    if not count:
        return list(map(f32, incoming)), items
    total = count + items
    return [f32(old * (count / total) + new * (items / total))
            for old, new in zip(mean, incoming)], total


def optimizer_step(parameters, gradients, moments, step, kind, hyper):
    rate, beta1, beta2, epsilon, decay = map(f32, hyper)
    if kind == 'sgd':
        return [f32(p - f32(rate * g)) for p, g in zip(parameters, gradients)], moments, step + 1
    require(kind == 'adamw', 'Unknown reference optimizer')
    new_p, new_m, new_v = [], [], []
    step += 1
    for p, g, m, v in zip(parameters, gradients, *moments):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        correction = (m / (1 - beta1 ** step)) / (math.sqrt(v / (1 - beta2 ** step)) + epsilon)
        new_p.append(f32(p * (1 - rate * decay) - rate * correction))
        new_m.append(f32(m))
        new_v.append(f32(v))
    return new_p, (new_m, new_v), step


class Harness:
    def __init__(self, binary, stage, report):
        self.binary, self.stage, self.report = binary, stage, report

    def clean(self, value):
        if isinstance(value, str):
            return value.replace(str(self.stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
        if isinstance(value, list):
            return list(map(self.clean, value))
        if isinstance(value, dict):
            return {key: self.clean(item) for key, item in value.items()}
        return value

    def command(self, arguments, success=True, cwd=None):
        command = [str(self.binary), *map(str, arguments)]
        result = subprocess.run(command, cwd=cwd or ROOT, capture_output=True,
                                text=True, encoding='utf-8', timeout=180)
        self.report['commands'].append(self.clean({'arguments': command,
                                                   'exit_code': result.returncode,
                                                   'stdout': result.stdout,
                                                   'stderr': result.stderr}))
        require(result.returncode in [0, 1, 2], 'CLI aborted or crashed')
        require((result.returncode == 0) == success,
                self.clean(f'Unexpected exit {result.returncode}: {command}\n{result.stdout}\n{result.stderr}'))
        return result

    def run(self, entry, success=True):
        result = self.command(['run', entry, '--device', 'cpu', '--json',
                               '--max-steps', '1000000', '--max-total-elements', '10000000',
                               '--max-matmul-work', '10000000'], success)
        messages = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
        if success:
            require(len(messages) == 1 and messages[0]['message_type'] == 'execution_device' and
                    messages[0]['device']['selected'] == 'cpu', 'Missing explicit CPU execution evidence')
        else:
            require(any(message.get('message_type') == 'diagnostic' and
                        message.get('phase') != 'internal' for message in messages),
                    'Failure has no localized diagnostic')
        return messages

    def passed(self, name, **details):
        self.report['assertions'].append({'name': name, 'status': 'passed', **details})

    def launch(self, source, destination, epochs, parent=None, success=True,
               launcher=None, binary=None, expect_destination_absent=True):
        command = [sys.executable, str(launcher or ROOT / 'examples/custom-training/train.py'),
                   str(source), str(destination), '--neura', str(binary or self.binary),
                   '--epochs', str(epochs)]
        if parent:
            command.extend(['--resume', str(parent)])
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding='utf-8', timeout=180)
        self.report['commands'].append(self.clean({'arguments': command,
                                                   'exit_code': result.returncode,
                                                   'stdout': result.stdout,
                                                   'stderr': result.stderr}))
        require(result.returncode in [0, 1, 2] and (result.returncode == 0) == success,
                self.clean(f'Unexpected launcher exit {result.returncode}: {result.stdout}\n{result.stderr}'))
        if not success:
            require(result.stderr.startswith('custom trainer:'), 'Expected localized launcher rejection')
            if expect_destination_absent:
                require(not destination.exists(), 'Identity rejection created a destination')
        return result


FIXTURES = {
    'regression': {'dimensions': (2, 3, 1), 'objective': 'mse',
                   'initial': [.3, -.5, .7, .4, .6, -.3, .1, -.2, .05, .5, -.4, .2, 0.]},
    'classification': {'dimensions': (2, 4, 2), 'objective': 'cross_entropy',
                       'initial': [.3, -.5, .7, -.2, .4, .6, -.3, -.7,
                                   .1, -.2, .05, .3, .5, -.2, -.4, .3, .2, -.5, .6, .1, 0., 0.]},
}


def read_rows(path, dimensions):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header, *values = reader
    inputs, _, outputs = dimensions
    require(len(header) == inputs + outputs, 'Fixture CSV header width differs')
    rows = []
    for raw in values:
        if not raw:
            continue
        values = list(map(lambda x: f32(float(x)), raw))
        require(len(values) == inputs + outputs and all(map(math.isfinite, values)),
                'Fixture CSV row is invalid')
        rows.append((values[:inputs], values[inputs:]))
    require(len(rows) == 9, 'Expected fixed nine-row fixture, including one-row tail')
    return rows


def tensors(rows):
    return ('tensor(' + literal([x for x, _ in rows]) + ')',
            'tensor(' + literal([y for _, y in rows]) + ')')


def invoke(directory, resume, epochs, filename='invoke.nr'):
    entry = directory / filename
    entry.write_text('from main import fit\n\nfn main() -> unit:\n'
                     f'    fit({str(resume).lower()}, {epochs})\n',
                     encoding='utf-8', newline='\n')
    return entry


def invoke_epoch(directory, resume):
    entry = directory / 'invoke-epoch.nr'
    entry.write_text('from main import fit_epoch\n\nfn main() -> unit:\n'
                     f'    let boundary = fit_epoch({str(resume).lower()})\n'
                     '    save_state("adapter-boundary.nstate", boundary)\n',
                     encoding='utf-8', newline='\n')
    return entry


def probe_source(rows):
    x, y = tensors(rows)
    x0, y0 = tensors(rows[:4])
    x1, y1 = tensors(rows[4:8])
    return f'''from model import initialize, predict, loss, recipe

fn main() -> unit:
    let p = initialize()
    let settings = recipe()
    let x = {x}
    let y = {y}
    let (value, gradients) = value_and_grad(loss, p, x, y)
    let (value0, gradients0) = value_and_grad(loss, p, {x0}, {y0})
    let (value1, gradients1) = value_and_grad(loss, p, {x1}, {y1})
    let acc = grad_accum_add(grad_accum_add(grad_accum_init(p), gradients0, 4), gradients1, 4)
    let mean = grad_accum_mean(acc)
    let (next_p, optimizer) = adamw(p, mean, adamw_init(p), settings[0], 0.9, 0.999, 0.00000001, 0.0)
    let next_sgd = sgd(p, mean, settings[0])
    save_state("numeric-probe.nstate", (p, predict(p, x), value, gradients, gradients0, gradients1, mean, next_p, optimizer, next_sgd, tensor([settings[0]])))
'''


def numeric_probe(h, source, name, spec):
    directory = h.stage / f'{name}-numeric'
    shutil.copytree(source, directory)
    rows = read_rows(directory / 'train.csv', spec['dimensions'])
    entry = directory / 'numeric-probe.nr'
    entry.write_text(probe_source(rows), encoding='utf-8', newline='\n')
    h.run(entry)
    state = native_state(directory / 'numeric-probe.nstate')
    require(len(state) == 11, 'Numeric probe native tree differs')
    initial, predictions, value, grads, grads0, grads1, mean, updated, optimizer, sgd_updated, rate = state
    expected_shapes = [[2, spec['dimensions'][1]], [spec['dimensions'][1]],
                       [spec['dimensions'][1], spec['dimensions'][2]], [spec['dimensions'][2]]]
    require([leaf['shape'] for leaf in initial] == expected_shapes,
            f'{name}: model parameter order/shapes changed')
    params = flat(initial)
    if 'initial' in spec:
        require(params == list(map(f32, spec['initial'])), 'Model initialization differs from explicit fixture')
    reference_loss, reference_prediction, reference_gradient = network(params, spec['dimensions'], rows, spec['objective'])
    fd = finite_difference(params, spec['dimensions'], rows, spec['objective'])
    errors = {'prediction': close(predictions['values'], reference_prediction, f'{name} prediction'),
              'loss': close(value['values'], [reference_loss], f'{name} loss'),
              'gradient': close(flat(grads), reference_gradient, f'{name} gradient')}
    reference_mean, count = [0.] * len(params), 0
    for actual, micro in zip([grads0, grads1], [rows[:4], rows[4:8]]):
        expected = network(params, spec['dimensions'], micro, spec['objective'])[2]
        errors['micro_gradient'] = max(errors.get('micro_gradient', 0.),
                                       close(flat(actual), expected, f'{name} microbatch gradient'))
        reference_mean, count = accumulate(reference_mean, count, list(map(f32, expected)), len(micro))
    errors['accumulated_gradient'] = close(flat(mean), reference_mean, f'{name} accumulated gradient')
    hyper = (rate['values'][0], .9, .999, 1e-8, 0.)
    expected_p, expected_moments, expected_step = optimizer_step(params, reference_mean,
                                                               ([0.] * len(params), [0.] * len(params)),
                                                               0, 'adamw', hyper)
    errors['adamw_parameters'] = close(flat(updated), expected_p, f'{name} first AdamW parameters')
    errors['adamw_first_moment'] = close(flat(optimizer[0]), expected_moments[0], f'{name} first AdamW moment')
    errors['adamw_second_moment'] = close(flat(optimizer[1]), expected_moments[1], f'{name} second AdamW moment')
    require(optimizer[2] == expected_step == 1, 'Numeric AdamW step differs')
    expected_sgd, _, _ = optimizer_step(params, reference_mean, ([], []), 0, 'sgd', hyper)
    errors['sgd_parameters'] = close(flat(sgd_updated), expected_sgd, f'{name} first SGD parameters')
    h.passed(f'{name}_independent_forward_gradients_accumulation_and_optimizer_reference',
             parameter_count=len(params), finite_difference_max_abs=fd,
             max_absolute_errors=errors, reference='Explicit float64 dense tanh derivatives; f32 storage boundaries',
             microbatch_rows=[4, 4], accumulated_rows=count)
    return {'parameters': params, 'rows': rows, 'hyper': hyper,
            'first_params': expected_p, 'first_moments': expected_moments}


def observe_first_update(directory):
    path = directory / 'main.nr'
    original = path.read_text(encoding='utf-8')
    output, count, functions = [], 0, 0
    for line in original.splitlines():
        output.append(line)
        if line.startswith('fn _fit('):
            functions += 1
            output.append('    var verifier_recorded = false')
        if line.strip() == '# neura-custom-update-v1':
            count += 1
            indent = line[:len(line) - len(line.lstrip())]
            output.extend([indent + 'if verifier_recorded == false:',
                           indent + '    save_state("observed-first.nstate", (p, optimizer))',
                           indent + '    verifier_recorded = true'])
    require(functions == 1 and count in [1, 2], 'Reusable trainer observation marker changed')
    path.write_text('\n'.join(output) + '\n', encoding='utf-8', newline='\n')
    return {'original_main_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'observed_main_sha256': digest(path), 'observation_sites': count,
            'scope': 'Only local boolean and first-update save calls inserted; optimizer expressions unchanged'}


def continuation(h, source, name, reference):
    single, continuous, observed, default = [h.stage / f'{name}-{suffix}'
                                           for suffix in ['segmented', 'continuous', 'observed', 'default']]
    for destination in [single, continuous, observed, default]:
        shutil.copytree(source, destination)
    # Every call is a new OS process; the second call must consume saved native state.
    h.run(invoke(single, False, 1))
    one = native_state(single / 'training.nstate')
    require(one[3] == 1 and one[2][2] == 2, 'One epoch must flush eight-row and one-row windows')
    before_noop = {artifact: (single / artifact).read_bytes()
                   for artifact in ['training.nstate', 'model.safetensors']}
    h.run(invoke(single, True, 0))
    require({artifact: (single / artifact).read_bytes() for artifact in before_noop} == before_noop,
            'Consistent zero-epoch continuation changed native state/inference weights')
    h.run(invoke(single, True, 1))
    h.run(invoke(continuous, False, 2))
    chained, uninterrupted = read_json(single / 'training.nstate'), read_json(continuous / 'training.nstate')
    require(chained == uninterrupted, f'{name}: resumed full native state differs from uninterrupted')
    two = native_state(single / 'training.nstate')
    require(two[3] == 2 and two[2][2] == 4, 'Completed epoch/optimizer counters differ')
    require((single / 'model.safetensors').read_bytes() == (continuous / 'model.safetensors').read_bytes(),
            'Resumed inference weights differ bitwise')
    h.passed(f'{name}_fresh_save_new_process_load_continue_matches_uninterrupted',
             segments=[1, 1], total_epochs=2, updates=4, microbatch_rows=[4, 4, 1],
             accumulation_window_rows=[8, 1], native_state_sha256=digest(single / 'training.nstate'),
             comparison='Entire native JSON structure, i64 counters and exact f32 bits; inference bytes')
    adapter = h.stage / f'{name}-epoch-adapter'
    shutil.copytree(source, adapter)
    h.run(invoke_epoch(adapter, False))
    first_boundary = native_state(adapter / 'adapter-boundary.nstate')
    require(first_boundary == (1, 2, 9, 0), f'{name}: first epoch adapter tuple differs')
    require(native_state(adapter / 'training.nstate') == one,
            f'{name}: fit_epoch(false) differs from fit(false,1)')
    h.run(invoke_epoch(adapter, True))
    second_boundary = native_state(adapter / 'adapter-boundary.nstate')
    require(second_boundary == (2, 4, 9, 0), f'{name}: resumed epoch adapter tuple differs')
    require(read_json(adapter / 'training.nstate') == uninterrupted,
            f'{name}: fit_epoch segmented native state differs from fit(false,2)')
    require((adapter / 'model.safetensors').read_bytes() == (continuous / 'model.safetensors').read_bytes(),
            f'{name}: fit_epoch segmented inference weights differ from fit(false,2)')
    h.passed(f'{name}_one_epoch_adapter_returns_verified_counters_and_matches_uninterrupted',
             first_boundary=list(first_boundary), second_boundary=list(second_boundary),
             result_fields=['completed_epochs', 'total_optimizer_updates', 'rows_per_epoch', 'pending_microbatches'],
             result_capture='Ordinary native save_state of the adapter returned i64 tuple in invocation source',
             comparison='New process for each adapter call; entire native training tree and inference bytes exact',
             zero_epoch_fit_resume='Consistent native state and inference bytes unchanged')
    evidence = observe_first_update(observed)
    h.run(invoke(observed, False, 1))
    first_p, optimizer = native_state(observed / 'observed-first.nstate')
    errors = {'parameters': close(flat(first_p), reference['first_params'], f'{name} actual trainer first update'),
              'first_moment': close(flat(optimizer[0]), reference['first_moments'][0], f'{name} trainer m'),
              'second_moment': close(flat(optimizer[1]), reference['first_moments'][1], f'{name} trainer v')}
    require(optimizer[2] == 1, 'Observed real trainer update is not first update')
    h.passed(f'{name}_actual_reusable_trainer_first_update_vs_independent_reference',
             max_absolute_errors=errors, observation=evidence)
    # Restart observed trainer with actual saved f32 parameters and moments. The
    # reference uses the saved leaves only as inputs, not runtime derivatives.
    previous = native_state(observed / 'training.nstate')
    previous_p = flat(previous[1])
    mean, count = [0.] * len(previous_p), 0
    spec = FIXTURES[name]
    for micro in [reference['rows'][:4], reference['rows'][4:8]]:
        gradient = network(previous_p, spec['dimensions'], micro, spec['objective'])[2]
        mean, count = accumulate(mean, count, list(map(f32, gradient)), len(micro))
    expected_p, expected_moments, step = optimizer_step(previous_p, mean,
        (flat(previous[2][0]), flat(previous[2][1])), previous[2][2], 'adamw', reference['hyper'])
    h.run(invoke(observed, True, 1))
    next_p, optimizer = native_state(observed / 'observed-first.nstate')
    errors = {'parameters': close(flat(next_p), expected_p, f'{name} resumed first parameters'),
              'first_moment': close(flat(optimizer[0]), expected_moments[0], f'{name} resumed m'),
              'second_moment': close(flat(optimizer[1]), expected_moments[1], f'{name} resumed v')}
    require(optimizer[2] == step == 3, 'Resumed first optimizer update has wrong step')
    h.passed(f'{name}_actual_first_resumed_update_vs_independent_reference',
             max_absolute_errors=errors, parent_optimizer_step=2, next_optimizer_step=3)
    h.run(default / 'main.nr')
    h.run(default / 'predict.nr')
    h.passed(f'{name}_default_training_validation_and_separate_process_prediction',
             native_state_sha256=digest(default / 'training.nstate'))
    return single


def negative_native_cases(h, saved):
    root = h.stage / 'native-rejections'
    root.mkdir()
    errors = {}
    for name in ['unknown-version', 'unknown-field', 'tuple-structure', 'parameter-shape',
                 'moment-shape', 'model-contract', 'optimizer-kind', 'batch-size', 'learning-rate',
                 'tiny-learning-rate-mismatch']:
        copied = root / name
        shutil.copytree(saved, copied)
        path = copied / 'training.nstate'
        state = read_json(path)
        items = state['payload']['items']
        if name == 'unknown-version':
            state['version'] = 999
        elif name == 'unknown-field':
            state['extra'] = True
        elif name == 'tuple-structure':
            items.pop()
        elif name == 'parameter-shape':
            items[1]['items'][0]['shape'][0] += 1
        elif name == 'moment-shape':
            items[2]['items'][0]['items'][0]['shape'][0] += 1
        elif name == 'model-contract':
            items[0]['items'][2]['value'] += 1
        elif name == 'optimizer-kind':
            items[0]['items'][3]['value'] = 2
        elif name == 'batch-size':
            items[5]['value'] += 1
        elif name == 'learning-rate':
            items[4]['bits'] = '3dcccccd'
        else:
            # Squaring this difference in f32 gives zero: equality must compare
            # the stored scalar, rather than testing an MSE for equality to zero.
            model_path = copied / 'model.nr'
            model = model_path.read_text(encoding='utf-8')
            require(model.count('return (0.03,') == 1, 'Recipe learning-rate fixture changed')
            model_path.write_text(model.replace('return (0.03,', 'return (1e-30,'), encoding='utf-8')
            items[4]['bits'] = struct.pack('>f', f32(2e-30)).hex()
        write_json(path, state)
        before = digest(path)
        messages = h.run(invoke(copied, True, 1), success=False)
        diagnostic = next(message for message in messages if message.get('message_type') == 'diagnostic')
        require(digest(path) == before, 'Rejected native state was overwritten')
        errors[name] = diagnostic['code']
    h.passed('native_state_version_structure_params_moments_and_saved_contract_rejected',
             diagnostics=errors, check='New processes, no rejected-state overwrite')
    copied = root / 'changed-model-contract'
    shutil.copytree(saved, copied)
    path = copied / 'model.nr'
    source = path.read_text(encoding='utf-8')
    require(source.count('return (1, 2001, 1, 1, 1, 0)') == 1, 'Regression contract fixture changed')
    path.write_text(source.replace('return (1, 2001, 1, 1, 1, 0)',
                                   'return (1, 2001, 2, 1, 1, 0)'), encoding='utf-8', newline='\n')
    before = digest(copied / 'training.nstate')
    h.run(invoke(copied, True, 1), success=False)
    require(digest(copied / 'training.nstate') == before, 'Changed contract overwrote saved state')
    h.passed('changed_model_revision_rejects_old_native_state_in_new_process')

    entry = root / 'static-shape.nr'
    # A self-contained wrong shape exercises the existing checker before any
    # model execution, rather than depending on a later optimizer exception.
    entry.write_text('''fn loss[B](p: (Tensor[f32, 2, 3], Tensor[f32, 3], Tensor[f32, 3, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:
    return mse(tanh(x @ p[0] + p[1]) @ p[2] + p[3], y)

fn main() -> unit:
    let wrong = (zeros(2, 4), zeros(3), zeros(3, 1), zeros(1))
    let (value, gradients) = value_and_grad(loss, wrong, tensor([[0.0, 0.0]]), tensor([[0.0]]))
''', encoding='utf-8', newline='\n')
    result = h.command(['check', entry, '--json'], success=False)
    diagnostics = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    require(any(item.get('message_type') == 'diagnostic' and item.get('phase') in ['type', 'check']
                for item in diagnostics), 'Wrong parameter shape lacks static type diagnostic')
    h.passed('incompatible_parameter_shape_rejected_by_check_before_execution',
             diagnostics=[item['code'] for item in diagnostics if item.get('message_type') == 'diagnostic'])


def tree(directory):
    return {path.relative_to(directory).as_posix(): digest(path)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def counter_boundary_rejections(h, saved):
    root = h.stage / 'counter-boundary-rejections'
    root.mkdir()
    errors = {}
    for additional_epochs in [0, 1]:
        for mutation in ['positive-step', 'positive-epoch', 'changed-data-update-count']:
            name = f'{mutation}-additional-{additional_epochs}'
            copied = root / name
            shutil.copytree(saved, copied)
            path = copied / 'training.nstate'
            state = read_json(path)
            items = state['payload']['items']
            if mutation == 'positive-step':
                items[2]['items'][2]['value'] += 1
                write_json(path, state)
            elif mutation == 'positive-epoch':
                items[3]['value'] += 1
                write_json(path, state)
            else:
                # Nine rows give batches 4+4+1 and two updates. Four rows give
                # one batch/update, so the saved epochs/updates become invalid.
                # Same-update-count data edits need the full inventory launcher.
                data = copied / 'train.csv'
                lines = data.read_text(encoding='utf-8').splitlines()
                data.write_text('\n'.join(lines[:5]) + '\n', encoding='utf-8', newline='\n')
            artifacts = {artifact: (copied / artifact).read_bytes()
                         for artifact in ['training.nstate', 'model.safetensors']}
            messages = h.run(invoke(copied, True, additional_epochs), success=False)
            diagnostic = next(message for message in messages if message.get('message_type') == 'diagnostic')
            require(diagnostic['code'] == 'NR-RUNTIME-014', 'Counter mismatch lacks boundary assertion diagnostic')
            require({artifact: (copied / artifact).read_bytes() for artifact in artifacts} == artifacts,
                    'Counter/data-plan rejection wrote training or inference artifacts')
            errors[name] = diagnostic['code']
    h.passed('native_positive_step_epoch_inconsistencies_and_changed_update_plan_rejected_even_for_zero_epochs',
             diagnostics=errors, compared_artifacts=['training.nstate', 'model.safetensors'],
             data_plan_case={'old_rows': 9, 'new_rows': 4, 'old_updates_per_epoch': 2, 'new_updates_per_epoch': 1},
             limitation='Prepass counter consistency does not detect changed values/order with unchanged update count; inventory launcher owns full input identity')


def insert_hook_helper(source, hook, effect):
    lines = source.splitlines()
    positions = [index for index, line in enumerate(lines) if line.startswith(f'fn {hook}(')]
    require(len(positions) == 1, f'Model hook {hook} fixture changed')
    lines.insert(positions[0] + 1, '    let unsupported_effect = _verifier_effect_helper()')
    if effect == 'io':
        helper = 'fn _verifier_effect_helper() -> unit:\n    save_state("forbidden-hook-effect.nstate", (1, 1))\n'
    else:
        require(effect == 'rng', 'Unknown hook effect fixture')
        helper = 'fn _verifier_effect_helper() -> Tensor[f32]:\n    return randn(7)\n'
    return '\n'.join(lines) + '\n\n' + helper


def model_effect_gate_cases(h):
    root = h.stage / 'model-hook-effects'
    root.mkdir()
    diagnostics = {}
    artifacts = ['training.nstate', 'model.safetensors', 'forbidden-hook-effect.nstate', 'run.json']
    for hook in ['initialize', 'contract', 'recipe', 'columns', 'metric']:
        for effect in ['io', 'rng']:
            name = f'{hook}-{effect}'
            copied = root / name
            shutil.copytree(ROOT / 'examples/custom-training/regression', copied)
            path = copied / 'model.nr'
            path.write_text(insert_hook_helper(path.read_text(encoding='utf-8'), hook, effect),
                            encoding='utf-8', newline='\n')
            check = h.command(['check', copied / 'main.nr', '--json'], success=False)
            messages = [json.loads(line) for line in check.stdout.splitlines() if line.strip()]
            require(any(message.get('code') == 'NR-UNSUPPORTED-012' for message in messages),
                    f'{name}: static model hook gate lacks forbidden differentiated-effect diagnostic')
            messages = h.run(copied / 'main.nr', success=False)
            require(any(message.get('code') == 'NR-UNSUPPORTED-012' for message in messages),
                    f'{name}: run did not apply static model hook gate')
            require(not any((copied / artifact).exists() for artifact in artifacts),
                    f'{name}: rejected hook executed or published model artifacts')
            destination = root / f'launcher-{name}'
            result = h.launch(copied, destination, 1, success=False, expect_destination_absent=False)
            require('static model/trainer check failed' in result.stderr,
                    'Launcher did not reject model hook during static preflight')
            require(destination.exists() and not any((destination / artifact).exists() for artifact in artifacts),
                    'Launcher static rejection published state, weights, hook effect or receipt')
            diagnostics[name] = 'NR-UNSUPPORTED-012'
    h.passed('all_model_hooks_transitive_io_rng_rejected_by_static_gate_before_model_artifacts',
             diagnostics=diagnostics, effects=['save_state in reachable helper', 'randn in reachable helper'],
             commands=['check', 'run', 'inventory launcher'],
             no_artifacts=artifacts,
             launcher_failure='Incomplete copied source/check diagnostics may remain; no successful-run receipt')


def launcher_cases(h):
    root = h.stage / 'launcher'
    root.mkdir()
    parents = {}
    for name in FIXTURES:
        source = root / f'{name}-source'
        shutil.copytree(ROOT / f'examples/custom-training/{name}', source)
        # Deliberately include settings and nested, unused source. The inventory
        # must cover every input, not just the main.nr/model.nr import pair.
        (source / 'settings.json').write_text('{"fixture": "full inventory"}\n', encoding='utf-8')
        (source / 'components').mkdir()
        (source / 'components/helper.nr').write_text('fn fixture() -> i64:\n    return 1\n', encoding='utf-8')
        expected_inventory = tree(source)
        first, resumed, continuous = [root / f'{name}-{suffix}' for suffix in ['one', 'two', 'continuous']]
        h.launch(source, first, 1)
        before = tree(first)
        h.launch(source, resumed, 1, parent=first)
        h.launch(source, continuous, 2)
        require(tree(first) == before, 'Launcher continuation changed its parent')
        require(read_json(resumed / 'training.nstate') == read_json(continuous / 'training.nstate'),
                'Launcher chain does not match full uninterrupted native state')
        require((resumed / 'model.safetensors').read_bytes() == (continuous / 'model.safetensors').read_bytes(),
                'Launcher chain does not match uninterrupted inference bytes')
        a, b = read_json(first / 'run.json'), read_json(resumed / 'run.json')
        for receipt, directory in [(a, first), (b, resumed)]:
            require(receipt['source_files'] == expected_inventory, 'Launcher missed full input inventory')
            require(receipt['neura_sha256'] == digest(h.binary) and
                    receipt['launcher_sha256'] == digest(ROOT / 'examples/custom-training/train.py'),
                    'Launcher did not pin executable and launcher identity')
            require(receipt['driver_sha256'] == digest(directory / '_invoke.nr'), 'Invocation hash differs')
            require(receipt['artifacts'] == {artifact: digest(directory / artifact)
                    for artifact in ['training.nstate', 'model.safetensors']}, 'Artifact hashes differ')
        require(a['parent_receipt_sha256'] is None and b['parent_receipt_sha256'] == digest(first / 'run.json'),
                'Launcher parent receipt chain differs')
        require(a['epochs_this_run'] == b['epochs_this_run'] == 1, 'Launcher epoch counters differ')
        parents[name] = (source, first)
        h.passed(f'{name}_inventory_launcher_separate_process_chain_matches_continuous',
                 inventory_files=sorted(expected_inventory), parent_unchanged=True,
                 resumed_state_sha256=digest(resumed / 'training.nstate'))

    source, parent = parents['regression']
    protected_parent, protected_source = tree(parent), tree(source)
    messages = {}
    mutations = ['model', 'trainer', 'data', 'settings', 'nested-source', 'extra-input', 'contract']
    for name in mutations:
        copied = root / f'changed-source-{name}'
        shutil.copytree(source, copied)
        if name in ['model', 'trainer', 'data', 'settings', 'nested-source']:
            filename = {'model': 'model.nr', 'trainer': 'main.nr', 'data': 'train.csv',
                        'settings': 'settings.json', 'nested-source': 'components/helper.nr'}[name]
            path = copied / filename
            path.write_bytes(path.read_bytes() + b'\n')
        elif name == 'extra-input':
            (copied / 'extra.txt').write_text('new input inventory entry\n', encoding='utf-8')
        else:
            path = copied / 'model.nr'
            path.write_text(path.read_text(encoding='utf-8').replace('return (1, 2001, 1, 1, 1, 0)',
                                                                   'return (1, 2001, 2, 1, 1, 0)'), encoding='utf-8')
        result = h.launch(copied, root / f'rejected-source-{name}', 1, parent=parent, success=False)
        require('inventory changed' in result.stderr, 'Changed input was not rejected as identity mismatch')
        messages[name] = result.stderr.strip()
    h.passed('launcher_rejects_changed_model_trainer_data_settings_nested_source_and_contract_before_execution',
             rejections=messages)

    messages = {}
    for name in ['version', 'structure', 'inventory-structure', 'duplicate-key', 'state', 'weights', 'driver']:
        copied = root / f'changed-parent-{name}'
        shutil.copytree(parent, copied)
        path = copied / 'run.json'
        receipt = read_json(path)
        if name == 'version':
            receipt['version'] = 999
            write_json(path, receipt)
        elif name == 'structure':
            receipt['unknown'] = True
            write_json(path, receipt)
        elif name == 'inventory-structure':
            receipt['source_files'] = []
            write_json(path, receipt)
        elif name == 'duplicate-key':
            path.write_text('{"version":1,' + path.read_text(encoding='utf-8').lstrip()[1:], encoding='utf-8')
        else:
            artifact = copied / {'state': 'training.nstate', 'weights': 'model.safetensors', 'driver': '_invoke.nr'}[name]
            artifact.write_bytes(artifact.read_bytes() + b' ')
        before = tree(copied)
        result = h.launch(source, root / f'rejected-parent-{name}', 1, parent=copied, success=False)
        require(tree(copied) == before, 'Launcher rejection changed corrupt parent')
        messages[name] = result.stderr.strip()
    h.passed('launcher_rejects_unknown_receipt_version_structure_duplicate_keys_and_changed_saved_artifacts',
             rejections=messages)

    changed_binary = root / 'changed-neura.exe'
    shutil.copyfile(h.binary, changed_binary)
    with changed_binary.open('r+b') as stream:
        stream.seek(-1, 2)
        last = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([last[0] ^ 1]))
    h.launch(source, root / 'rejected-binary', 1, parent=parent, binary=changed_binary, success=False)
    changed_launcher = root / 'changed-launcher.py'
    changed_launcher.write_bytes((ROOT / 'examples/custom-training/train.py').read_bytes() + b'\n# identity change\n')
    h.launch(source, root / 'rejected-launcher', 1, parent=parent, launcher=changed_launcher, success=False)
    require(tree(parent) == protected_parent and tree(source) == protected_source,
            'Launcher proof changed protected source/parent')
    h.passed('launcher_rejects_changed_executable_and_launcher_before_execution')


def scaffold_case(h):
    path = h.stage / 'created-scaffold'
    h.command(['new', path, '--json'])
    require(set(tree(path)) == {'main.nr', 'model.nr', 'train.csv', 'validation.csv', 'predict.nr', 'README.md'},
            'Scaffold simple six-file interface changed')
    h.command(['check', path, '--json'])
    h.run(path / 'main.nr')
    h.run(path / 'predict.nr')
    before = tree(path)
    h.command(['new', path, '--json'], success=False)
    require(tree(path) == before, 'Rejected scaffold overwrite changed files')
    h.passed('new_check_run_and_predict_scaffold_commands_preserved_without_overwrite')


def source_inventory():
    paths = {ROOT / 'crates/neura-cli/src/project.rs', Path(__file__).resolve(),
             ROOT / 'crates/neura-cli/tests/custom_trainer.rs', ROOT / 'docs/custom-model-training.md'}
    paths.update((ROOT / 'crates/neura-cli/templates').rglob('*'))
    paths.update((ROOT / 'examples/custom-training').rglob('*'))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)
            if path.is_file() and path.suffix not in ['.pyc', '.nstate', '.safetensors']
            and '__pycache__' not in path.parts}


def build_source_inventory():
    """Build-input snapshot; other chat owns some concurrently changing files.

    These hashes identify the observed Rust/runtime/core sources. They are not
    a claim that the verifier rebuilt the supplied executable from those bytes.
    The caller's isolated Cargo build report provides build provenance.
    """
    paths = {ROOT / filename for filename in ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml']}
    paths.update((ROOT / 'crates').rglob('*.rs'))
    paths.update((ROOT / 'crates').rglob('Cargo.toml'))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neura', '--binary', dest='neura', type=Path,
                        default=ROOT / 'target/trainer-chat/debug/neura.exe')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'research/results/custom-trainer/epoch-adapter-verification.json')
    args = parser.parse_args()
    binary = args.neura.resolve(strict=True)
    owned_sources = source_inventory()
    report = {'schema_version': 1, 'status': 'running',
              'scope': 'Deterministic CPU tanh MLP regression/classification, literal initialization, fixed CSV order, native .nstate only. One-epoch adapter, flushed boundaries, epoch/update consistency and transitive model-hook I/O/RNG gate. No crash recovery, text-run integration, proof of arbitrary semantic purity, CUDA, speed or memory claim.',
              'binary': {'path': binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else str(binary),
                         'sha256': digest(binary)},
              'source_sha256': owned_sources,
              'build_source_sha256': {'start': build_source_inventory()},
              'environment': {'platform': platform.platform(), 'python_version': platform.python_version()},
              'oracle': {'dependencies': 'Python standard library only; no Neura or tensor-library reference calls',
                         'numeric_atol': ATOL, 'numeric_rtol': RTOL,
                         'finite_difference_epsilon': 1e-5,
                         'chain_comparison': 'Exact entire native state tree and f32 bits; inference safetensors bytes'},
              'assertions': [], 'commands': []}
    try:
        target = ROOT / 'target/trainer-chat'
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='custom-verifier-', dir=target) as temporary:
            h = Harness(binary, Path(temporary), report)
            trainer = (ROOT / 'crates/neura-cli/templates/main.nr').read_bytes()
            for name in FIXTURES:
                require((ROOT / f'examples/custom-training/{name}/main.nr').read_bytes() == trainer,
                        f'{name}: reusable trainer differs from scaffold')
            h.passed('both_models_and_scaffold_use_identical_reusable_trainer', trainer_sha256=hashlib.sha256(trainer).hexdigest())
            saved = {}
            for name, spec in FIXTURES.items():
                source = ROOT / f'examples/custom-training/{name}'
                reference = numeric_probe(h, source, name, spec)
                saved[name] = continuation(h, source, name, reference)
            negative_native_cases(h, saved['regression'])
            counter_boundary_rejections(h, saved['regression'])
            model_effect_gate_cases(h)
            launcher_cases(h)
            scaffold_case(h)
        require(digest(binary) == report['binary']['sha256'], 'Neura binary changed during verification')
        require(source_inventory() == owned_sources, 'Owned production sources changed during verification')
        report['status'] = 'passed'
    except Exception as error:
        report['status'], report['error'] = 'failed', str(error).replace(str(ROOT), '${WORKSPACE}')
        raise
    finally:
        report['build_source_sha256']['end'] = build_source_inventory()
        before, after = report['build_source_sha256']['start'], report['build_source_sha256']['end']
        report['build_source_changed_during_verification'] = before != after
        report['build_source_changed_paths'] = sorted(path for path in set(before) | set(after)
                                                    if before.get(path) != after.get(path))
        report['assertion_count'] = len(report['assertions'])
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
        print(f"{report['status'].upper()}: {report['assertion_count']} checks; {args.output}", flush=True)


if __name__ == '__main__':
    main()
