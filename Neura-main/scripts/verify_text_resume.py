"""Independent real-CLI checks of completed-run, epoch-boundary text resume.

Standard library only. Same-device bitwise continuation and an independent
float64 first-update oracle for the generated linear baseline, not arbitrary
edited programs, crash recovery, general checkpoints, quality or performance.
"""
import argparse
import copy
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

sys.dont_write_bytecode = True
from verify_text_workflow import (compare_metrics, f32, read_table, read_weights,
                                  reference_metrics, scores_for, word_features)

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['amber', 'violet']
BATCH, LR = 4, 0.03
ATOL, RTOL = 2e-6, 2e-5


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def tree(path):
    return {file.relative_to(path).as_posix(): digest(file)
            for file in sorted(path.rglob('*')) if file.is_file()}


def control(path, epochs, mode):
    write_json(path, {'format': 'neura-state', 'version': 1,
                     'payload': {'kind': 'tuple', 'items': [
                         {'kind': 'i64', 'value': epochs}, {'kind': 'i64', 'value': mode}]}})


def decode_state(path):
    wire = read_json(path)
    require(wire['format'] == 'neura-state' and wire['version'] == 1, 'Wrong state format')

    def node(value):
        if value['kind'] == 'i64':
            return value['value']
        if value['kind'] == 'tuple':
            return tuple(node(item) for item in value['items'])
        require(value['kind'] == 'tensor', 'Unknown state leaf')
        encoded = value['bits']
        count = math.prod(value['shape'])
        require(len(encoded) == count * 8, 'Invalid state bit length')
        values = [struct.unpack('<f', struct.pack('<I', int(encoded[i:i + 8], 16)))[0]
                  for i in range(0, len(encoded), 8)]
        require(all(map(math.isfinite, values)), 'Nonfinite state leaf')
        return {'shape': value['shape'], 'values': values, 'bits': encoded}
    return node(wire['payload'])


def flat(values):
    return values[0]['values'] + values[1]['values']


def canonical_receipt_id(receipt):
    value = copy.deepcopy(receipt)
    value.pop('run_id', None)
    # Rust hashes serde_json::to_value(receipt), whose f32 -> Number conversion
    # expands this field to its exact f64 value; disk f32 formatting is shorter.
    value['generation_settings']['lr'] = f32(value['generation_settings']['lr'])
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode('utf-8'))


def reseal(directory):
    receipt = read_json(directory / 'run.json')
    for name in receipt['files']:
        receipt['files'][name] = digest(directory / name)
    receipt['run_id'] = canonical_receipt_id(receipt)
    write_json(directory / 'run.json', receipt)


def gradient(params, rows, recipe):
    """Analytic linear CE/MSE derivative, independently computed in float64."""
    width = len(CLASSES)
    result = [0.0] * len(params)
    matrix, bias = params[:256 * width], params[256 * width:]
    for features, target in rows:
        logits = scores_for(features, [matrix, bias], width)
        if recipe == 'adamw':
            maximum = max(logits)
            exps = [math.exp(value - maximum) for value in logits]
            denominator = math.fsum(exps)
            delta = [(value / denominator - expected) / len(rows)
                     for value, expected in zip(exps, target)]
        else:
            delta = [2 * (value - expected) / (len(rows) * width)
                     for value, expected in zip(logits, target)]
        for axis, feature in enumerate(features):
            for column in range(width):
                result[axis * width + column] += feature * delta[column]
        for column in range(width):
            result[256 * width + column] += delta[column]
    return list(map(f32, result))


def next_reference(parent, rows, recipe, accumulation):
    weights = read_weights(parent / 'model.safetensors', len(CLASSES))
    params = weights[0] + weights[1]
    mean, total = None, 0
    for begin in range(0, min(len(rows), BATCH * accumulation), BATCH):
        batch = rows[begin:begin + BATCH]
        incoming = gradient(params, batch, recipe)
        items = len(batch)
        if mean is None:
            mean = incoming
        else:
            mean = [f32(a * (total / (total + items)) + b * (items / (total + items)))
                    for a, b in zip(mean, incoming)]
        total += items
    require(total == BATCH * accumulation, 'First-window fixture unexpectedly short')
    rate = f32(LR)
    if recipe == 'sgd':
        return {'params': [f32(p - f32(rate * g)) for p, g in zip(params, mean)],
                'items': total}
    state_params, optimizer = decode_state(parent / 'optimizer.nstate')
    require(flat(state_params) == params, 'Parent state/weights disagree')
    first, second, step = flat(optimizer[0]), flat(optimizer[1]), optimizer[2]
    beta1, beta2, epsilon, decay = map(f32, [.9, .999, 1e-8, .01])
    output, moment, variance = [], [], []
    for p, g, m, v in zip(params, mean, first, second):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        update = (m / (1 - beta1 ** (step + 1))) / (math.sqrt(v / (1 - beta2 ** (step + 1))) + epsilon)
        output.append(f32(p * (1 - rate * decay) - rate * update))
        moment.append(f32(m))
        variance.append(f32(v))
    return {'params': output, 'first': moment, 'second': variance,
            'step': step + 1, 'items': total}


def close(actual, expected, name):
    require(len(actual) == len(expected), f'{name}: length mismatch')
    maximum = max((abs(a - b) for a, b in zip(actual, expected)), default=0.0)
    require(all(math.isfinite(a) and abs(a - b) <= ATOL + RTOL * abs(b)
                for a, b in zip(actual, expected)), f'{name}: max error {maximum}')
    return maximum


def fixture():
    samples = []
    for label, count in zip(CLASSES, [8, 9]):
        for index in range(count):
            text = f'{label} synthetic message number {index} category {label}'
            samples.append({'id': f'{label}-{index}', 'kind': 'text', 'text': text,
                            'sha256': sha(text.encode('utf-8')), 'source': 'synthetic:resume-verifier-v1',
                            'annotations': [{'id': f'label-{label}-{index}', 'label': label,
                                             'status': 'accepted', 'origin': 'human',
                                             'target': {'kind': 'class'}}]})
    return {'schema_version': 1, 'name': 'Synthetic epoch-resume contract fixture',
            'classes': CLASSES, 'samples': samples}


def unlabeled():
    value = fixture()
    value['name'] = 'Synthetic inference after resume'
    value['samples'] = [value['samples'][0], value['samples'][-1]]
    for sample in value['samples']:
        sample['annotations'] = []
    return value


def instrument_first_update(directory, recipe):
    """Add observation only after actual generated update; keep its math intact."""
    path = directory / 'main.nr'
    original = path.read_text(encoding='utf-8')
    lines, inside, trainer, markers = [], False, 0, 0
    for line in original.splitlines():
        if line.startswith('fn '):
            inside = line.startswith('fn train_for(')
            if inside:
                trainer += 1
        lines.append(line)
        if line.startswith('fn train_for('):
            lines.append('    var verifier_recorded = false')
        if inside and line.strip() == '# neura-generated-update-v1':
            markers += 1
            indent = line[:len(line) - len(line.lstrip())]
            lines.extend([indent + 'if verifier_recorded == false:',
                          indent + '    save_tensors("verifier-next.safetensors", p)'])
            if recipe == 'adamw':
                lines.append(indent + '    save_state("verifier-next.nstate", (p, optimizer))')
            lines.append(indent + '    verifier_recorded = true')
    require(trainer == 1 and markers in [1, 2], 'Generated update observation markers changed')
    observed = '\n'.join(lines) + '\n'
    path.write_bytes(observed.encode('utf-8'))
    control(directory / 'training-control.nstate', 1, 1)
    return {'original_program_sha256': sha(original.encode('utf-8')),
            'observed_program_sha256': digest(path), 'observation_sites': markers,
            'observation_scope': 'Added first-update save calls and a local boolean only; optimizer and gradient expressions unchanged'}


class Harness:
    def __init__(self, binary, device, stage, report):
        self.binary, self.device, self.stage, self.report = binary, device, stage, report

    def clean(self, value):
        if isinstance(value, str):
            return value.replace(str(self.stage.parent), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
        if isinstance(value, dict):
            return {key: self.clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        return value

    def command(self, arguments, success=True, raw=False):
        arguments = list(map(str, arguments)) + ['--json']
        result = subprocess.run([str(self.binary), *arguments], cwd=self.stage,
                                capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.report['commands'].append({'device': self.device, 'arguments': self.clean(arguments),
                                        'exit_code': result.returncode})
        require(result.returncode in [0, 1, 2], 'CLI crashed or aborted')
        require((result.returncode == 0) == success,
                self.clean(f'{arguments}: exit {result.returncode}: {result.stdout} {result.stderr}'))
        if not success:
            diagnostic = json.loads(result.stderr)
            require(diagnostic.get('message_type') == 'diagnostic', 'Failure has no diagnostic')
            return diagnostic
        if raw:
            events = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
            require(len(events) == 1 and events[0]['message_type'] == 'execution_device', 'Raw execution missing device proof')
            self.device_info(events[0]['device'])
            return result.stdout
        require(not result.stderr, self.clean(f'Unexpected stderr: {result.stderr}'))
        value = json.loads(result.stdout)
        if 'device' in value:
            self.device_info(value['device'])
        return value

    def device_info(self, value):
        require(value['selected'] == self.device and value['backend'] == 'candle-' + self.device,
                'Actual backend differs from requested device')
        require(value['fallback_reason'] is None, 'Explicit execution silently fell back')
        if self.device == 'cuda':
            require(value['ordinal'] == 0 and value['cuda_compiled'], 'Missing strict CUDA identity')

    def passed(self, name, **details):
        self.report['assertions'].append({'name': name, 'device': self.device, 'status': 'passed', **self.clean(details)})
        print(f'PASS {self.device}: {name}', flush=True)

    def prepare(self, project, destination, recipe, accumulation, epochs):
        return self.command(['text', 'prepare', project, destination, '--recipe', recipe,
                             '--epochs', epochs, '--batch', BATCH, '--accumulate', accumulation,
                             '--lr', LR])

    def resume(self, parent, destination, epochs=1, success=True, extra=()):
        # Deliberately omit --device: resumption must inherit the saved backend.
        return self.command(['text', 'resume', parent, destination, '--epochs', epochs, *extra], success)


def verify_run(directory, expected_epochs, parent=None, epoch_segment=1):
    receipt = read_json(directory / 'run.json')
    settings = read_json(directory / 'settings.json')
    require(receipt['schema_version'] == 5 and receipt['workflow_version'] == 'neura-text-v5', 'Wrong resume receipt contract')
    require(settings['schema_version'] == 4 and settings['generated_trainer_version'] == 1, 'Wrong generated trainer contract')
    require(not receipt['program_edited'] and receipt['progress'] is not None, 'Generated run is not resume eligible')
    require(canonical_receipt_id(receipt) == receipt['run_id'], 'Independent receipt canonical hash differs')
    for name, expected in receipt['files'].items():
        require(digest(directory / name) == expected, f'Receipt artifact hash differs: {name}')
    progress = receipt['progress']
    require(progress['checkpoint_contract_version'] == 1 and progress['completed_epochs'] == expected_epochs
            and progress['epochs_this_run'] == epoch_segment and not progress['device_override'], 'Incorrect epoch progress')
    native_control = decode_state(directory / 'training-control.nstate')
    require(native_control == (epoch_segment, int(parent is not None)), 'Native control tuple is not pinned to actual segment')
    if parent is None:
        require(all(progress[key] is None for key in ['parent_run_id', 'parent_receipt_sha256', 'parent_device']), 'Fresh run claims a parent')
    else:
        previous = read_json(parent / 'run.json')
        require(progress['parent_run_id'] == previous['run_id']
                and progress['parent_receipt_sha256'] == digest(parent / 'run.json')
                and progress['parent_device'] == previous['device'], 'Incorrect immediate-parent provenance')
        require(settings == read_json(parent / 'settings.json'), 'Resume changed generator settings')
    return receipt


def verify_device(binary, device, directory, report):
    directory.mkdir()
    h = Harness(binary, device, directory, report)
    project, target = directory / 'labels.json', directory / 'unlabeled.json'
    write_json(project, fixture())
    write_json(target, unlabeled())
    original_inputs = {str(project): digest(project), str(target): digest(target)}
    held_parent = None
    for recipe in ['adamw', 'sgd']:
        for accumulation in [1, 3]:
            case = directory / f'{recipe}-a{accumulation}'
            case.mkdir()
            prepared, references = {}, {}
            for epochs in [1, 2, 3]:
                prepared[epochs] = case / f'prepared-{epochs}'
                h.prepare(project, prepared[epochs], recipe, accumulation, epochs)
                references[epochs] = case / f'continuous-{epochs}'
                h.command(['text', 'train', prepared[epochs], references[epochs], '--device', device])
                verify_run(references[epochs], epochs, epoch_segment=epochs)
            manifest = read_json(prepared[1] / 'manifest.json')
            require(manifest['counts']['train_rows'] == 13 and manifest['counts']['validation_rows'] == 2
                    and manifest['counts']['test_rows'] == 2 and manifest['classes'] == CLASSES, 'Fixture no longer covers a 13-row tail')
            parent = references[1]
            parent_before = tree(parent)
            resumed = {}
            for epochs in [2, 3]:
                child = case / f'resumed-{epochs}'
                h.resume(parent, child)
                receipt = verify_run(child, epochs, parent)
                require(tree(parent) == parent_before, 'Resume mutated its parent')
                for name in ['main.nr', 'manifest.json', 'settings.json', 'train.csv', 'validation.csv', 'test.csv']:
                    require(digest(child / name) == digest(parent / name), f'Resume changed pinned source: {name}')
                require((child / 'model.safetensors').read_bytes() == (references[epochs] / 'model.safetensors').read_bytes(), 'Segmented parameters are not bitwise continuous')
                if recipe == 'adamw':
                    require((child / 'optimizer.nstate').read_bytes() == (references[epochs] / 'optimizer.nstate').read_bytes(), 'Segmented AdamW moments/step differ')
                    expected_steps = epochs * math.ceil(math.ceil(13 / BATCH) / accumulation)
                    require(decode_state(child / 'optimizer.nstate')[1][2] == expected_steps, 'Optimizer step did not advance once per window')
                else:
                    require('optimizer.nstate' not in receipt['files'] and not (child / 'optimizer.nstate').exists(), 'SGD claims hidden optimizer state')
                resumed[epochs] = child
                parent, parent_before = child, tree(child)
            require(len({digest(prepared[n] / 'main.nr') for n in [1, 2, 3]}) == 1, 'Epoch counts changed the generated program')
            h.passed(f'{recipe}_accumulate_{accumulation}_epoch_chain_bitexact',
                     compared_epochs=[2, 3], train_rows=13, microbatch_rows=[4, 4, 4, 1],
                     windows_per_epoch=math.ceil(4 / accumulation),
                     final_weights_sha256=digest(resumed[3] / 'model.safetensors'),
                     final_state_sha256=digest(resumed[3] / 'optimizer.nstate') if recipe == 'adamw' else None,
                     lineage=[read_json(resumed[n] / 'run.json')['progress'] for n in [2, 3]])

            table = read_table(references[1] / 'train.csv', len(CLASSES))
            class_counts = [sum(target[column] for _, target in table) for column in range(len(CLASSES))]
            majority = max(range(len(CLASSES)), key=class_counts.__getitem__)
            require(manifest['majority_class_index'] == majority, 'Manifest majority differs from independent training-row count')
            expected = next_reference(references[1], table, recipe, accumulation)
            observed = case / 'observed-next-update'
            reference_before = tree(references[1])
            shutil.copytree(references[1], observed)
            instrumentation = instrument_first_update(observed, recipe)
            require(instrumentation['original_program_sha256'] == digest(references[1] / 'main.nr'), 'Observation source bytes differ from pinned trainer')
            h.command(['run', observed / 'main.nr', '--device', device, '--max-steps', 1000000,
                       '--max-total-elements', 10000000, '--max-matmul-work', 10000000], raw=True)
            actual_weights = read_weights(observed / 'verifier-next.safetensors', len(CLASSES))
            errors = {'parameters': close(actual_weights[0] + actual_weights[1], expected['params'], 'first next parameters')}
            if recipe == 'adamw':
                p, optimizer = decode_state(observed / 'verifier-next.nstate')
                require(flat(p) == actual_weights[0] + actual_weights[1], 'Observed first update state/weights differ')
                errors['first_moments'] = close(flat(optimizer[0]), expected['first'], 'first next moments')
                errors['second_moments'] = close(flat(optimizer[1]), expected['second'], 'first next variances')
                require(optimizer[2] == expected['step'], 'First resumed optimizer step differs')
            require(tree(references[1]) == reference_before, 'First-update observation mutated its parent')
            h.passed(f'{recipe}_accumulate_{accumulation}_first_resumed_update_float64_oracle',
                     max_abs_errors=errors, samples=expected['items'], **instrumentation)

            child = resumed[3]
            child_before = tree(child)
            evaluation = h.command(['text', 'evaluate', child, '--split', 'test'])
            weights = read_weights(child / 'model.safetensors', len(CLASSES))
            metrics, _, _ = reference_metrics(read_table(child / 'test.csv', len(CLASSES)), weights,
                                               len(CLASSES), majority)
            compare_metrics(evaluation['metrics'], metrics)
            proposals = case / 'proposals.jsonl'
            h.command(['text', 'suggest', child, target, proposals])
            records = [json.loads(line) for line in proposals.read_text(encoding='utf-8').splitlines()]
            targets = {sample['id']: sample for sample in read_json(target)['samples']}
            require(len(records) == len(targets), 'Unexpected resumed proposal count')
            for record in records:
                sample = targets[record['sample_id']]
                scores = scores_for(word_features(sample['text']), weights, len(CLASSES))
                annotation = record['annotation']
                require(annotation['label'] == CLASSES[max(range(len(CLASSES)), key=scores.__getitem__)]
                        and annotation['status'] == 'proposed' and annotation['origin'] == 'model'
                        and annotation['producer'] == 'neura-text@' + read_json(child / 'run.json')['run_id']
                        and annotation.get('confidence') is None and record['source_sha256'] == sample['sha256'],
                        'Resumed proposals differ from independent scores/provenance')
            require(tree(child) == child_before, 'Evaluate/suggest mutated completed child')
            h.passed(f'{recipe}_accumulate_{accumulation}_lineage_inherited_device_and_inference',
                     heldout_metrics=metrics, proposals=len(records), parent_and_child_immutable=True)
            if recipe == 'adamw' and accumulation == 3:
                held_parent = references[1]

    # Boundary rejection probes are independent of backend arithmetic. Exercise
    # them once on CPU; all four strict CUDA chains still run when requested.
    if device == 'cpu':
        verify_rejections(h, held_parent, project, directory)
    require(all(digest(Path(path)) == expected for path, expected in original_inputs.items()), 'Input annotation sources mutated')


def verify_rejections(h, parent, project, directory):
    original = tree(parent)
    reject_root = directory / 'rejections'
    reject_root.mkdir()
    for count in [0, -1, 10001, 10000]:
        destination = reject_root / f'invalid-{count}'
        error = h.resume(parent, destination, count, False)
        require(not destination.exists() and tree(parent) == original, 'Bad count published or changed parent')
        require(error['code'] in ['NR-CLI-001', 'NR-TEXT-113'], 'Bad count returned unrelated diagnostic')
    h.passed('invalid_additional_and_total_epoch_counts_reject_before_publish', counts=[0, -1, 10001, 10000])

    existing = reject_root / 'existing'
    existing.mkdir()
    (existing / 'sentinel').write_bytes(b'keep')
    before = tree(existing)
    h.resume(parent, existing, success=False)
    nested = parent / 'new-child'
    h.resume(parent, nested, success=False)
    require(tree(existing) == before and not nested.exists() and tree(parent) == original, 'Destination guard altered artifacts')
    h.passed('existing_and_parent_nested_destinations_preserve_all_old_bytes')

    mutations = {
        'control': lambda path: control(path / 'training-control.nstate', 1, 2),
        'state': lambda path: (path / 'optimizer.nstate').write_bytes((path / 'optimizer.nstate').read_bytes() + b' '),
        'code': lambda path: (path / 'main.nr').write_bytes((path / 'main.nr').read_bytes() + b'# changed\n'),
        'data': lambda path: (path / 'train.csv').write_bytes((path / 'train.csv').read_bytes() + b'\n'),
        'receipt': lambda path: write_json(path / 'run.json', {**read_json(path / 'run.json'), 'program_stdout': 'changed'}),
    }
    errors = {}
    for name, mutate in mutations.items():
        copied = reject_root / f'tampered-{name}'
        shutil.copytree(parent, copied)
        mutate(copied)
        changed = tree(copied)
        destination = reject_root / f'tampered-{name}-output'
        error = h.resume(copied, destination, success=False)
        require(error['code'] in ['NR-TEXT-107', 'NR-TEXT-111', 'NR-TEXT-113'], f'Unrelated {name} tamper diagnostic')
        require(not destination.exists() and tree(copied) == changed, 'Tamper rejection published or mutated input')
        errors[name] = error['code']
    h.passed('pinned_control_state_code_data_and_receipt_tampering_rejected', diagnostics=errors)

    errors = {}
    for name in ['mode', 'epoch-count', 'optimizer-step', 'state-weights']:
        copied = reject_root / f'resealed-{name}'
        shutil.copytree(parent, copied)
        if name in ['mode', 'epoch-count']:
            control(copied / 'training-control.nstate', 1 if name == 'mode' else 2, 2 if name == 'mode' else 0)
        else:
            wire = read_json(copied / 'optimizer.nstate')
            if name == 'optimizer-step':
                wire['payload']['items'][1]['items'][2]['value'] += 1
            else:
                leaf = wire['payload']['items'][0]['items'][0]
                # Valid finite tensor with the same shape, different first bit.
                leaf['bits'] = f'{int(leaf["bits"][:8], 16) ^ 1:08x}' + leaf['bits'][8:]
            write_json(copied / 'optimizer.nstate', wire)
        reseal(copied)
        changed = tree(copied)
        destination = reject_root / f'resealed-{name}-output'
        error = h.resume(copied, destination, success=False)
        require(error['code'] == 'NR-TEXT-113', f'Coherently hashed {name} escaped resume contract validation: {error}')
        require(not destination.exists() and tree(copied) == changed, 'Contract rejection changed files')
        errors[name] = error['code']
    h.passed('coherently_rehashed_controls_and_checkpoint_inconsistencies_still_rejected', diagnostics=errors)

    prepared = reject_root / 'edited-prepared'
    h.prepare(project, prepared, 'adamw', 3, 1)
    path = prepared / 'main.nr'
    path.write_bytes(path.read_bytes() + b'# user edit remains executable\n')
    edited = reject_root / 'edited-run'
    h.command(['text', 'train', prepared, edited, '--device', 'cpu'])
    receipt = read_json(edited / 'run.json')
    require(receipt['program_edited'] and receipt['progress'] is None, 'Edited training falsely claims resumable recipe')
    before = tree(edited)
    destination = reject_root / 'edited-resume'
    error = h.resume(edited, destination, success=False)
    require(error['code'] == 'NR-TEXT-113' and not destination.exists() and tree(edited) == before, 'Edited-program resume was not safely rejected')
    h.passed('edited_program_runs_but_does_not_claim_generic_resume')
    require(tree(parent) == original, 'Rejection probes modified protected parent')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'dist/neura.exe')
    parser.add_argument('--cuda-binary', type=Path)
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/text-resume.json')
    args = parser.parse_args()
    binaries = [('cpu', args.binary.resolve(strict=True))]
    if args.cuda_binary or args.require_cuda:
        binaries.append(('cuda', (args.cuda_binary or args.binary).resolve(strict=True)))
    paths = {ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml'}
    paths.update((ROOT / 'crates').rglob('*.rs'))
    paths.update((ROOT / 'crates').rglob('Cargo.toml'))
    source_hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}
    report = {'schema_version': 1, 'status': 'running',
              'scope': 'Completed generated-baseline runs only; epoch-boundary continuation on each same backend. No crash recovery, generic edited-program resume, cross-device bitwise, quality or performance claim.',
              'binaries': {device: {'path': path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
                                    'sha256': digest(path)} for device, path in binaries},
              'test_file': {'path': 'scripts/verify_text_resume.py', 'sha256': digest(Path(__file__))},
              'oracle_helpers': {'scripts/verify_text_workflow.py': digest(ROOT / 'scripts/verify_text_workflow.py')},
              'source_sha256': source_hashes,
              'environment': {'platform': platform.platform(), 'python_version': platform.python_version()},
              'oracle': {'first_update_atol': ATOL, 'first_update_rtol': RTOL,
                         'chain_comparison': 'Exact F32 safetensors/state bits and optimizer step, epoch2 and epoch3 separately',
                         'first_update': 'Independent float64 linear CE/MSE derivatives and SGD/AdamW from manually decoded parent weights/state; observation inserted after actual generated update'},
              'cuda_status': 'requested_strict' if len(binaries) == 2 else 'not_requested',
              'assertions': [], 'commands': []}
    try:
        (ROOT / 'target').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='text-resume-verify-', dir=ROOT / 'target') as temporary:
            for device, binary in binaries:
                verify_device(binary, device, Path(temporary) / device, report)
        require(all(digest(path) == report['binaries'][device]['sha256'] for device, path in binaries), 'Executing binary changed during verification')
        require(all(digest(ROOT / path) == expected for path, expected in source_hashes.items()), 'Production source changed during verification')
        report['status'] = 'passed'
        if len(binaries) == 2:
            report['cuda_status'] = 'passed_actual_strict_cuda'
    except Exception as error:
        report['status'], report['error'] = 'failed', str(error).replace(str(ROOT), '${WORKSPACE}')
        raise
    finally:
        report['assertion_count'] = len(report['assertions'])
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
        print(f"{report['status'].upper()}: {report['assertion_count']} checks; {args.output}", flush=True)


if __name__ == '__main__':
    main()
