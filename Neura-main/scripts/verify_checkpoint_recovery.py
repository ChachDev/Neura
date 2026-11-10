"""Independent CPU process-restart checks for epoch-boundary text checkpoints.

Standard library only. Every CLI invocation is a fresh process. The numerical
oracle is an uninterrupted run of the same generated Neura program and backend;
raw F32 weight payloads and native optimizer-state bits must match exactly.
This does not claim recovery inside an epoch, cross-backend equivalence, power
loss survival, arbitrary edited programs, quality, performance, or CUDA coverage.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['amber', 'violet']
BATCH, LR, EPOCHS = 4, 0.03, 3
DEVICE_FIELDS = ['requested', 'selected', 'ordinal', 'fallback_reason', 'cuda_compiled', 'backend']


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def device_digest(device):
    # The native version-1 DeviceInfo struct has this field order. Construct it
    # explicitly rather than relying on the order of properties in plan.json.
    return sha(json.dumps({field: device[field] for field in DEVICE_FIELDS},
                          ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2,
                                 allow_nan=False) + '\n').encode('utf-8'))


def tree(path):
    return {item.relative_to(path).as_posix(): digest(item)
            for item in sorted(path.rglob('*')) if item.is_file()}


def source_inventory():
    paths = {ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml', Path(__file__).resolve()}
    paths.update((ROOT / 'crates').rglob('*.rs'))
    paths.update((ROOT / 'crates').rglob('Cargo.toml'))
    paths.update(path for directory in [ROOT / 'crates/neura-cli/templates', ROOT / 'crates/neura-cli/assets']
                 for path in directory.rglob('*') if path.is_file())
    paths.update((ROOT / 'spec').glob('*checkpoint*.json'))
    paths.add(ROOT / 'spec/text-run.schema.json')
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}


def unchanged(path, snapshot, message):
    require(tree(path) == snapshot, message)


def fixture():
    samples = []
    for label, count in zip(CLASSES, [8, 9]):
        for index in range(count):
            text = f'{label} synthetic message number {index} category {label}'
            samples.append({'id': f'{label}-{index}', 'kind': 'text', 'text': text,
                            'sha256': sha(text.encode('utf-8')),
                            'source': 'synthetic:checkpoint-verifier-v1',
                            'annotations': [{'id': f'label-{label}-{index}',
                                             'label': label, 'status': 'accepted',
                                             'origin': 'human',
                                             'target': {'kind': 'class'}}]})
    return {'schema_version': 1, 'name': 'Synthetic checkpoint restart fixture',
            'classes': CLASSES, 'samples': samples}


def raw_weights(path):
    data = path.read_bytes()
    require(8 <= len(data) <= 64 * 1024 * 1024, 'Invalid safetensors size')
    header_size = struct.unpack('<Q', data[:8])[0]
    require(2 <= header_size <= 1024 * 1024 and 8 + header_size <= len(data),
            'Invalid safetensors header size')
    header = json.loads(data[8:8 + header_size])
    require(set(header) - {'__metadata__'} == {'tuple.0', 'tuple.1'},
            'Wrong generated parameter tuple')
    payload, result, intervals = data[8 + header_size:], {}, []
    for key, shape in [('tuple.0', [256, 2]), ('tuple.1', [2])]:
        tensor = header[key]
        begin, end = tensor['data_offsets']
        require(tensor['dtype'] == 'F32' and tensor['shape'] == shape,
                'Wrong parameter dtype or shape')
        require(0 <= begin < end <= len(payload) and end - begin == math.prod(shape) * 4,
                'Invalid safetensors offsets')
        bits = payload[begin:end]
        require(all(math.isfinite(value) for value in struct.unpack(f'<{math.prod(shape)}f', bits)),
                'Nonfinite parameter')
        result[key] = bits
        intervals.append((begin, end))
    require(sorted(intervals) == [(0, 256 * 2 * 4), (256 * 2 * 4, len(payload))],
            'Overlapping or uncovered safetensors payload')
    return result


def decode_state(path):
    envelope = read_json(path)
    require(set(envelope) == {'format', 'version', 'payload'}
            and envelope['format'] == 'neura-state' and envelope['version'] == 1,
            'Wrong native state envelope')

    def node(value, depth=0):
        require(depth <= 16, 'Native state nesting exceeds contract')
        if value['kind'] == 'i64':
            require(set(value) == {'kind', 'value'} and isinstance(value['value'], int),
                    'Wrong native integer leaf')
            return value['value']
        if value['kind'] == 'tuple':
            require(set(value) == {'kind', 'items'} and value['items'], 'Wrong native tuple')
            return tuple(node(item, depth + 1) for item in value['items'])
        require(value['kind'] == 'tensor' and set(value) == {'kind', 'shape', 'bits'},
                'Wrong native tensor leaf')
        encoded, count = value['bits'], math.prod(value['shape'])
        require(len(encoded) == count * 8 and all(c in '0123456789abcdef' for c in encoded),
                'Wrong native tensor bit encoding')
        payload = b''.join(struct.pack('<I', int(encoded[i:i + 8], 16))
                           for i in range(0, len(encoded), 8))
        require(all(math.isfinite(value) for value in struct.unpack(f'<{count}f', payload)),
                'Nonfinite native tensor')
        return {'shape': value['shape'], 'bytes': payload}

    return node(envelope['payload'])


def validate_state(directory, recipe, epochs, accumulation):
    weights = raw_weights(directory / 'model.safetensors')
    if recipe == 'sgd':
        require(not (directory / 'optimizer.nstate').exists(), 'SGD has hidden optimizer state')
        return None
    parameters, optimizer = decode_state(directory / 'optimizer.nstate')
    require(len(parameters) == 2 and len(optimizer) == 3, 'Wrong AdamW state tuple')
    for index in [0, 1]:
        require(parameters[index]['bytes'] == weights[f'tuple.{index}'],
                'Native saved parameters disagree with inference weights')
        for moment in optimizer[:2]:
            require(moment[index]['shape'] == parameters[index]['shape'], 'Wrong moment shape')
    for tensor in optimizer[1]:
        require(all(value >= 0 for value in struct.unpack(f'<{len(tensor["bytes"]) // 4}f', tensor['bytes'])),
                'Negative AdamW second moment')
    expected_step = epochs * math.ceil(math.ceil(13 / BATCH) / accumulation)
    require(optimizer[2] == expected_step, f'Wrong AdamW step: {optimizer[2]} != {expected_step}')
    return optimizer[2]


def compare_run(actual, reference, recipe, accumulation, epochs=EPOCHS):
    require(raw_weights(actual / 'model.safetensors') == raw_weights(reference / 'model.safetensors'),
            'Restarted raw F32 weights differ from uninterrupted reference')
    step = validate_state(actual, recipe, epochs, accumulation)
    if recipe == 'adamw':
        require(decode_state(actual / 'optimizer.nstate') == decode_state(reference / 'optimizer.nstate'),
                'Restarted native parameters, moments or step differ from uninterrupted reference')
        require((actual / 'optimizer.nstate').read_bytes() == (reference / 'optimizer.nstate').read_bytes(),
                'Restarted raw native state serialization differs from uninterrupted reference')
    receipt = read_json(actual / 'run.json')
    require(receipt['schema_version'] == 5 and receipt['workflow_version'] == 'neura-text-v5',
            'Recovery changed the completed-run receipt contract')
    require(receipt['progress']['completed_epochs'] == epochs and not receipt['program_edited'],
            'Wrong completed progress after restart')
    reference_receipt = read_json(reference / 'run.json')
    require(all(receipt[name] == reference_receipt[name]
                for name in ['train_metrics', 'validation_metrics']),
            'Recovered evaluation differs from continuous final weights')
    for name, expected in receipt['files'].items():
        require(digest(actual / name) == expected, f'Completed artifact hash differs: {name}')
    return {'weights_sha256': digest(actual / 'model.safetensors'),
            'native_state_sha256': digest(actual / 'optimizer.nstate') if recipe == 'adamw' else None,
            'optimizer_step': step, 'completed_epochs': epochs}


class Harness:
    def __init__(self, binary, stage, logs, report):
        self.binary, self.stage, self.logs, self.report = binary, stage, logs, report

    def clean(self, value):
        if isinstance(value, str):
            return value.replace(str(self.stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        if isinstance(value, dict):
            return {key: self.clean(item) for key, item in value.items()}
        return value

    def command(self, arguments, *, fault=None, rejected=False, codes=None):
        arguments = list(map(str, arguments)) + ['--json']
        environment = os.environ.copy()
        environment.pop('NEURA_CHECKPOINT_FAULT', None)
        if fault:
            environment['NEURA_CHECKPOINT_FAULT'] = fault
        with subprocess.Popen([str(self.binary), *arguments], cwd=self.stage,
                              env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding='utf-8') as process:
            try:
                stdout, stderr = process.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
            result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
            process_id = process.pid
        index = len(self.report['commands']) + 1
        log = self.logs / f'command-{index:03d}.json'
        record = {'arguments': self.clean(arguments), 'fault': fault, 'process_id': process_id,
                  'exit_code': result.returncode, 'stdout': self.clean(result.stdout),
                  'stderr': self.clean(result.stderr)}
        write_json(log, record)
        self.report['commands'].append({key: value for key, value in record.items()
                                        if key not in ['stdout', 'stderr']} |
                                       {'log': log.name, 'log_sha256': digest(log)})
        expected = 86 if fault else None if rejected else 0
        if fault:
            require(result.returncode == expected,
                    f'Fault did not hard-exit 86: {record}')
            return None
        if rejected:
            require(result.returncode in [1, 2], f'Invalid recovery was not safely rejected: {record}')
        else:
            require(result.returncode == 0, f'CLI failed: {record}')
        if rejected:
            require(not result.stdout, f'Diagnostic unexpectedly mixed with standard output: {record}')
            value = json.loads(result.stderr)
            require(value.get('code') in (codes or ['NR-TEXT-114']),
                    f'Unrelated rejection diagnostic: {record}')
        else:
            require(not result.stderr, f'Unexpected CLI stderr: {record}')
            value = json.loads(result.stdout)
        if not rejected and 'device' in value:
            require(value['device']['selected'] == 'cpu'
                    and value['device']['backend'] == 'candle-cpu'
                    and value['device']['fallback_reason'] is None,
                    'Requested CPU was not the selected actual backend')
        return value

    def passed(self, name, **details):
        self.report['assertions'].append({'name': name, 'status': 'passed', **self.clean(details)})
        print(f'PASS cpu: {name}', flush=True)

    def prepare(self, project, output, recipe, accumulation, epochs=EPOCHS):
        self.command(['text', 'prepare', project, output, '--recipe', recipe,
                      '--epochs', epochs, '--batch', BATCH, '--accumulate', accumulation,
                      '--lr', LR])

    def recover(self, journal, output, **options):
        return self.command(['text', 'recover', journal, output], **options)


def generations(journal):
    return sorted(path for path in (journal / 'generations').glob('generation-*') if path.is_dir())


def validate_journal(journal, recipe, accumulation, completed):
    plan = read_json(journal / 'plan.json')
    require(set(plan) == {'schema_version', 'kind', 'boundary', 'data_order', 'rng',
                         'budget_policy', 'runtime_binary_sha256', 'device', 'device_sha256',
                         'limits', 'input_files', 'progress'}, 'Wrong strict journal plan fields')
    require(plan['schema_version'] == 1 and plan['kind'] == 'neura-text-checkpoint-journal',
            'Wrong journal plan version or kind')
    require(plan['boundary'] == 'completed-epoch-empty-accumulator-v1'
            and plan['data_order'] == 'train-csv-file-order-repeat-from-start-v1'
            and plan['rng'] == 'initialization-only-no-stochastic-training-v1'
            and plan['budget_policy'] == 'equal-share-per-requested-epoch-v1',
            'Wrong deterministic boundary, data, RNG or budget policy')
    require(plan['input_files'] == tree(journal / 'input'), 'Independent input inventory hash mismatch')
    settings = read_json(journal / 'input/settings.json')
    require(settings['schema_version'] == 4 and settings['generated_trainer_version'] == 1
            and settings['recipe'] == recipe and settings['batch'] == BATCH
            and settings['accumulation_steps'] == accumulation,
            'Independent pinned generated trainer settings mismatch')
    require(plan['runtime_binary_sha256'] == settings['preparation_binary_sha256'],
            'Preparation and checkpoint execution fingerprint differ in same-binary fixture')
    require(plan['device']['selected'] == 'cpu' and plan['device']['ordinal'] is None
            and plan['device']['backend'] == 'candle-cpu', 'Plan did not pin actual CPU backend')
    require(device_digest(plan['device']) == plan['device_sha256'],
            'Independent serialized device hash mismatch')
    base = plan['progress']['completed_epochs'] - plan['progress']['epochs_this_run']
    require(completed == [base + index for index in range(1, len(completed) + 1)],
            'Caller expected epochs are inconsistent with plan')
    items = generations(journal)
    require(len(items) == len(completed), 'Unexpected number of published generations')
    require([item.name for item in items] == [f'generation-{index:06d}'
                                             for index in range(1, len(items) + 1)],
            'Published generation sequence is not contiguous')
    proofs, previous_hash = [], None
    for item, epoch in zip(items, completed):
        metadata = read_json(item / 'checkpoint.json')
        require(set(metadata) == {'schema_version', 'boundary', 'plan_sha256',
                                 'previous_checkpoint_sha256', 'generation',
                                 'completed_epochs_this_run', 'completed_epochs',
                                 'completed_updates', 'completed_train_rows_this_run',
                                 'pending_microbatches', 'files'}, 'Wrong strict checkpoint fields')
        generation = epoch - base
        files = tree(item)
        files.pop('checkpoint.json')
        require(metadata['schema_version'] == 1 and metadata['boundary'] == plan['boundary'],
                'Wrong checkpoint schema or boundary version')
        require(metadata['plan_sha256'] == digest(journal / 'plan.json')
                and metadata['previous_checkpoint_sha256'] == previous_hash,
                'Independent checkpoint plan or predecessor hash mismatch')
        require(metadata['generation'] == generation
                and metadata['completed_epochs_this_run'] == generation
                and metadata['completed_epochs'] == epoch
                and metadata['completed_updates'] == epoch * math.ceil(math.ceil(13 / BATCH) / accumulation)
                and metadata['completed_train_rows_this_run'] == generation * 13
                and metadata['pending_microbatches'] == 0,
                'Independent checkpoint progress, updates, rows or empty-window check failed')
        require(metadata['files'] == files and set(files) ==
                ({'model.safetensors', 'optimizer.nstate'} if recipe == 'adamw' else {'model.safetensors'}),
                'Independent generation artifact inventory hash mismatch')
        validate_state(item, recipe, epoch, accumulation)
        previous_hash = digest(item / 'checkpoint.json')
        proofs.append({'generation': item.name, 'completed_epochs': epoch,
                       'metadata_sha256': previous_hash,
                       'files': tree(item)})
    return proofs


def matrix(h, project, directory):
    held = None
    for recipe in ['adamw', 'sgd']:
        for accumulation in [1, 3]:
            case = directory / f'{recipe}-a{accumulation}'
            case.mkdir()
            prepared, reference = case / 'prepared', case / 'reference'
            h.prepare(project, prepared, recipe, accumulation)
            manifest = read_json(prepared / 'manifest.json')
            require(manifest['counts']['train_rows'] == 13
                    and manifest['counts']['validation_rows'] == 2
                    and manifest['counts']['test_rows'] == 2,
                    'Fixture no longer covers microbatches 4,4,4,1')
            before = tree(prepared)
            h.command(['text', 'train', prepared, reference, '--device', 'cpu'])
            reference_before = tree(reference)
            reference_proof = compare_run(reference, reference, recipe, accumulation)

            journal, discarded = case / 'journal-chain', case / 'discarded-first-run'
            h.command(['text', 'train', prepared, discarded, '--device', 'cpu',
                       '--checkpoint-dir', journal], fault='before-generation:2')
            require(not discarded.exists(), 'Interrupted train published an incomplete completed run')
            validate_journal(journal, recipe, accumulation, [1])
            if recipe == 'adamw' and accumulation == 3:
                held = case / 'interrupted-journal-snapshot'
                shutil.copytree(journal, held)
            durable = tree(generations(journal)[0])
            journal_identity = {name: digest(journal / name) for name in ['plan.json']}
            snapshot_before = tree(journal / 'input')
            middle = case / 'discarded-second-run'
            h.recover(journal, middle, fault='after-generation:2')
            require(not middle.exists(), 'Interrupted recovery published an incomplete completed run')
            validate_journal(journal, recipe, accumulation, [1, 2])
            unchanged(generations(journal)[0], durable, 'Recovery overwrote a committed generation')
            final_discarded = case / 'discarded-before-final-publication'
            h.recover(journal, final_discarded, fault='before-run:3')
            require(not final_discarded.exists(), 'Before-run crash published the completed run')
            validate_journal(journal, recipe, accumulation, [1, 2, 3])
            final = case / 'restarted-final'
            result = h.recover(journal, final)
            require(result['recovered_epochs_this_run'] == 3 and result['training_elapsed_ms'] == 0,
                    'Recovery reran training after all epochs were already committed')
            proof = compare_run(final, reference, recipe, accumulation)
            journal_proof = validate_journal(journal, recipe, accumulation, [1, 2, 3])
            unchanged(generations(journal)[0], durable, 'Final cleanup destroyed the old durable generation')
            require(all(digest(journal / name) == expected for name, expected in journal_identity.items()),
                    'Recovery mutated the immutable plan')
            unchanged(journal / 'input', snapshot_before, 'Recovery mutated the immutable input snapshot')
            unchanged(prepared, before, 'Recovery mutated prepared input')
            unchanged(reference, reference_before, 'Recovery mutated the continuous reference')
            h.passed(f'{recipe}_a{accumulation}_new_process_restart_chain_bitexact',
                     interruption=['before-generation:2', 'after-generation:2', 'before-run:3'],
                     train_rows=13, microbatch_rows=[4, 4, 4, 1],
                     empty_accumulation_window_at_commit=True,
                     reference=reference_proof, recovered=proof, generations=journal_proof)

            # The last completed generation must remain usable even when all work
            # is already committed and normal cleanup has run.
            complete_before = tree(journal)
            republished = case / 'republished-complete'
            h.recover(journal, republished)
            compare_run(republished, reference, recipe, accumulation)
            unchanged(journal, complete_before, 'Zero-training recovery mutated durable journal')
            h.passed(f'{recipe}_a{accumulation}_completed_journal_survives_cleanup')

            # A completed-run parent and the resume journal have separate lineage.
            prepared_one, parent = case / 'prepared-one', case / 'parent-one'
            h.prepare(project, prepared_one, recipe, accumulation, 1)
            h.command(['text', 'train', prepared_one, parent, '--device', 'cpu'])
            parent_before = tree(parent)
            resumed_journal, resumed_discarded = case / 'resume-journal', case / 'discarded-resume'
            h.command(['text', 'resume', parent, resumed_discarded, '--epochs', 2,
                       '--checkpoint-dir', resumed_journal], fault='after-generation:1')
            require(not resumed_discarded.exists(), 'Interrupted resume published a final run')
            validate_journal(resumed_journal, recipe, accumulation, [2])
            resumed_final = case / 'resumed-restarted-final'
            h.recover(resumed_journal, resumed_final)
            proof = compare_run(resumed_final, reference, recipe, accumulation)
            receipt = read_json(resumed_final / 'run.json')
            parent_receipt = read_json(parent / 'run.json')
            require(receipt['progress']['parent_run_id'] == parent_receipt['run_id']
                    and receipt['progress']['parent_receipt_sha256'] == digest(parent / 'run.json'),
                    'Recovery lost immediate completed-run parent lineage')
            unchanged(parent, parent_before, 'Journaled resume or recovery mutated parent')
            h.passed(f'{recipe}_a{accumulation}_completed_parent_resume_recovery_bitexact',
                     recovered=proof, parent_immutable=True)
    return held


def rejections(h, original, project, directory):
    require(original is not None, 'Missing interrupted journal for negative probes')
    protected = tree(original)
    directory.mkdir()

    def rejected(name, mutate, codes=None):
        copied, output = directory / name, directory / f'{name}-output'
        shutil.copytree(original, copied)
        mutate(copied)
        before = tree(copied)
        diagnostic = h.recover(copied, output, rejected=True, codes=codes)
        require(not output.exists(), f'{name} rejection published output')
        unchanged(copied, before, f'{name} rejection changed journal')
        h.passed(f'{name}_rejected_without_mutation', diagnostic=diagnostic['code'])

    def change_json(path, field, value):
        data = read_json(path)
        data[field] = value
        write_json(path, data)

    def reseal_generation(root):
        previous = None
        for item in generations(root):
            metadata = read_json(item / 'checkpoint.json')
            metadata['plan_sha256'] = digest(root / 'plan.json')
            metadata['previous_checkpoint_sha256'] = previous
            metadata['files'] = {name: digest(item / name) for name in metadata['files']}
            write_json(item / 'checkpoint.json', metadata)
            previous = digest(item / 'checkpoint.json')

    def coherent_plan(root, field, value):
        change_json(root / 'plan.json', field, value)
        reseal_generation(root)

    def coherent_state(root, mutation):
        item = generations(root)[0]
        wire = read_json(item / 'optimizer.nstate')
        mutation(wire)
        write_json(item / 'optimizer.nstate', wire)
        reseal_generation(root)

    def wrong_step(wire):
        wire['payload']['items'][1]['items'][2]['value'] += 1

    def wrong_state_parameters(wire):
        leaf = wire['payload']['items'][0]['items'][0]
        leaf['bits'] = f'{int(leaf["bits"][:8], 16) ^ 1:08x}' + leaf['bits'][8:]

    def coherent_device(root):
        plan = read_json(root / 'plan.json')
        plan['device']['ordinal'] = 1
        plan['device_sha256'] = device_digest(plan['device'])
        write_json(root / 'plan.json', plan)
        reseal_generation(root)

    def coherent_input(root, mutate):
        mutate(root / 'input')
        plan = read_json(root / 'plan.json')
        plan['input_files'] = tree(root / 'input')
        write_json(root / 'plan.json', plan)
        reseal_generation(root)

    rejected('torn-plan', lambda root: (root / 'plan.json').write_bytes(b'{"schema_version":'))
    rejected('plan-version', lambda root: change_json(root / 'plan.json', 'schema_version', 999))
    rejected('plan-unknown-field', lambda root: change_json(root / 'plan.json', 'unexpected', True))
    rejected('changed-code', lambda root: (root / 'input/main.nr').write_bytes(
        (root / 'input/main.nr').read_bytes() + b'# changed\n'))
    rejected('changed-data', lambda root: (root / 'input/train.csv').write_bytes(
        (root / 'input/train.csv').read_bytes() + b'\n'))
    rejected('changed-settings', lambda root: change_json(root / 'input/settings.json', 'lr', 0.031))
    rejected('torn-checkpoint', lambda root: (generations(root)[0] / 'checkpoint.json').write_bytes(b'{'))
    rejected('checkpoint-version', lambda root: change_json(
        generations(root)[0] / 'checkpoint.json', 'schema_version', 999))
    rejected('checkpoint-unknown-field', lambda root: change_json(
        generations(root)[0] / 'checkpoint.json', 'unexpected', True))
    rejected('torn-weights', lambda root: (generations(root)[0] / 'model.safetensors').write_bytes(b'\0' * 9))
    rejected('torn-native-state', lambda root: (generations(root)[0] / 'optimizer.nstate').write_bytes(b'{'))
    rejected('missing-native-state', lambda root: (generations(root)[0] / 'optimizer.nstate').unlink())
    rejected('rehashed-optimizer-step', lambda root: coherent_state(root, wrong_step))
    rejected('rehashed-state-weights-disagreement', lambda root: coherent_state(root, wrong_state_parameters))
    rejected('rehashed-native-state-version', lambda root: coherent_state(
        root, lambda wire: wire.update(version=999)))
    rejected('rehashed-device-policy', coherent_device)
    rejected('rehashed-runtime-fingerprint', lambda root: coherent_plan(root, 'runtime_binary_sha256', '0' * 64))
    rejected('rehashed-data-order-policy', lambda root: coherent_plan(root, 'data_order', 'shuffle-v1'))
    rejected('rehashed-rng-policy', lambda root: coherent_plan(root, 'rng', 'unrecorded-random-v1'))
    rejected('rehashed-budget-policy', lambda root: coherent_plan(root, 'budget_policy', 'reset-per-epoch-v1'))
    rejected('rehashed-edited-source', lambda root: coherent_input(root, lambda source:
        (source / 'main.nr').write_bytes((source / 'main.nr').read_bytes() + b'# edited\n')))
    rejected('rehashed-unused-source-inventory', lambda root: coherent_input(root, lambda source:
        (source / 'unused.nr').write_bytes(b'fn unused() -> i64:\n    return 0\n')))
    rejected('rehashed-settings-program-disagreement', lambda root: coherent_input(root, lambda source:
        change_json(source / 'settings.json', 'lr', 0.031)))
    rejected('rehashed-data-manifest-disagreement', lambda root: coherent_input(root, lambda source:
        (source / 'train.csv').write_bytes((source / 'train.csv').read_bytes() + b'\n')))
    rejected('checkpoint-nonempty-accumulation', lambda root: change_json(
        generations(root)[0] / 'checkpoint.json', 'pending_microbatches', 1))
    rejected('checkpoint-false-row-cursor', lambda root: change_json(
        generations(root)[0] / 'checkpoint.json', 'completed_train_rows_this_run', 12))
    rejected('checkpoint-false-optimizer-updates', lambda root: change_json(
        generations(root)[0] / 'checkpoint.json', 'completed_updates', 1))

    # A partial directory is uncommitted; its existence cannot hide generation 1.
    copied = directory / 'ignored-partial'
    shutil.copytree(original, copied)
    partial = copied / 'generations/.neura-text-unpublished-verifier'
    partial.mkdir()
    (partial / 'checkpoint.json').write_bytes(b'{')
    (partial / 'optimizer.nstate').write_bytes(b'{')
    partial_before, durable_before = tree(partial), tree(generations(copied)[0])
    output = directory / 'ignored-partial-output'
    h.recover(copied, output)
    reference = original.parent / 'reference'
    compare_run(output, reference, 'adamw', 3)
    unchanged(partial, partial_before, 'Recovery changed unrelated unpublished staging directory')
    unchanged(generations(copied)[0], durable_before, 'Partial handling changed committed generation')
    h.passed('unpublished_partial_generation_ignored_without_losing_durable_checkpoint')

    existing = directory / 'existing-output'
    existing.mkdir()
    (existing / 'sentinel').write_bytes(b'keep')
    existing_before = tree(existing)
    h.recover(original, existing, rejected=True, codes=['NR-TEXT-104', 'NR-TEXT-105', 'NR-TEXT-114'])
    unchanged(existing, existing_before, 'Destination guard overwrote existing files')
    nested = original / 'forbidden-output'
    h.recover(original, nested, rejected=True, codes=['NR-TEXT-104', 'NR-TEXT-105', 'NR-TEXT-114'])
    require(not nested.exists(), 'Recovery published output inside protected journal')
    unchanged(original, protected, 'Destination rejection mutated parent journal')
    h.passed('existing_and_journal_nested_destinations_preserved')

    prepared_source = original.parent / 'prepared'
    prepared_before = tree(prepared_source)
    no_overwrite_output = directory / 'existing-journal-output'
    h.command(['text', 'train', prepared_source, no_overwrite_output,
               '--device', 'cpu', '--checkpoint-dir', original],
              rejected=True, codes=['NR-TEXT-105'])
    require(not no_overwrite_output.exists(), 'Existing journal guard published a run')
    new_journal = directory / 'existing-run-journal'
    h.command(['text', 'train', prepared_source, existing, '--device', 'cpu',
               '--checkpoint-dir', new_journal], rejected=True, codes=['NR-TEXT-105'])
    require(not new_journal.exists(), 'Existing destination guard published a journal')
    unchanged(existing, existing_before, 'Checkpoint start overwrote existing destination')
    overlapping = directory / 'identical-journal-and-run'
    h.command(['text', 'train', prepared_source, overlapping, '--device', 'cpu',
               '--checkpoint-dir', overlapping], rejected=True)
    require(not overlapping.exists(), 'Overlapping destinations were partially published')
    unchanged(prepared_source, prepared_before, 'Destination guard mutated prepared input')
    unchanged(original, protected, 'Checkpoint start overwrote an existing journal')
    h.passed('journal_start_preserves_existing_journal_run_and_prepared_source')

    with (original / '.writer-lock').open('rb') as held_lock:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(held_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked_output = directory / 'concurrent-writer-output'
        diagnostic = h.recover(original, locked_output, rejected=True)
        require(not locked_output.exists(), 'A second writer published while journal lock was held')
        unchanged(original, protected, 'Concurrent-writer refusal mutated journal')
    h.passed('concurrent_writer_lock_rejects_second_process', diagnostic=diagnostic['code'])

    # A valid older generation does not justify silently trusting a damaged
    # published successor. The v1 contract refuses every corrupt committed set.
    torn_later = directory / 'torn-later-generation'
    shutil.copytree(original, torn_later)
    h.recover(torn_later, directory / 'torn-later-interrupted', fault='after-generation:2')
    validate_journal(torn_later, 'adamw', 3, [1, 2])
    (generations(torn_later)[-1] / 'checkpoint.json').write_bytes(b'{')
    torn_before = tree(torn_later)
    refused_output = directory / 'torn-later-refused'
    diagnostic = h.recover(torn_later, refused_output, rejected=True)
    require(not refused_output.exists(), 'Corrupt committed successor was silently skipped')
    unchanged(torn_later, torn_before, 'Refusing torn committed successor mutated earlier checkpoint')
    h.passed('corrupt_published_successor_refused_despite_valid_older_checkpoint',
             diagnostic=diagnostic['code'])

    # The explicit backend is checked before any attempt to open absent input.
    error = h.command(['text', 'recover', directory / 'missing-journal',
                       directory / 'unavailable-device-output', '--device', 'cuda:999999'],
                      rejected=True, codes=['NR-DEVICE-002', 'NR-DEVICE-003'])
    require(not (directory / 'unavailable-device-output').exists(), 'Invalid device published output')
    h.passed('explicit_unavailable_device_rejected_before_input_read', diagnostic=error['code'])

    # Epoch zero is deterministic initialization from the immutable inputs. If
    # no generation was published, no update is committed and all epochs rerun.
    prepared, journal, discarded = directory / 'empty-prepared', directory / 'empty-journal', directory / 'empty-run'
    h.prepare(project, prepared, 'adamw', 3)
    h.command(['text', 'train', prepared, discarded, '--device', 'cpu',
               '--checkpoint-dir', journal], fault='before-generation:1')
    require(not generations(journal) and not discarded.exists(), 'First-boundary fault committed state')
    empty_input_before = tree(journal / 'input')
    empty_plan_before = digest(journal / 'plan.json')
    empty_output = directory / 'empty-recovery'
    result = h.recover(journal, empty_output)
    require(result['recovered_epochs_this_run'] == 0, 'Empty journal invented a committed epoch')
    proof = compare_run(empty_output, reference, 'adamw', 3)
    unchanged(journal / 'input', empty_input_before, 'Epoch-zero recovery changed immutable input')
    require(digest(journal / 'plan.json') == empty_plan_before, 'Epoch-zero recovery changed plan')
    h.passed('before_first_commit_restarts_deterministic_epoch_zero', recovered=proof)

    journal, discarded = directory / 'after-state-journal', directory / 'after-state-run'
    h.command(['text', 'train', prepared, discarded, '--device', 'cpu',
               '--checkpoint-dir', journal], fault='after-state:2')
    require(not discarded.exists(), 'Torn generation state published final output')
    validate_journal(journal, 'adamw', 3, [1])
    durable_before = tree(generations(journal)[0])
    output = directory / 'after-state-recovered'
    result = h.recover(journal, output)
    require(result['recovered_epochs_this_run'] == 1,
            'Recovery used unpublished second-epoch state after state-copy crash')
    proof = compare_run(output, reference, 'adamw', 3)
    unchanged(generations(journal)[0], durable_before, 'Recovery lost checkpoint after state-copy crash')
    h.passed('crash_after_state_copy_before_metadata_rolls_back_to_prior_epoch', recovered=proof)
    unchanged(original, protected, 'Negative probes changed protected original journal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'target/checkpoint-chat/debug/neura.exe')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/checkpoint-journal/recovery-verifier.json')
    parser.add_argument('--keep-work', action='store_true', help='Keep disposable fixture directories for inspection')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    require(not output.exists(), 'Proof output exists; choose a new path to preserve prior evidence')
    logs = output.parent / (output.stem + '-logs')
    logs.mkdir(parents=True, exist_ok=False)
    source_hashes = source_inventory()
    report = {'schema_version': 1, 'status': 'running',
              'scope': __doc__.strip(),
              'binary': {'path': binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else binary.name,
                         'sha256': digest(binary)},
              'command_logs_directory': logs.relative_to(ROOT).as_posix() if logs.is_relative_to(ROOT) else str(logs),
              'source_sha256': source_hashes,
              'environment': {'platform': platform.platform(), 'python_version': platform.python_version()},
              'backend': 'cpu', 'cuda_status': 'not_requested',
              'oracle': {'comparison': 'Exact raw F32 safetensors payloads, native state tensor bits and optimizer step',
                         'reference': 'Same generated Neura program trained uninterrupted on the same binary and CPU backend',
                         'fixture': '13 train rows; batches 4,4,4,1; accumulation 1 and 3; SGD and AdamW'},
              'commands': [], 'assertions': []}
    (ROOT / 'target/checkpoint-chat').mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='checkpoint-verify-', dir=ROOT / 'target/checkpoint-chat'))
    try:
        project = stage / 'labels.json'
        write_json(project, fixture())
        project_before = digest(project)
        h = Harness(binary, stage, logs, report)
        held = matrix(h, project, stage)
        rejections(h, held, project, stage / 'rejections')
        require(digest(project) == project_before, 'Verifier changed original annotation input')
        require(digest(binary) == report['binary']['sha256'], 'Binary changed during verification')
        current_sources = source_inventory()
        changed_sources = sorted(path for path in set(source_hashes) | set(current_sources)
                                 if source_hashes.get(path) != current_sources.get(path))
        if changed_sources:
            report['source_changes'] = changed_sources
        require(not changed_sources,
                f'Source changed during verification: {changed_sources}; rebuild and rerun on final sources')
        report['status'] = 'passed'
    except Exception as error:
        report['status'], report['error'] = 'failed', str(error).replace(str(stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
        args.keep_work = True
        raise
    finally:
        report['assertion_count'] = len(report['assertions'])
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        if args.keep_work:
            report['retained_work'] = stage.relative_to(ROOT).as_posix()
        else:
            require(stage.resolve().is_relative_to((ROOT / 'target/checkpoint-chat').resolve())
                    and stage.name.startswith('checkpoint-verify-'),
                    'Refusing cleanup outside the dedicated verifier workspace')
            shutil.rmtree(stage)
        write_json(output, report)
        print(f"{report['status'].upper()}: {report['assertion_count']} checks; {output}", flush=True)


if __name__ == '__main__':
    main()
