"""CPU custom-model epoch journal recovery, with an independent numeric oracle.

Every command runs in a fresh OS process. Faults exit 86 at actual journal
publication phases. Exact recovery compares all native state bytes and raw F32
inference tensors with uninterrupted Neura. Separately, stdlib-only dense tanh
derivatives, central finite differences and documented AdamW arithmetic check
the complete four-epoch result. A separate observation-only injected fault saves
the first real update of an incomplete epoch, then exits the process before its
commit. No CUDA, power-loss, asynchronous OS-kill or inside-epoch recovery claim.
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
import sys
import tempfile

sys.dont_write_bytecode = True
from verify_custom_trainer import (FIXTURES, accumulate, close, f32,
                                   finite_difference, flat, invoke, native_state,
                                   network, optimizer_step, read_rows)

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 4


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def tree(root):
    return {path.relative_to(root).as_posix(): digest(path)
            for path in sorted(root.rglob('*')) if path.is_file()}


def unchanged(root, before, message):
    require(tree(root) == before, message)


def source_inventory():
    paths = {ROOT / name for name in ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml',
                                     'scripts/verify_custom_trainer.py',
                                     'scripts/verify_custom_recovery.py']}
    paths.update((ROOT / 'crates').rglob('*.rs'))
    paths.update((ROOT / 'crates').rglob('Cargo.toml'))
    for directory in ['crates/neura-cli/templates', 'examples/custom-training']:
        paths.update(path for path in (ROOT / directory).rglob('*')
                     if path.is_file() and path.suffix not in ['.pyc', '.nstate', '.safetensors']
                     and '__pycache__' not in path.parts)
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths) if path.is_file()}


def weights(path):
    data = path.read_bytes()
    require(8 <= len(data) <= 64 * 1024 * 1024, 'Invalid safetensors size')
    header_size = struct.unpack('<Q', data[:8])[0]
    require(2 <= header_size <= 1024 * 1024 and header_size + 8 <= len(data), 'Invalid safetensors header')
    header, payload = json.loads(data[8:8 + header_size]), data[8 + header_size:]
    result, intervals = {}, []
    for name, leaf in header.items():
        if name == '__metadata__':
            continue
        begin, end = leaf['data_offsets']
        count = math.prod(leaf['shape'])
        require(leaf['dtype'] == 'F32' and 0 <= begin < end <= len(payload)
                and end - begin == count * 4, 'Invalid inference tensor')
        values = struct.unpack(f'<{count}f', payload[begin:end])
        require(all(map(math.isfinite, values)), 'Nonfinite inference tensor')
        result[name] = {'shape': leaf['shape'], 'bytes': payload[begin:end]}
        intervals.append((begin, end))
    cursor = 0
    for begin, end in sorted(intervals):
        require(begin == cursor, 'Overlapping or uncovered tensor payload')
        cursor = end
    require(cursor == len(payload), 'Trailing inference tensor bytes')
    return result


def validate_native(directory, epochs):
    state = native_state(directory / 'training.nstate')
    require(len(state) == 7 and len(state[0]) == 6 and len(state[2]) == 3,
            'Unexpected native trainer structure')
    require(state[0][0] == 1 and state[0][3:] == (1, 1, 0), 'Unexpected native model policy')
    require(state[3] == epochs and state[2][2] == epochs * 2, 'Wrong completed epoch/update counter')
    require(state[5:] == (4, 2), 'Wrong batch/accumulation settings')
    require(native_state(directory / 'boundary.nstate') == (epochs, epochs * 2, 9, 0),
            'Nonempty or inconsistent committed boundary')
    inference = weights(directory / 'model.safetensors')
    require(set(inference) == {f'tuple.{index}' for index in range(len(state[1]))},
            'Native/inference parameter inventory differs')
    for index, parameter in enumerate(state[1]):
        leaf = inference[f'tuple.{index}']
        raw = b''.join(struct.pack('<I', int(parameter['bits'][offset:offset + 8], 16))
                       for offset in range(0, len(parameter['bits']), 8))
        require(leaf['shape'] == parameter['shape'] and leaf['bytes'] == raw,
                'Native state parameters disagree with inference tensors')
        require(all(moment[index]['shape'] == parameter['shape'] for moment in state[2][:2]),
                'Native moment shape differs')
        require(all(value >= 0 for value in state[2][1][index]['values']), 'Negative second moment')
    receipt = read(directory / 'model-run.json')
    require(receipt['format'] == 'neura-model-run' and receipt['schema_version'] == 1,
            'Unexpected completed model-run receipt')
    require(receipt['progress']['completed_epochs'] == epochs
            and receipt['device']['selected'] == 'cpu', 'Wrong completed model-run policy')
    for name, expected in receipt['files'].items():
        require(digest(directory / name) == expected, f'Completed receipt hash mismatch: {name}')
    return state


def compare(actual, reference, epochs=EPOCHS):
    state = validate_native(actual, epochs)
    require((actual / 'training.nstate').read_bytes() == (reference / 'training.nstate').read_bytes(),
            'Recovered native parameters/moments/settings/counters differ bitwise')
    require(weights(actual / 'model.safetensors') == weights(reference / 'model.safetensors'),
            'Recovered inference tensor payload differs bitwise')
    return {'native_state_sha256': digest(actual / 'training.nstate'),
            'weights_sha256': digest(actual / 'model.safetensors'),
            'completed_epochs': state[3], 'optimizer_updates': state[2][2]}


def generations(root):
    return sorted(path for path in (root / 'generations').glob('generation-*') if path.is_dir())


def validate_journal(root, completed):
    plan = read(root / 'plan.json')
    require(plan['kind'] == 'neura-model-checkpoint-journal' and plan['schema_version'] == 1,
            'Wrong custom checkpoint journal')
    require(tree(root / 'input') == plan['input_files'], 'Pinned full input inventory differs')
    previous = None
    committed = generations(root)
    require(len(committed) == len(completed), 'Wrong number of committed generations')
    for generation, epoch in zip(committed, completed):
        metadata = read(generation / 'checkpoint.json')
        require(metadata['schema_version'] == 1 and metadata['generation'] == epoch
                and metadata['completed_epochs_this_run'] == epoch
                and metadata['pending_microbatches'] == 0, 'Wrong committed boundary metadata')
        require(metadata['plan_sha256'] == digest(root / 'plan.json')
                and metadata['previous_checkpoint_sha256'] == previous, 'Broken journal hash chain')
        require(set(metadata['files']) == {'training.nstate', 'model.safetensors', 'boundary.nstate'},
                'Unexpected native generation file inventory')
        for name, expected in metadata['files'].items():
            require(digest(generation / name) == expected, 'Generation file hash differs')
        previous = digest(generation / 'checkpoint.json')
    return {'plan_sha256': digest(root / 'plan.json'),
            'generations': [path.name for path in committed], 'latest_checkpoint_sha256': previous}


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

    def command(self, arguments, *, fault=None, rejected=False, direct=False, epoch_fault=None):
        arguments = [str(item) for item in arguments] + ['--json']
        environment = os.environ.copy()
        environment.pop('NEURA_CHECKPOINT_FAULT', None)
        environment.pop('NEURA_MODEL_EPOCH_FAULT', None)
        if fault:
            environment['NEURA_CHECKPOINT_FAULT'] = fault
        if epoch_fault:
            environment['NEURA_MODEL_EPOCH_FAULT'] = epoch_fault
        with subprocess.Popen([str(self.binary), *arguments], cwd=self.stage,
                              env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding='utf-8') as process:
            try:
                stdout, stderr = process.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
            code, pid = process.returncode, process.pid
        record = self.clean({'arguments': arguments, 'fault': fault, 'epoch_fault': epoch_fault,
                             'process_id': pid, 'exit_code': code, 'stdout': stdout, 'stderr': stderr})
        log = self.logs / f'command-{len(self.report["commands"]) + 1:03d}.json'
        write(log, record)
        self.report['commands'].append({key: value for key, value in record.items()
                                        if key not in ['stdout', 'stderr']} |
                                       {'log': log.name, 'log_sha256': digest(log)})
        if fault or epoch_fault:
            require(code == 86, f'Expected journal hard exit 86: {record}')
            return None
        if rejected:
            require(code in [1, 2] and 'diagnostic' in stderr and 'NR-INTERNAL-001' not in stderr,
                    f'Invalid input was not safely rejected: {record}')
            return stderr
        require(code == 0, f'Command failed: {record}')
        if direct:
            return stdout
        require(not stderr, f'Model command emitted unexpected stderr: {record}')
        return json.loads(stdout)

    def train(self, source, destination, journal, epochs=EPOCHS, **options):
        return self.command(['model', 'train', source, destination, '--epochs', epochs,
                             '--checkpoint-dir', journal, '--device', 'cpu'], **options)

    def recover(self, journal, destination, **options):
        return self.command(['model', 'recover', journal, destination], **options)

    def passed(self, name, **details):
        self.report['assertions'].append(self.clean({'name': name, 'status': 'passed', **details}))
        print(f'PASS cpu: {name}', flush=True)


def independent_result(h, source, name, direct):
    spec = FIXTURES[name]
    rows = read_rows(source / 'train.csv', spec['dimensions'])
    parameters = list(map(f32, spec['initial']))
    finite_difference_error = finite_difference(parameters, spec['dimensions'], rows, spec['objective'])
    moments, step = ([0.] * len(parameters), [0.] * len(parameters)), 0
    hyper = (f32(.03), .9, .999, 1e-8, 0.)
    for _ in range(EPOCHS):
        mean, count = [0.] * len(parameters), 0
        for start in range(0, len(rows), 4):
            micro = rows[start:start + 4]
            gradient = network(parameters, spec['dimensions'], micro, spec['objective'])[2]
            mean, count = accumulate(mean, count, list(map(f32, gradient)), len(micro))
            if start == 4 or start + 4 >= len(rows):
                parameters, moments, step = optimizer_step(parameters, mean, moments, step, 'adamw', hyper)
                mean, count = [0.] * len(parameters), 0
    state = native_state(direct / 'training.nstate')
    errors = {'parameters': close(flat(state[1]), parameters, f'{name} four-epoch independent parameters'),
              'first_moments': close(flat(state[2][0]), moments[0], f'{name} four-epoch first moments'),
              'second_moments': close(flat(state[2][1]), moments[1], f'{name} four-epoch second moments')}
    require(state[3] == EPOCHS and state[2][2] == step == 8, 'Independent optimizer counter differs')
    h.passed(f'{name}_four_epoch_result_vs_independent_dense_derivatives_and_adamw',
             finite_difference_max_absolute_error=finite_difference_error,
             max_absolute_errors=errors, updates=step,
             oracle='stdlib explicit float64 tanh/MSE/CE backprop; f32 gradient, accumulation and state boundaries')


def first_epoch_fault(h, case, source, reference, name):
    journal, discarded = case / 'first-update-journal', case / 'first-update-discarded'
    source_before = tree(source)
    markers_before = set(case.rglob('_model-update-observation.nstate'))
    h.train(source, discarded, journal, epoch_fault='after-update:1')
    require(not discarded.exists(), 'First incomplete epoch published final run')
    validate_journal(journal, [])
    observations = [path for path in case.rglob('_model-update-observation.nstate')
                    if path not in markers_before]
    require(len(observations) == 1, 'Missing first-epoch real-update native observation')
    parameters, optimizer = native_state(observations[0])
    prototype = native_state(journal / 'input/model-probe.nstate')
    require(optimizer[2] == 1 and parameters != prototype[1], 'First optimizer update did not actually occur')
    spec = FIXTURES[name]
    rows = read_rows(source / 'train.csv', spec['dimensions'])
    initial = flat(prototype[1])
    mean, count = [0.] * len(initial), 0
    for micro in [rows[:4], rows[4:8]]:
        gradient = network(initial, spec['dimensions'], micro, spec['objective'])[2]
        mean, count = accumulate(mean, count, list(map(f32, gradient)), len(micro))
    expected_parameters, moments, step = optimizer_step(initial, mean,
        (flat(prototype[2][0]), flat(prototype[2][1])), 0, 'adamw', (f32(.03), .9, .999, 1e-8, 0.))
    errors = {'parameters': close(flat(parameters), expected_parameters, f'{name} first incomplete epoch parameters'),
              'first_moments': close(flat(optimizer[0]), moments[0], f'{name} first incomplete epoch first moments'),
              'second_moments': close(flat(optimizer[1]), moments[1], f'{name} first incomplete epoch second moments')}
    require(step == optimizer[2] == 1, 'Independent first incomplete epoch step differs')
    pinned, plan_hash = tree(journal / 'input'), digest(journal / 'plan.json')
    recovered = case / 'first-update-recovered'
    h.recover(journal, recovered)
    proof = compare(recovered, reference)
    unchanged(source, source_before, 'First-epoch fault changed source')
    unchanged(journal / 'input', pinned, 'First-epoch recovery changed immutable input')
    require(digest(journal / 'plan.json') == plan_hash, 'First-epoch recovery changed plan')
    h.passed(f'{name}_first_epoch_real_update_exit_restarts_literal_initialization_without_generation',
             uncommitted_optimizer_step=1, native_observation_sha256=digest(observations[0]),
             independent_update_max_absolute_errors=errors, recovered=proof)


def matrix(h):
    held = None
    for name in ['regression', 'classification']:
        case = h.stage / name
        case.mkdir()
        source, direct = case / 'source', case / 'reference'
        shutil.copytree(ROOT / 'examples/custom-training' / name, source)
        if not (source / 'README.md').exists():
            (source / 'README.md').write_text('Custom-model recovery fixture.\n', encoding='utf-8')
        (source / 'nested').mkdir()
        (source / 'nested/unused.nr').write_text('fn unused() -> i64:\n    return 19\n', encoding='utf-8')
        write(source / 'extra-settings.json', {'purpose': 'full source/data/settings inventory fixture'})
        source_before = tree(source)
        shutil.copytree(source, direct)
        h.command(['run', invoke(direct, False, EPOCHS), '--device', 'cpu'], direct=True)
        independent_result(h, source, name, direct)
        journal, discarded = case / 'journal', case / 'discarded'
        h.train(source, discarded, journal, fault='after-generation:1')
        require(not discarded.exists(), 'Interrupted training published final output')
        validate_journal(journal, [1])
        first, pinned = tree(generations(journal)[0]), tree(journal / 'input')
        plan_hash = digest(journal / 'plan.json')
        detached = case / 'detached-source'
        source.rename(detached)
        h.recover(journal, case / 'second-crash', fault='before-generation:2')
        validate_journal(journal, [1])
        h.recover(journal, case / 'third-crash', fault='after-generation:2')
        validate_journal(journal, [1, 2])
        second = tree(generations(journal)[1])
        h.recover(journal, case / 'fourth-crash', fault='before-run:4')
        journal_proof = validate_journal(journal, [1, 2, 3, 4])
        final = case / 'recovered'
        h.recover(journal, final)
        proof = compare(final, direct)
        unchanged(generations(journal)[0], first, 'Recovery mutated generation one')
        unchanged(generations(journal)[1], second, 'Recovery mutated generation two')
        unchanged(journal / 'input', pinned, 'Recovery mutated pinned complete input inventory')
        unchanged(detached, source_before, 'Recovery mutated source after detachment')
        require(digest(journal / 'plan.json') == plan_hash, 'Recovery rewrote pinned plan')
        h.passed(f'{name}_four_hard_exit_process_chain_matches_uninterrupted_bits',
                 hard_exit_phases=['after-generation:1', 'before-generation:2', 'after-generation:2', 'before-run:4'],
                 source_detached=True, microbatch_rows=[4, 4, 1], accumulation_window_rows=[8, 1],
                 recovered=proof, journal=journal_proof)
        complete_before = tree(journal)
        republished = case / 'republished'
        h.recover(journal, republished)
        compare(republished, direct)
        unchanged(journal, complete_before, 'Completed recovery mutated journal or retrained')
        h.passed(f'{name}_fully_committed_recovery_has_no_additional_update')
        parent = case / 'parent-one'
        h.train(detached, parent, case / 'parent-journal', epochs=1)
        initial_parent = tree(parent)
        for total in range(2, EPOCHS + 1):
            journal_next, next_run = case / f'resume-journal-{total}', case / f'run-{total}'
            before = tree(parent)
            h.command(['model', 'resume', parent, case / f'resume-crash-{total}', '--epochs', 1,
                       '--checkpoint-dir', journal_next], fault='after-generation:1')
            h.recover(journal_next, next_run)
            receipt = read(next_run / 'model-run.json')
            require(receipt['progress']['epochs_this_run'] == 1
                    and receipt['progress']['completed_epochs'] == total
                    and receipt['progress']['parent_receipt_sha256'] == digest(parent / 'model-run.json'),
                    'Completed-run resume lost immediate parent lineage')
            unchanged(parent, before, 'Resume/recovery mutated completed parent')
            parent = next_run
        proof = compare(parent, direct)
        unchanged(case / 'parent-one', initial_parent, 'Chained resume mutated original parent')
        h.passed(f'{name}_three_completed_run_resume_segments_preserve_native_bits_and_parents',
                 segments=[1, 1, 1, 1], recovered=proof)
        mid_journal, mid_discarded = case / 'mid-update-journal', case / 'mid-update-discarded'
        h.train(detached, mid_discarded, mid_journal, fault='after-generation:1')
        durable = tree(mid_journal)
        committed = native_state(generations(mid_journal)[0] / 'training.nstate')
        require(committed[2][2] == 2, 'First epoch fixture did not commit exactly two updates')
        prior_markers = {path for path in case.rglob('_model-update-observation.nstate')}
        h.recover(mid_journal, case / 'mid-update-crashed', epoch_fault='after-update:2')
        require(not (case / 'mid-update-crashed').exists(), 'Incomplete epoch published output')
        validate_journal(mid_journal, [1])
        unchanged(mid_journal, durable, 'Incomplete epoch mutated durable state or committed a generation')
        observations = [path for path in case.rglob('_model-update-observation.nstate')
                        if path not in prior_markers]
        require(len(observations) == 1, 'Missing/ambiguous native observation of actual mid-epoch update')
        observed_parameters, observed_optimizer = native_state(observations[0])
        require(observed_optimizer[2] == 3 and observed_parameters != committed[1],
                'Observation did not prove a real first update of epoch two')
        spec = FIXTURES[name]
        rows = read_rows(detached / 'train.csv', spec['dimensions'])
        previous_parameters = flat(committed[1])
        mean, count = [0.] * len(previous_parameters), 0
        for micro in [rows[:4], rows[4:8]]:
            gradient = network(previous_parameters, spec['dimensions'], micro, spec['objective'])[2]
            mean, count = accumulate(mean, count, list(map(f32, gradient)), len(micro))
        expected_parameters, expected_moments, expected_step = optimizer_step(
            previous_parameters, mean, (flat(committed[2][0]), flat(committed[2][1])),
            committed[2][2], 'adamw', (f32(.03), .9, .999, 1e-8, 0.))
        errors = {'parameters': close(flat(observed_parameters), expected_parameters,
                                      f'{name} incomplete epoch real update'),
                  'first_moments': close(flat(observed_optimizer[0]), expected_moments[0],
                                         f'{name} incomplete epoch first moments'),
                  'second_moments': close(flat(observed_optimizer[1]), expected_moments[1],
                                          f'{name} incomplete epoch second moments')}
        require(expected_step == observed_optimizer[2] == 3, 'Independent observed optimizer step differs')
        mid_recovered = case / 'mid-update-recovered'
        h.recover(mid_journal, mid_recovered)
        proof = compare(mid_recovered, direct)
        h.passed(f'{name}_deliberate_exit_after_real_update_discards_incomplete_epoch',
                 native_observation_sha256=digest(observations[0]), committed_step=2,
                 observed_uncommitted_step=3, independent_update_max_absolute_errors=errors,
                 recovered=proof,
                 fault='Observation-only in-memory AST insertion saves (p,optimizer), asserts false, then parent exits 86; pinned sources remain unchanged')
        first_epoch_fault(h, case, detached, direct, name)
        if name == 'regression':
            held = (journal, direct, detached)
    return held


def reseal(root):
    previous = None
    for generation in generations(root):
        metadata = read(generation / 'checkpoint.json')
        metadata['plan_sha256'] = digest(root / 'plan.json')
        metadata['previous_checkpoint_sha256'] = previous
        metadata['files'] = {name: digest(generation / name) for name in metadata['files']}
        write(generation / 'checkpoint.json', metadata)
        previous = digest(generation / 'checkpoint.json')


def negatives(h, held):
    original, reference, source = held
    original_before = tree(original)
    case = h.stage / 'negative'
    case.mkdir()

    def rejected(name, mutation):
        copied, destination = case / name, case / f'{name}-output'
        shutil.copytree(original, copied)
        mutation(copied)
        before = tree(copied)
        diagnostic = h.recover(copied, destination, rejected=True)
        require(not destination.exists(), f'{name} rejection published final output')
        unchanged(copied, before, f'{name} rejection mutated journal')
        h.passed(f'{name}_rejected_without_mutation', diagnostic=diagnostic)

    def plan_field(root, field, value):
        plan = read(root / 'plan.json')
        plan[field] = value
        write(root / 'plan.json', plan)
        reseal(root)

    for field, value in [('schema_version', 999), ('kind', 'unknown'), ('unexpected', True),
                         ('boundary', 'partial-update'), ('data_order', 'shuffle'),
                         ('rng', 'unrecorded-rng'), ('budget_policy', 'reset-unbounded'),
                         ('runtime_binary_sha256', '0' * 64), ('device_sha256', '0' * 64)]:
        rejected(f'plan-{field}', lambda root, field=field, value=value: plan_field(root, field, value))
    for name in ['main.nr', 'model.nr', 'train.csv', 'validation.csv', 'nested/unused.nr', 'extra-settings.json', 'README.md']:
        rejected('inventory-' + name.replace('/', '-').replace('.', '-'),
                 lambda root, name=name: (root / 'input' / name).write_bytes((root / 'input' / name).read_bytes() + b'\n '))
    rejected('unused-source-added', lambda root: (root / 'input/unused-extra.nr').write_text(
        'fn unused_extra() -> i64:\n    return 2\n', encoding='utf-8'))

    def changed_contract(root):
        path = root / 'input/model.nr'
        text = path.read_text(encoding='utf-8')
        changed = text.replace('(1, 2001, 1, 1, 1, 0)', '(1, 2001, 2, 1, 1, 0)')
        require(changed != text, 'Regression model declared contract fixture changed')
        path.write_text(changed, encoding='utf-8', newline='\n')
        plan = read(root / 'plan.json')
        plan['input_files']['model.nr'] = digest(path)
        plan['source_files']['model.nr'] = digest(path)
        write(root / 'plan.json', plan)
        reseal(root)
    rejected('coherently-rehashed-model-revision', changed_contract)

    def omit_source(root):
        path = root / 'plan.json'
        plan = read(path)
        del plan['source_files']['nested/unused.nr']
        write(path, plan)
        reseal(root)
    rejected('coherently-rehashed-source-map-omission', omit_source)

    for name in ['checkpoint.json', 'training.nstate', 'model.safetensors', 'boundary.nstate']:
        rejected('torn-' + name.replace('.', '-'),
                 lambda root, name=name: (generations(root)[-1] / name).write_bytes(b'{torn'))
    for field, value in [('schema_version', 999), ('unexpected', True), ('pending_microbatches', 1),
                         ('completed_updates', 999), ('completed_train_rows_this_run', 35),
                         ('previous_checkpoint_sha256', '0' * 64)]:
        def metadata_change(root, field=field, value=value):
            path = generations(root)[-1] / 'checkpoint.json'
            value_json = read(path)
            value_json[field] = value
            write(path, value_json)
        rejected(f'checkpoint-{field}', metadata_change)

    for mutation in ['version', 'extra-field', 'shape', 'step', 'epoch', 'metadata', 'weight-disagreement', 'nan', 'negative-v']:
        def state_change(root, mutation=mutation):
            path = generations(root)[-1] / 'training.nstate'
            wire = read(path)
            items = wire['payload']['items']
            if mutation == 'version':
                wire['version'] = 999
            elif mutation == 'extra-field':
                wire['unexpected'] = True
            elif mutation == 'shape':
                items[1]['items'][0]['shape'] = [97]
            elif mutation == 'step':
                items[2]['items'][2]['value'] = 999
            elif mutation == 'epoch':
                items[3]['value'] = 999
            elif mutation == 'metadata':
                items[0]['items'][2]['value'] = 999
            elif mutation in ['weight-disagreement', 'nan']:
                leaf = items[1]['items'][0]
                first = '7fc00000' if mutation == 'nan' else f'{int(leaf["bits"][:8], 16) ^ 1:08x}'
                leaf['bits'] = first + leaf['bits'][8:]
            elif mutation == 'negative-v':
                leaf = items[2]['items'][1]['items'][0]
                leaf['bits'] = 'bf800000' + leaf['bits'][8:]
            write(path, wire)
            reseal(root)
        rejected(f'rehashed-state-{mutation}', state_change)

    def boundary_change(root):
        path = generations(root)[-1] / 'boundary.nstate'
        wire = read(path)
        wire['payload']['items'][3]['value'] = 1
        write(path, wire)
        reseal(root)
    rejected('rehashed-boundary-nonempty-accumulator', boundary_change)
    rejected('generation-gap', lambda root: generations(root)[0].rename(
        root / 'generations/.neura-text-hidden-first'))
    rejected('unexpected-generation-file', lambda root: (generations(root)[-1] / 'unexpected.txt').write_bytes(
        b'unrecorded payload'))

    existing = case / 'existing'
    existing.mkdir()
    (existing / 'sentinel').write_bytes(b'keep')
    existing_before = tree(existing)
    h.recover(original, existing, rejected=True)
    unchanged(existing, existing_before, 'Recovery overwrote existing destination')
    nested = original / 'forbidden-nested-output'
    h.recover(original, nested, rejected=True)
    require(not nested.exists(), 'Recovery published inside protected journal')
    for epochs in [0, -1, 10001]:
        output, journal = case / f'invalid-{epochs}', case / f'invalid-{epochs}-journal'
        h.train(source, output, journal, epochs=epochs, rejected=True)
        require(not output.exists() and not journal.exists(), 'Invalid epoch segment published files')
    h.passed('existing_nested_destinations_and_invalid_epoch_segments_preserved')
    for fault, expected in [('before-generation:1', []), ('after-state:2', [1])]:
        name = fault.replace(':', '-')
        journal, discarded = case / name, case / f'{name}-discarded'
        h.train(source, discarded, journal, fault=fault)
        require(not discarded.exists(), 'Interrupted training published run')
        validate_journal(journal, expected)
        pinned = tree(journal / 'input')
        plan = digest(journal / 'plan.json')
        partial = journal / 'generations/.neura-text-unpublished-custom-verifier'
        partial.mkdir()
        (partial / 'checkpoint.json').write_bytes(b'{torn')
        partial_before = tree(partial)
        final = case / f'{name}-recovered'
        h.recover(journal, final)
        proof = compare(final, reference)
        unchanged(journal / 'input', pinned, 'Epoch-zero/unpublished recovery changed input')
        unchanged(partial, partial_before, 'Recovery changed unrelated unpublished partial')
        require(digest(journal / 'plan.json') == plan, 'Recovery changed immutable plan')
        h.passed(f'{name}_restarts_from_latest_published_epoch', recovered=proof)
    unchanged(original, original_before, 'Negative probes changed protected original journal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', '--neura', dest='binary', type=Path,
                        default=ROOT / 'target/trainer-chat/debug/neura.exe')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'research/results/custom-trainer/recovery-verification.json')
    parser.add_argument('--keep-work', action='store_true')
    args = parser.parse_args()
    binary, output = args.binary.resolve(strict=True), args.output.resolve()
    require(not output.exists(), 'Proof report exists; choose a new output to preserve prior evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    logs = output.parent / (output.stem + '-logs')
    logs.mkdir(exist_ok=False)
    before = source_inventory()
    report = {'schema_version': 1, 'status': 'running', 'scope': __doc__.strip(),
              'binary': {'path': str(binary), 'sha256': digest(binary)},
              'source_sha256': before,
              'environment': {'platform': platform.platform(), 'python': platform.python_version()},
              'backend': 'cpu', 'cuda_status': 'not_requested',
              'fault_scope': 'Hard exits at journal publication phases plus deliberate exit after an independently checked real update of an incomplete epoch; no asynchronous OS-kill claim',
              'oracle': {'exact': 'Uninterrupted four-epoch Neura on same binary/backend; full native bytes and raw F32 tensors',
                         'independent': 'Python stdlib dense tanh MSE/CE derivatives, finite differences and all eight AdamW updates'},
              'command_logs_directory': str(logs), 'commands': [], 'assertions': []}
    owned_parent = ROOT / 'target/trainer-chat'
    owned_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='custom-recovery-verify-', dir=owned_parent))
    try:
        h = Harness(binary, stage, logs, report)
        held = matrix(h)
        negatives(h, held)
        require(digest(binary) == report['binary']['sha256'], 'Executable changed during verification')
        after = source_inventory()
        changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
        report['source_changes_during_verification'] = changed
        require(not changed, f'Sources changed during proof; rebuild/rerun: {changed}')
        report['status'] = 'passed'
    except Exception as error:
        report['status'], report['error'] = 'failed', str(error).replace(str(stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
        args.keep_work = True
        raise
    finally:
        report['assertion_count'] = len(report['assertions'])
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        if args.keep_work:
            report['retained_work'] = str(stage)
        else:
            require(stage.resolve().is_relative_to(owned_parent.resolve())
                    and stage.name.startswith('custom-recovery-verify-'), 'Unsafe verifier cleanup target')
            shutil.rmtree(stage)
        write(output, report)
        print(f'{report["status"].upper()}: {report["assertion_count"]} checks; {output}', flush=True)


if __name__ == '__main__':
    main()
