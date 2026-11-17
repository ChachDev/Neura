"""Independent f32 RoPE/LoRA CPU <-> CUDA continuation and recovery audit.

Uses one supplied CUDA-enabled binary for every command. Every case and command
gets its own receipt; an unavailable/unsupported backend is a failure, never a
silent skip. Small deterministic fixtures validate portability, not performance.
This file is an audit artifact and does not modify repository source files.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time
import traceback


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def node_digest(node):
    # Manifest nodes contain string/integer metadata and shard references.
    return hashlib.sha256(json.dumps(node, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n', encoding='utf-8')


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def selected(report, requested):
    info = report['device']
    expected = requested.split(':')[0]
    check(info['selected'] == expected and info.get('fallback_reason') is None,
          f'Explicit {requested} selected {info}')
    if ':' in requested:
        check(info.get('ordinal') == int(requested.rsplit(':', 1)[1]),
              f'Device ordinal mismatch for {requested}: {info}')
    check(info.get('backend') == f'candle-{expected}',
          f'Unexpected concrete backend for {requested}: {info}')
    if expected == 'cuda':
        check(info.get('cuda_compiled') is True,
              f'CUDA run did not report a CUDA-enabled binary: {info}')


def checkpoint_path(run, step):
    return Path(run) / 'generations' / f'{step:010}' / 'checkpoint.nckpt'


def named(node, name):
    check(node.get('kind') == 'Tuple', f'Expected named tuple for {name}')
    for pair in node['value']:
        values = pair.get('value')
        if pair.get('kind') == 'Tuple' and isinstance(values, list) and len(values) == 2:
            if values[0].get('kind') == 'Str' and values[0].get('value') == name:
                return values[1]
    raise AssertionError(f'Parameter tree does not contain {name}')


def field_names(node):
    check(node.get('kind') == 'Tuple', 'Expected tuple of named fields')
    return [p['value'][0]['value'] for p in node['value']]


def tensor_validation(state, manifest):
    """Independently verify actual shard bytes and every stored f32 value."""
    directory = manifest.with_name(f'.{manifest.name}.blobs')
    unique = set()
    leaves = elements = 0
    largest_abs = 0.0

    def walk(node):
        nonlocal leaves, elements, largest_abs
        if node.get('kind') == 'Tensor':
            tensor = node['value']
            check(tensor['dtype'] == 'f32', f'Unexpected LM dtype {tensor["dtype"]}')
            count = math.prod(tensor['shape'])
            actual_bytes = 0
            for shard in tensor['shards']:
                path = directory / f'{shard["sha256"]}.bin'
                payload = path.read_bytes()
                check(len(payload) == shard['bytes'], f'Shard size mismatch: {path}')
                check(hashlib.sha256(payload).hexdigest() == shard['sha256'],
                      f'Shard digest mismatch: {path}')
                actual_bytes += len(payload)
                if shard['sha256'] not in unique:
                    for (value,) in struct.iter_unpack('<f', payload):
                        check(math.isfinite(value), f'Nonfinite stored value: {path}')
                        largest_abs = max(largest_abs, abs(value))
                    unique.add(shard['sha256'])
            check(actual_bytes == 4 * count, f'Tensor shape/payload size mismatch: {tensor}')
            leaves += 1
            elements += count
        elif node.get('kind') == 'Tuple':
            for child in node['value']:
                walk(child)

    walk(state)
    return {'f32_leaves': leaves, 'logical_f32_elements': elements,
            'unique_verified_shards': len(unique), 'all_finite': True,
            'largest_absolute_stored_value': largest_abs}


def snapshot(run, step, adapter=False):
    run = Path(run)
    path = checkpoint_path(run, step)
    manifest = read_json(path)
    generation = read_json(path.with_name('generation.json'))
    metadata = read_json(run / 'run.json')
    config = read_json(run / 'config.json')
    check(manifest['format'] == 'neura.checkpoint.sharded' and manifest['version'] == 2,
          'Unexpected checkpoint format')
    state = manifest['state']['value']
    check(len(state) == 7, 'Unexpected LM state arity')
    scalar = {'identity': state[0]['value'], 'optimizer_step': state[2]['value'][2]['value'],
              'step': state[3]['value'], 'epoch': state[4]['value'],
              'seed': state[5]['value'], 'cursor': state[6]['value']}
    check(scalar['step'] == step == scalar['optimizer_step'] == generation['step'],
          f'Checkpoint/optimizer/generation step mismatch: {scalar}, {generation}')
    for key in ('identity', 'epoch', 'seed', 'cursor'):
        check(scalar[key] == generation[key], f'Generation/state {key} mismatch')
    check(scalar['identity'] == metadata['identity'], 'State/run identity mismatch')
    check(digest(path) == generation['checkpoint_sha256'], 'Generation checkpoint hash mismatch')
    weights_path = path.with_name('weights.nckpt')
    check(digest(weights_path) == generation['weights_sha256'], 'Generation weight hash mismatch')
    weights = read_json(weights_path)
    check(weights['state'] == state[1], 'Inference export differs from training parameters')
    result = {'run': str(run), 'generation': generation, 'run_metadata': metadata,
              'state': scalar, 'checkpoint_manifest_sha256': digest(path),
              'checkpoint_state_sha256': node_digest(manifest['state']),
              'weights_manifest_sha256': digest(weights_path),
              'checkpoint_tensors': tensor_validation(manifest['state'], path),
              'inference_tensors': tensor_validation(weights['state'], weights_path)}
    if adapter:
        base = named(state[1], 'base')
        trainable = named(state[1], 'adapter')
        base_hash = node_digest(base)
        check(base_hash == config['adapter']['base_params_sha256'], 'Frozen base differs from pin')
        moment_fields = [field_names(node) for node in state[2]['value'][:2]]
        trainable_fields = field_names(trainable)
        check(all(fields == trainable_fields for fields in moment_fields),
              'Optimizer moments contain a different tree from adapter parameters')
        check('base' not in trainable_fields, 'Optimizer unexpectedly contains frozen base')
        result['adapter'] = {'frozen_base_node_sha256': base_hash, 'matches_pin': True,
                             'trainable_top_fields': trainable_fields,
                             'moment_top_fields': moment_fields}
    return result


def provenance_fingerprints(run):
    """Source metadata/checkpoints must remain byte-identical after migration."""
    run = Path(run)
    return {p.relative_to(run).as_posix(): digest(p) for p in sorted(run.rglob('*'))
            if p.is_file() and '.neura-token-cache' not in p.name}


class Runner:
    def __init__(self, binary, directory, timeout):
        self.binary, self.directory, self.timeout = binary, directory, timeout
        self.commands = []
        self.case = 'initialization'
        self.directory.mkdir()

    def lm(self, *args, fault=None):
        return self.run('lm', *args, fault=fault)

    def run(self, *args, fault=None):
        index = len(self.commands) + 1
        command = [str(self.binary), *map(str, args), '--json']
        env = os.environ.copy()
        env.pop('NEURA_LM_TEST_FAULT', None)
        if fault is not None:
            env['NEURA_LM_TEST_FAULT'] = fault
        receipt = {'index': index, 'case': self.case, 'command': command,
                   'fault_injection': fault, 'expected_failure': fault is not None}
        started = time.monotonic()
        stdout = stderr = ''
        try:
            output = subprocess.run(command, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace',
                                    timeout=self.timeout, env=env)
            stdout, stderr = output.stdout, output.stderr
            receipt['returncode'] = output.returncode
            if fault is not None:
                check(output.returncode != 0 and 'Injected LM interruption' in stderr,
                      f'Expected injected interruption {fault}; got {output.returncode}: {stderr}')
                receipt['status'] = 'expected_interruption'
                return {'expected_interruption': True, 'fault': fault,
                        'returncode': output.returncode, 'command_index': index}
            check(output.returncode == 0,
                  f'Command #{index} failed ({output.returncode}): {stderr[-6000:]}')
            result = json.loads(stdout)
            receipt['status'] = 'passed'
            receipt['json_result'] = result
            return result
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or ''
            stderr = error.stderr or ''
            if isinstance(stdout, bytes):
                stdout = stdout.decode('utf-8', errors='replace')
            if isinstance(stderr, bytes):
                stderr = stderr.decode('utf-8', errors='replace')
            receipt['status'] = 'timeout'
            receipt['error'] = f'Exceeded {self.timeout}s'
            raise RuntimeError(f'Command #{index} exceeded {self.timeout}s') from error
        except Exception as error:
            receipt['status'] = 'failed'
            receipt['error'] = str(error)
            raise
        finally:
            receipt['elapsed_seconds'] = time.monotonic() - started
            stem = self.directory / f'{index:03}'
            Path(f'{stem}.stdout.txt').write_text(stdout, encoding='utf-8')
            Path(f'{stem}.stderr.txt').write_text(stderr, encoding='utf-8')
            receipt['stdout_path'] = f'{stem}.stdout.txt'
            receipt['stderr_path'] = f'{stem}.stderr.txt'
            write_json(f'{stem}.json', receipt)
            self.commands.append(receipt)


class Audit:
    def __init__(self, args):
        self.args = args
        self.binary = args.binary.resolve(strict=True)
        self.output = args.output.resolve()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        check(not self.output.exists(), f'Refusing to replace report: {self.output}')
        self.root = self.output.with_name(self.output.stem + '-artifacts')
        self.root.mkdir()
        self.runner = Runner(self.binary, self.root / 'commands', args.timeout)
        self.started = time.monotonic()
        self.data = {}
        self.report = {'format': 'neura.lm.portability.independent-audit.v1',
                       'status': 'running', 'binary': str(self.binary),
                       'binary_sha256': digest(self.binary), 'platform': platform.platform(),
                       'python': platform.python_version(), 'cuda_device': args.cuda_device,
                       'blocks': args.blocks, 'source_edits': False,
                       'tolerances': {'nll_atol': args.nll_atol, 'nll_rtol': args.nll_rtol},
                       'scope': 'f32 tiny deterministic workflow, real device migration and fault recovery; no BF16, performance or quality claim',
                       'unsupported_policy': 'explicit failed cases, never silent skip',
                       'artifacts': str(self.root), 'cases': []}
        self.flush()

    def flush(self):
        self.report['elapsed_seconds'] = time.monotonic() - self.started
        self.report['command_count'] = len(self.runner.commands)
        write_json(self.output, self.report)

    def case(self, name, operation):
        self.runner.case = name
        print(json.dumps({'case': name, 'status': 'running'}), flush=True)
        started = time.monotonic()
        first = len(self.runner.commands) + 1
        receipt = {'name': name}
        try:
            result = operation()
            receipt.update(status='passed', result=result)
            self.data[name] = result
        except Exception as error:
            receipt.update(status='failed', error=str(error), traceback=traceback.format_exc())
        receipt['elapsed_seconds'] = time.monotonic() - started
        receipt['command_indices'] = list(range(first, len(self.runner.commands) + 1))
        self.report['cases'].append(receipt)
        self.flush()
        print(json.dumps({'case': name, 'status': receipt['status'],
                          'error': receipt.get('error')}), flush=True)

    def require(self, name):
        check(name in self.data, f'Required case failed: {name}; see its independent receipt')
        return self.data[name]

    def evaluate(self, run):
        report = self.runner.lm('evaluate', run, '--device', 'cpu',
                                '--split', 'validation', '--batch-size', 1)
        selected(report, 'cpu')
        check(math.isfinite(report['mean_token_nll']), 'Evaluation NLL is not finite')
        return report

    def close(self, actual, expected):
        check(math.isfinite(actual) and math.isfinite(expected), 'Nonfinite NLL comparison')
        error = abs(actual - expected)
        bound = self.args.nll_atol + self.args.nll_rtol * abs(expected)
        check(error <= bound, f'NLL difference {error} exceeds {bound}: {actual} vs {expected}')
        return {'actual': actual, 'expected': expected, 'absolute_error': error, 'allowed_error': bound}

    def doctor(self, device):
        result = self.runner.run('doctor', '--device', device)
        selected(result, device)
        return result

    def setup_rope(self):
        corpus = self.root / 'corpus.jsonl'
        documents = [
            {'split': 'train', 'group_id': 'train-a', 'text': 'abab abacus alpha beta gamma training one'},
            {'split': 'train', 'group_id': 'train-b', 'text': 'Neura small deterministic independent second training document'},
            {'split': 'validation', 'group_id': 'val', 'text': 'Held out validation text alpha banana'},
            {'split': 'test', 'group_id': 'test', 'text': 'Independent final test document for portability'},
        ]
        corpus.write_text(''.join(json.dumps(d) + '\n' for d in documents), encoding='utf-8')
        project = self.root / 'rope-project'
        created = self.runner.lm('new', project, '--corpus', corpus, '--width', 4,
                                 '--heads', 2, '--blocks', self.args.blocks, '--context', 8,
                                 '--accumulate', 1, '--architecture', 'rope',
                                 '--precision', 'f32', '--seed', 42, '--lr', 0.005, '--warmup', 0)
        return {'project': str(project), 'corpus_sha256': digest(corpus), 'creation': created}

    def setup_adapter(self):
        rope = self.require('setup-rope')
        base = self.root / 'adapter-base-cpu'
        trained = self.runner.lm('train', rope['project'], base, '--device', 'cpu', '--steps', 1)
        selected(trained, 'cpu')
        base_state = snapshot(base, 1)
        project = self.root / 'adapter-project'
        created = self.runner.lm('adapt', base, project, '--rank', 2, '--alpha', 4, '--device', 'cpu')
        check(created['optimizer_includes_base'] is False, 'Frozen base is included in optimizer')
        check(created['trainable_parameters'] == 4 * self.args.blocks * 4 * 2,
              'Unexpected number of LoRA parameters')
        return {'project': str(project), 'base': base_state, 'creation': created}

    def control(self, model, label, device):
        project = self.require(f'setup-{model}')['project']
        run = self.root / f'control-{model}-{label}'
        trained = self.runner.lm('train', project, run, '--device', device, '--steps', 4,
                                 '--checkpoint-every', 2, '--keep-last', 2)
        selected(trained, device)
        return {'run': str(run), 'training': trained,
                'snapshot': snapshot(run, 4, model == 'adapter'), 'cpu_evaluation': self.evaluate(run)}

    def migration(self, model, source_label, source, destination_label, destination, operation):
        project = self.require(f'setup-{model}')['project']
        prefix = f'{model}-{source_label}-to-{destination_label}-{operation}'
        source_run, output_run = (self.root / f'{prefix}-{s}' for s in ('source', 'continued'))
        interruption = None
        if operation == 'recover':
            interruption = self.runner.lm('train', project, source_run, '--device', source,
                                           '--steps', 4, '--checkpoint-every', 2, '--keep-last', 2,
                                           fault='after_update:3')
        else:
            initial = self.runner.lm('train', project, source_run, '--device', source,
                                      '--steps', 2, '--checkpoint-every', 2, '--keep-last', 2)
            selected(initial, source)
        before = snapshot(source_run, 2, model == 'adapter')
        selected({'device': before['run_metadata']['device']}, source)
        source_files = provenance_fingerprints(source_run)
        args = [operation, source_run, output_run, '--device', destination]
        if operation == 'resume':
            args.extend(['--steps', 2])
        migrated = self.runner.lm(*args)
        selected(migrated, destination)
        check(migrated['resumed_from_step'] == 2 and migrated['step'] == 4
              and migrated['updates_executed'] == 2, f'Unexpected continuation steps: {migrated}')
        check(source_files == provenance_fingerprints(source_run), 'Migration modified source run')
        copied = snapshot(output_run, 2, model == 'adapter')
        check(copied['checkpoint_manifest_sha256'] == before['checkpoint_manifest_sha256'],
              'Copied starting parameters/optimizer state differ from source checkpoint')
        final = snapshot(output_run, 4, model == 'adapter')
        parent = final['run_metadata']['parent']
        check(parent['operation'] == operation and parent['step'] == 2 and parent['device_changed'],
              f'Incorrect migration provenance: {parent}')
        check(parent['checkpoint_sha256'] == before['checkpoint_manifest_sha256'],
              'Parent provenance pins the wrong checkpoint')
        selected({'device': parent['device']}, source)
        evaluation = self.evaluate(output_run)
        selected({'device': evaluation['training_device']}, destination)
        comparisons = {}
        for label in ('cpu', 'cuda'):
            control = self.require(f'control-{model}-{label}')
            check(final['state'] == control['snapshot']['state'],
                  f'Step/optimizer/epoch/cursor/seed differs from continuous {label} control')
            comparisons[label] = self.close(evaluation['mean_token_nll'],
                                             control['cpu_evaluation']['mean_token_nll'])
        return {'source_device': source, 'destination_device': destination,
                'interruption': interruption, 'source_snapshot': before,
                'source_unchanged': True, 'copied_start_state_exact': True,
                'continuation': migrated, 'final_snapshot': final,
                'cpu_evaluation': evaluation, 'nll_vs_continuous_controls': comparisons}

    def gpu_adapter_workflow(self):
        """Run separately from BF16 so old cards still exercise LoRA/merge."""
        control = self.require('control-adapter-cuda')
        project = self.require('setup-adapter')['project']
        part, resumed, merged = (self.root / f'gpu-adapter-{s}' for s in ('part', 'resumed', 'merged'))
        first = self.runner.lm('train', project, part, '--device', self.args.cuda_device, '--steps', 2)
        selected(first, self.args.cuda_device)
        more = self.runner.lm('resume', part, resumed, '--steps', 2)
        selected(more, self.args.cuda_device)
        final = snapshot(resumed, 4, True)
        check(final['checkpoint_manifest_sha256'] == control['snapshot']['checkpoint_manifest_sha256'],
              'Same-CUDA adapter resume is not byte-identical to continuous execution')
        merged_report = self.runner.lm('merge', resumed, merged, '--device', self.args.cuda_device)
        selected(merged_report, self.args.cuda_device)
        check(merged_report['optimizer_reset'] and merged_report['standalone'], 'Invalid merge contract')
        check(not (merged / 'base.nckpt').exists(), 'Merged run still depends on adapter base')
        merged_state = snapshot(merged, 0)
        original_gpu = self.runner.lm('evaluate', resumed, '--device', self.args.cuda_device,
                                       '--split', 'validation', '--batch-size', 2)
        standalone_gpu = self.runner.lm('evaluate', merged, '--device', self.args.cuda_device,
                                         '--split', 'validation', '--batch-size', 2)
        selected(original_gpu, self.args.cuda_device)
        selected(standalone_gpu, self.args.cuda_device)
        merge_parity = self.close(original_gpu['mean_token_nll'], standalone_gpu['mean_token_nll'])
        portable = self.evaluate(merged)
        cpu_parity = self.close(portable['mean_token_nll'], standalone_gpu['mean_token_nll'])
        generated = {}
        for cache in ('on', 'off'):
            generated[cache] = self.runner.lm('generate', resumed, '--device', self.args.cuda_device,
                                               '--prompt', 'a', '--tokens', 12,
                                               '--temperature', 0, '--cache', cache)
            selected(generated[cache], self.args.cuda_device)
        check(generated['on']['generated_tokens'] == generated['off']['generated_tokens'],
              'Deterministic greedy LoRA fixture differs for cached/full GPU inference')
        check(generated['on']['inference']['cached_steps'] > 0
              and generated['on']['inference']['cache_rebuilds'] > 0,
              'Fixture did not exercise both cached steps and window rebuilds')
        merged_continued = self.root / 'gpu-merged-cpu-continued'
        continued = self.runner.lm('resume', merged, merged_continued, '--device', 'cpu', '--steps', 1)
        selected(continued, 'cpu')
        return {'same_cuda_resume_exact': True, 'resumed_snapshot': final,
                'merged': merged_report, 'merged_snapshot': merged_state,
                'gpu_merge_nll_parity': merge_parity, 'cpu_merged_nll_parity': cpu_parity,
                'cache_on': generated['on'], 'cache_off': generated['off'],
                'merged_cpu_continuation': continued,
                'merged_cpu_snapshot': snapshot(merged_continued, 1)}

    def execute(self):
        self.case('doctor-cpu', lambda: self.doctor('cpu'))
        self.case('doctor-cuda', lambda: self.doctor(self.args.cuda_device))
        self.case('setup-rope', self.setup_rope)
        self.case('setup-adapter', self.setup_adapter)
        for model in ('rope', 'adapter'):
            for label, device in (('cpu', 'cpu'), ('cuda', self.args.cuda_device)):
                self.case(f'control-{model}-{label}',
                          lambda m=model, l=label, d=device: self.control(m, l, d))
        for model in ('rope', 'adapter'):
            for sl, source, dl, destination in (
                    ('cpu', 'cpu', 'cuda', self.args.cuda_device),
                    ('cuda', self.args.cuda_device, 'cpu', 'cpu')):
                for operation in ('resume', 'recover'):
                    self.case(f'{model}-{sl}-to-{dl}-{operation}',
                              lambda m=model, s=source, sl_=sl, d=destination, dl_=dl, op=operation:
                              self.migration(m, sl_, s, dl_, d, op))
        self.case('gpu-lora-resume-merge-cache', self.gpu_adapter_workflow)
        self.report['binary_unchanged'] = digest(self.binary) == self.report['binary_sha256']
        self.report['passed_cases'] = sum(c['status'] == 'passed' for c in self.report['cases'])
        self.report['failed_cases'] = sum(c['status'] == 'failed' for c in self.report['cases'])
        self.report['status'] = ('passed' if self.report['failed_cases'] == 0
                                 and self.report['binary_unchanged'] else 'failed')
        self.flush()
        print(json.dumps({'status': self.report['status'], 'report': str(self.output),
                          'passed_cases': self.report['passed_cases'],
                          'failed_cases': self.report['failed_cases'],
                          'commands': len(self.runner.commands)}), flush=True)
        return 0 if self.report['status'] == 'passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cuda-device', default='cuda:0')
    parser.add_argument('--blocks', type=int, choices=(1, 2), default=2)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--nll-atol', type=float, default=1e-3)
    parser.add_argument('--nll-rtol', type=float, default=1e-3)
    args = parser.parse_args()
    if not args.cuda_device.startswith('cuda:') or not args.cuda_device[5:].isdigit():
        parser.error('--cuda-device must explicitly name cuda:N')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive and finite')
    if any(not math.isfinite(x) or x < 0 for x in (args.nll_atol, args.nll_rtol)):
        parser.error('NLL tolerances must be finite and nonnegative')
    try:
        return Audit(args).execute()
    except Exception as error:
        print(json.dumps({'status': 'initialization_failed', 'error': str(error)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
