"""Reproducible software/hardware gate for portable LM extensions.

Default --device cpu performs no GPU probe. Pass an explicit device on its
machine to exercise that backend; failures are never replaced by CPU success.
This small deterministic fixture validates contracts, not general LLM quality,
large-model memory fit, or production performance. Python 3.10+, stdlib only.
F32 cache/LoRA checks run before the separate BF16 gate. Unsupported CUDA BF16
must report NR-BF16-001 before publication; that is recorded as unsupported,
not numerical BF16 coverage. Use --require-bf16 to require actual BF16 execution.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def close(a, b, tolerance=1e-5):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > tolerance * (1+abs(b)):
        raise AssertionError(f'Numerical mismatch: {a} != {b} (tolerance {tolerance})')


class Runner:
    def __init__(self, binary, artifacts, timeout):
        self.binary, self.artifacts, self.timeout = binary, artifacts, timeout
        self.commands = []
        (artifacts / 'commands').mkdir()

    def run(self, *args, expected_rejection=None):
        command = [str(self.binary), *map(str, args), '--json']
        receipt = {'command': command}
        if expected_rejection is not None:
            receipt['expected_rejection'] = expected_rejection
        started = time.monotonic()
        try:
            output = subprocess.run(command, capture_output=True, encoding='utf-8', timeout=self.timeout)
            receipt.update(returncode=output.returncode, stdout=output.stdout, stderr=output.stderr)
            if expected_rejection is not None:
                if output.returncode == 0 or output.stdout.strip():
                    raise AssertionError(f'Expected {expected_rejection} without a success result: {command}')
                diagnostics = [json.loads(line) for line in output.stderr.splitlines() if line.strip()]
                if (len(diagnostics) != 1 or diagnostics[0].get('message_type') != 'diagnostic'
                        or diagnostics[0].get('code') != expected_rejection):
                    raise AssertionError(f'Expected exact {expected_rejection}, got: {output.stderr}')
                receipt['expected_rejection_verified'] = True
                return {'status': 'unsupported', 'diagnostic': diagnostics[0]}
            if output.returncode:
                raise RuntimeError(f'Command failed: {command}: {output.stderr}')
            return json.loads(output.stdout)
        except subprocess.TimeoutExpired as error:
            receipt['timed_out'] = True
            raise RuntimeError(f'Command exceeded {self.timeout}s: {command}') from error
        finally:
            receipt['elapsed_seconds'] = time.monotonic() - started
            self.commands.append(receipt)
            (self.artifacts / 'commands' / f'{len(self.commands):03}.json').write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    def lm(self, *args, expected_rejection=None):
        return self.run('lm', *args, expected_rejection=expected_rejection)


def checkpoint(run, step, name='checkpoint.nckpt'):
    return run / 'generations' / f'{step:010}' / name


def file_hashes(directory):
    return {path.relative_to(directory).as_posix(): digest(path)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def selected(info, requested):
    expected = requested.split(':')[0]
    if info['selected'] != expected or info.get('fallback_reason') is not None:
        raise AssertionError(f'Explicit {requested} selected {info}')
    if ':' in requested and info.get('ordinal') != int(requested.rsplit(':', 1)[1]):
        raise AssertionError(f'Device ordinal mismatch: {requested}: {info}')


def cache_acceptance(runner, run, device, name):
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    if config['heads'] != 2 or config['context'] != 8:
        raise AssertionError('Cache fixture requires two heads and context eight')
    tokenizer_path = run / 'tokenizer.json'
    merges = set()
    if tokenizer_path.exists():
        tokenizer = json.loads(tokenizer_path.read_text(encoding='utf-8'))['tokenizer']
        merges = {(m['left'], m['right']) for m in tokenizer['merges']}
    cases = []
    # A cold multi-token prefill creates a different K/V layout from extending
    # a one-token prefill. Uppercase pairs are absent from this fixture's BPE
    # training text; guard that fact rather than silently testing fewer tokens.
    for prompt in ('a', 'AZ', 'AZQ'):
        prefix = list(prompt.encode('utf-8'))
        if any(pair in merges for pair in zip(prefix, prefix[1:])):
            raise AssertionError(f'{name}: cache prompt {prompt!r} no longer has {len(prefix)} tokens')
        modes = {}
        reference = None
        for mode in ('off', 'on', 'default'):
            args = ['generate', run, '--device', device, '--prompt', prompt,
                    '--tokens', 12, '--temperature', 0]
            # The CLI supports on/off. Omitting --cache tests its real default;
            # do not pass an unsupported "auto" selector or mask its failure.
            if mode != 'default':
                args.extend(['--cache', mode])
            result = runner.lm(*args)
            selected(result['device'], device)
            if result['generated_token_count'] != 12:
                raise AssertionError(f'{name}/{prompt}/{mode}: incomplete generation')
            if reference is None:
                reference = result['generated_tokens']
            elif result['generated_tokens'] != reference:
                raise AssertionError(f'{name}/{prompt}/{mode}: this greedy cache fixture differs')
            stats = result['inference']
            enabled = mode != 'off'
            if result['cache_enabled'] != enabled:
                raise AssertionError(f'{name}/{prompt}/{mode}: wrong cache selection')
            if enabled:
                if stats['cached_steps'] != config['context'] - len(prefix) or stats['cache_rebuilds'] == 0:
                    raise AssertionError(f'{name}/{prompt}/{mode}: cold prefix/extension/window rebuild not exercised: {stats}')
            elif stats['uncached_calls'] != 12 or stats['cached_steps'] != 0:
                raise AssertionError(f'{name}/{prompt}/{mode}: uncached inference path not exercised: {stats}')
            modes[mode] = {'cache_enabled': result['cache_enabled'],
                           'inference': stats, 'device': result['device']}
        cases.append({'prompt': prompt, 'prefix_tokens': len(prefix),
                      'generated_tokens': reference, 'modes': modes})
    return cases


def workflow(runner, root, corpus, device, name, options, expected_bf16_rejection=False):
    project, full, part, resumed = (root / f'{name}-{suffix}' for suffix in ('project', 'full', 'part', 'resumed'))
    runner.lm('new', project, '--corpus', corpus, '--width', 4, '--heads', 2,
              '--blocks', 2, '--context', 8, '--accumulate', 1, *options)
    warm = runner.lm('plan', project, '--device', device)
    if warm['data_cache']['status'] != 'reused' or warm['data_cache']['tokenized_documents'] != 0:
        raise AssertionError('Warm plan repeated tokenization')
    source_before = file_hashes(project) if expected_bf16_rejection else None
    train = runner.lm('train', project, full, '--steps', 4, '--checkpoint-every', 3,
                     '--keep-last', 2, '--device', device,
                     expected_rejection='NR-BF16-001' if expected_bf16_rejection else None)
    if expected_bf16_rejection:
        if full.exists() or file_hashes(project) != source_before:
            raise AssertionError('Unsupported BF16 published a run or modified the source project')
        return None, {'name': name, 'status': 'unsupported', 'bf16_exercised': False,
                      'rejection': train, 'run_published': False, 'source_unchanged': True}
    selected(train['device'], device)
    if device.startswith('wgpu-hybrid'):
        stats = train['backend_stats']
        if any(stats[key] <= 0 for key in ('gpu_matmul_dispatches', 'host_upload_bytes', 'host_download_bytes')):
            raise AssertionError('Hybrid training must execute GPU products and report real transfers')
    runner.lm('train', project, part, '--steps', 2, '--checkpoint-every', 3, '--device', device)
    runner.lm('resume', part, resumed, '--steps', 2, '--keep-last', 2)
    if checkpoint(full, 4).read_bytes() != checkpoint(resumed, 4).read_bytes():
        raise AssertionError(f'{name}: continuation differs from continuous execution')
    one = runner.lm('evaluate', full, '--split', 'validation', '--batch-size', 1)
    batch = runner.lm('evaluate', full, '--split', 'validation', '--batch-size', 3)
    close(one['mean_token_nll'], batch['mean_token_nll'])
    cache_cases = cache_acceptance(runner, full, device, name)
    # Portable weights are explicitly opened on CPU, preserving training metadata.
    cpu = runner.lm('evaluate', full, '--split', 'validation', '--device', 'cpu')
    selected(cpu['device'], 'cpu')
    close(cpu['mean_token_nll'], one['mean_token_nll'], 0.02 if 'bf16' in name else 1e-3)
    return full, {'name': name, 'status': 'passed', 'train': train, 'evaluation': batch,
                  'cpu_evaluation': cpu, 'cache': cache_cases[0]['modes']['on']['inference'],
                  'cache_cases': cache_cases,
                  'checkpoint_sha256': digest(checkpoint(full, 4))}


def unsupported_bf16_acceptance(runner, root, device, training_rejection):
    # A real CPU-produced BF16 checkpoint exercises migration and inference
    # preflight without claiming that the unsupported GPU ran BF16 mathematics.
    project = root / 'rope-bf16-project'
    cpu_run = root / 'bf16-cpu-reference'
    cpu = runner.lm('train', project, cpu_run, '--steps', 1, '--device', 'cpu')
    selected(cpu['device'], 'cpu')
    project_before, run_before = file_hashes(project), file_hashes(cpu_run)
    rejections = {'train': training_rejection['rejection']}
    for operation in ('resume', 'recover'):
        destination = root / f'bf16-rejected-{operation}'
        args = [operation, cpu_run, destination, '--device', device]
        if operation == 'resume':
            args.extend(['--steps', 1])
        rejections[operation] = runner.lm(*args, expected_rejection='NR-BF16-001')
        if destination.exists():
            raise AssertionError(f'Unsupported BF16 {operation} published a destination')
    rejections['evaluate'] = runner.lm('evaluate', cpu_run, '--device', device,
                                        expected_rejection='NR-BF16-001')
    rejections['generate'] = runner.lm('generate', cpu_run, '--device', device,
                                        '--prompt', 'AZ', '--tokens', 2,
                                        expected_rejection='NR-BF16-001')
    if file_hashes(project) != project_before or file_hashes(cpu_run) != run_before:
        raise AssertionError('Unsupported BF16 changed the project or saved CPU run')
    return {'status': 'unsupported', 'bf16_exercised_on_requested_device': False,
            'cpu_reference': {'device': cpu['device'], 'step': cpu['step']},
            'expected_rejections': rejections, 'output_published': False, 'source_unchanged': True}


def adaptation(runner, root, base, device):
    project, full, part, resumed, merged = (root / f'adapter-{s}' for s in ('project', 'full', 'part', 'resumed', 'merged'))
    created = runner.lm('adapt', base, project, '--rank', 2, '--alpha', 4, '--device', device)
    if created['optimizer_includes_base'] or created['trainable_parameters'] >= created['frozen_parameters']:
        raise AssertionError('Adapter optimizer must exclude the frozen base')
    runner.lm('train', project, full, '--steps', 4, '--device', device, '--checkpoint-every', 3, '--keep-last', 2)
    runner.lm('train', project, part, '--steps', 2, '--device', device)
    runner.lm('resume', part, resumed, '--steps', 2)
    if checkpoint(full, 4).read_bytes() != checkpoint(resumed, 4).read_bytes():
        raise AssertionError('Adapter continuation differs from continuous execution')
    cache_cases = cache_acceptance(runner, full, device, 'adapter')
    merged_report = runner.lm('merge', full, merged, '--device', device)
    original = runner.lm('evaluate', full, '--split', 'validation')
    standalone = runner.lm('evaluate', merged, '--split', 'validation')
    close(original['mean_token_nll'], standalone['mean_token_nll'])
    runner.lm('resume', merged, root / 'merged-continued', '--steps', 1, '--device', 'cpu')
    return {'configuration': created, 'merged': merged_report, 'evaluation': original,
            'standalone_evaluation': standalone, 'cache_cases': cache_cases,
            'checkpoint_sha256': digest(checkpoint(full, 4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--timeout', default=180, type=float)
    parser.add_argument('--require-bf16', action='store_true',
                        help='Fail unless the requested device executes the numerical BF16 workflow')
    args = parser.parse_args()
    if args.device == 'auto' or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Use an explicit device and a positive finite timeout')
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error('Output report already exists; select a new path')
    artifacts = output.with_name(output.stem + '-artifacts')
    artifacts.mkdir()  # Deliberately never erase/overwrite an old experiment.
    runner = Runner(binary, artifacts, args.timeout)
    report = {'format': 'neura.lm.extensions.acceptance.v1', 'status': 'running',
              'requested_device': args.device, 'binary_sha256': digest(binary),
              'platform': platform.platform(), 'python': platform.python_version(),
              'scope': 'small deterministic workflow/rounding fixtures; not a large-LLM quality or memory benchmark',
              'cuda_initialization_attempted': args.device.startswith('cuda'),
              'cuda_exercised': False, 'artifacts': str(artifacts),
              'f32_cache_acceptance': 'not_run', 'bf16_status': 'not_run',
              'bf16_supported': None, 'bf16_exercised': None,
              'bf16_required': args.require_bf16}
    started = time.monotonic()
    code = 0
    try:
        doctor = runner.run('doctor', '--device', args.device)
        selected(doctor['device'], args.device)
        report['device'] = doctor
        report['cuda_exercised'] = args.device.startswith('cuda')
        bf16_capability = doctor['capabilities']['bf16_matmul']
        unsupported_bf16 = bf16_capability.startswith('unsupported-candle-bf16-forward-backward-broadcast:')
        if unsupported_bf16 and not args.device.startswith('cuda'):
            raise AssertionError('CPU/WGPU BF16 support unexpectedly unavailable')
        report['bf16_supported'] = not unsupported_bf16
        corpus = artifacts / 'corpus.jsonl'
        documents = [
            {'split': 'train', 'text': 'abab abab abab abab training alpha'},
            {'split': 'train', 'text': 'abab abab abab abab training beta'},
            {'split': 'validation', 'text': 'abab abab abab heldout validation'},
            {'split': 'test', 'text': 'abab abab final test independent'},
        ]
        corpus.write_text(''.join(json.dumps(d) + '\n' for d in documents), encoding='utf-8')
        cases = [('byte', []), ('bpe', ['--vocab', 268]),
                 ('rope', ['--architecture', 'rope'])]
        report['workflows'] = []
        report['f32_cache_acceptance'] = 'running'
        bases = {}
        for name, options in cases:
            base, result = workflow(runner, artifacts, corpus, args.device, name, options)
            bases[name] = base
            report['workflows'].append(result)
        report['adapter'] = adaptation(runner, artifacts, bases['rope'], args.device)
        report['f32_cache_acceptance'] = 'passed'
        report['bf16_status'] = 'running'
        _, result = workflow(runner, artifacts, corpus, args.device, 'rope-bf16',
                             ['--architecture', 'rope', '--precision', 'bf16-rounded'],
                             expected_bf16_rejection=unsupported_bf16)
        report['workflows'].append(result)
        if unsupported_bf16:
            report['bf16_rejection_acceptance'] = unsupported_bf16_acceptance(
                runner, artifacts, args.device, result)
            report['bf16_status'] = 'unsupported'
            report['bf16_exercised'] = False
            if args.require_bf16:
                raise RuntimeError('--require-bf16 requested numerical BF16 coverage, but this device/build is unsupported')
            report['status'] = 'passed_with_unsupported_bf16'
        else:
            report['bf16_status'] = 'passed'
            report['bf16_exercised'] = True
            report['status'] = 'passed'
    except Exception as error:
        if report['f32_cache_acceptance'] == 'running':
            report['f32_cache_acceptance'] = 'failed'
        if report['bf16_status'] == 'running':
            report['bf16_status'] = 'failed'
        report['status'] = 'failed'
        report['error'] = str(error)
        code = 1
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        report['command_count'] = len(runner.commands)
        report['binary_unchanged'] = digest(binary) == report['binary_sha256']
        if not report['binary_unchanged']:
            report['status'] = 'failed'
            report['error'] = 'Binary changed during validation'
            code = 1
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': report['status'], 'report': str(output),
                          'commands': report['command_count']}, ensure_ascii=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
