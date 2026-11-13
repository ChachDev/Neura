"""Reproducible software/hardware gate for portable LM extensions.

Default --device cpu performs no GPU probe. Pass an explicit device on its
machine to exercise that backend; failures are never replaced by CPU success.
This small deterministic fixture validates contracts, not general LLM quality,
large-model memory fit, or production performance. Python 3.10+, stdlib only.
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

    def run(self, *args):
        command = [str(self.binary), *map(str, args), '--json']
        receipt = {'command': command}
        started = time.monotonic()
        try:
            output = subprocess.run(command, capture_output=True, encoding='utf-8', timeout=self.timeout)
            receipt.update(returncode=output.returncode, stdout=output.stdout, stderr=output.stderr)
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

    def lm(self, *args):
        return self.run('lm', *args)


def checkpoint(run, step, name='checkpoint.nckpt'):
    return run / 'generations' / f'{step:010}' / name


def selected(info, requested):
    expected = requested.split(':')[0]
    if info['selected'] != expected or info.get('fallback_reason') is not None:
        raise AssertionError(f'Explicit {requested} selected {info}')
    if ':' in requested and info.get('ordinal') != int(requested.rsplit(':', 1)[1]):
        raise AssertionError(f'Device ordinal mismatch: {requested}: {info}')


def workflow(runner, root, corpus, device, name, options):
    project, full, part, resumed = (root / f'{name}-{suffix}' for suffix in ('project', 'full', 'part', 'resumed'))
    runner.lm('new', project, '--corpus', corpus, '--width', 4, '--heads', 2,
              '--blocks', 2, '--context', 8, '--accumulate', 1, *options)
    warm = runner.lm('plan', project, '--device', device)
    if warm['data_cache']['status'] != 'reused' or warm['data_cache']['tokenized_documents'] != 0:
        raise AssertionError('Warm plan repeated tokenization')
    train = runner.lm('train', project, full, '--steps', 4, '--checkpoint-every', 3,
                     '--keep-last', 2, '--device', device)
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
    cached = runner.lm('generate', full, '--prompt', 'a', '--tokens', 12, '--temperature', 0, '--cache', 'on')
    uncached = runner.lm('generate', full, '--prompt', 'a', '--tokens', 12, '--temperature', 0, '--cache', 'off')
    if cached['generated_tokens'] != uncached['generated_tokens']:
        raise AssertionError(f'{name}: this greedy cache fixture differs')
    # Portable weights are explicitly opened on CPU, preserving training metadata.
    cpu = runner.lm('evaluate', full, '--split', 'validation', '--device', 'cpu')
    selected(cpu['device'], 'cpu')
    close(cpu['mean_token_nll'], one['mean_token_nll'], 0.02 if 'bf16' in name else 1e-3)
    return full, {'name': name, 'train': train, 'evaluation': batch,
                  'cpu_evaluation': cpu, 'cache': cached['inference'],
                  'checkpoint_sha256': digest(checkpoint(full, 4))}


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
    merged_report = runner.lm('merge', full, merged, '--device', device)
    original = runner.lm('evaluate', full, '--split', 'validation')
    standalone = runner.lm('evaluate', merged, '--split', 'validation')
    close(original['mean_token_nll'], standalone['mean_token_nll'])
    runner.lm('resume', merged, root / 'merged-continued', '--steps', 1, '--device', 'cpu')
    return {'configuration': created, 'merged': merged_report, 'evaluation': original,
            'standalone_evaluation': standalone, 'checkpoint_sha256': digest(checkpoint(full, 4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--timeout', default=180, type=float)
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
              'cuda_exercised': False, 'artifacts': str(artifacts)}
    started = time.monotonic()
    code = 0
    try:
        doctor = runner.run('doctor', '--device', args.device)
        selected(doctor['device'], args.device)
        report['device'] = doctor
        report['cuda_exercised'] = args.device.startswith('cuda')
        corpus = artifacts / 'corpus.jsonl'
        documents = [
            {'split': 'train', 'text': 'abab abab abab abab training alpha'},
            {'split': 'train', 'text': 'abab abab abab abab training beta'},
            {'split': 'validation', 'text': 'abab abab abab heldout validation'},
            {'split': 'test', 'text': 'abab abab final test independent'},
        ]
        corpus.write_text(''.join(json.dumps(d) + '\n' for d in documents), encoding='utf-8')
        cases = [('byte', []), ('bpe', ['--vocab', 268]),
                 ('rope', ['--architecture', 'rope']),
                 ('rope-bf16', ['--architecture', 'rope', '--precision', 'bf16-rounded'])]
        report['workflows'] = []
        bases = {}
        for name, options in cases:
            base, result = workflow(runner, artifacts, corpus, args.device, name, options)
            bases[name] = base
            report['workflows'].append(result)
        report['adapter'] = adaptation(runner, artifacts, bases['rope'], args.device)
        report['status'] = 'passed'
    except Exception as error:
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
