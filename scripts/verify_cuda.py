"""Opt-in acceptance on a real NVIDIA/CUDA host; never falls back to CPU.

Build cargo build -p neura-cli --release --features cuda --locked, then pass
that binary. Python 3.10+ and its standard library are required. CUDA initialization
failure fails this gate. Commands, receipts, fixture sources and checkpoints
are retained beside the report, including on failure.

Resident execution is exercised through CLI training and inference. Public Rust
handle invariants and direct GPU allocation assertions have separate runtime
tests; this gate does not replace those tests or certify large-model throughput.

For the direct backing-allocation invariant, set NEURA_TEST_CUDA_ORDINAL=N and run:
cargo test -p neura-runtime --features cuda --lib tensor::tests::cuda_host_read_materializes_only_the_logical_view_storage -- --ignored --exact
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]

PROBE = '''fn loss(p: Tensor[f32,3,2], ids: Tensor[i64,3], labels: Tensor[i64,3]) -> Tensor[f32]:
    let h = embedding(p, ids)
    let a = causal_attention(h, h * 0.5, h)
    let normalized = layer_norm(a, 0.0001)
    let logits = normalized @ tensor([[0.2, -0.1, 0.3], [0.4, 0.7, -0.2]])
    return cross_entropy(logits, labels, -1) + sum(h * 0.01)
fn main() -> unit:
    let p = tensor([[0.3, -0.8], [1.2, 0.4], [-0.2, 0.7]])
    let (value,g) = value_and_grad(loss, p, tensor_i64([0,2,0]), tensor_i64([0,1,-1]))
    assert_finite(value)
    assert_finite(g)
    print("loss", item(value))
    print("gradient", g)
'''

SEQUENCE_PROBE = '''fn loss(p: Tensor[f32,4]) -> Tensor[f32]:
    let a = narrow(p, 0, 0, 3)
    let b = narrow(p, 0, 1, 3)
    return sum(concat(a, b, -1) * tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
fn main() -> unit:
    let (value,g) = value_and_grad(loss, tensor([10.0,20.0,30.0,40.0]))
    print("loss", item(value))
    print("gradient", g)
    let labels = narrow(tensor_i64([999,0,1,-1,999]), 0, 1, 3)
    assert(count_valid(labels, -1) == 2)
    let ids = narrow(labels, 0, 0, 2)
    let embedded = embedding(tensor([[1.0,2.0],[3.0,4.0]]), ids)
    assert(item(sum(embedded)) == 10.0)
    let ce = item(cross_entropy(zeros(3,2), labels, -1))
    assert(ce > 0.69314 and ce < 0.69316)
    let view = narrow(transpose(tensor_i64([[1,2,3],[4,5,6]])), 0, 1, 2)
    print("view", view)
    assert(item(reshape(narrow(tensor([99.0,5.0,99.0]), 0, 1, 1))) == 5.0)
    assert(decode_tokens(narrow(tokenize("xABz"), 0, 1, 2)) == "AB")
    let weights = narrow(transpose(tensor([[1.0,2.0,3.0],[4.0,5.0,6.0]])), 0, 1, 2)
    save_tensors("view.safetensors", weights)
    assert(item(mse(load_tensors("view.safetensors", zeros(2,2)), weights)) == 0.0)
    save_state("view.nstate", (weights, 3))
    assert(item(mse(load_state("view.nstate", (zeros(2,2), 0))[0], weights)) == 0.0)
    save_checkpoint("view.json", (weights, labels))
    let restored = load_checkpoint("view.json", (zeros(2,2), tensor_i64([0,0,0])))
    assert(item(mse(restored[0], weights)) == 0.0)
    assert(count_valid(restored[1], -1) == 2)
'''

DOCUMENTS = [
    {'split': 'train', 'text': 'abcabcabc abcabcabc abcabcabc one', 'group_id': 'train-one'},
    {'split': 'train', 'text': 'abcabcabc abcabcabc second document', 'group_id': 'train-two'},
    {'split': 'validation', 'text': 'validation abcabcabc ZZZZZZZZZZZZZZZZZZZZZZZZ'},
    {'split': 'test', 'text': 'test abcabcabc here.'},
    {'split': 'test', 'text': 'short Z!'},
    {'split': 'test', 'text': 'third bcabcabca with padding. Привет!'},
]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


class Runner:
    def __init__(self, binary, artifacts, timeout):
        self.binary = binary
        self.logs = artifacts / 'commands'
        self.logs.mkdir()
        self.timeout = timeout
        self.count = 0

    def run(self, *arguments):
        self.count += 1
        command = [str(self.binary), *map(str, arguments)]
        log = {'command': command}
        started = time.monotonic()
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    encoding='utf-8', timeout=self.timeout)
            log.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            if result.returncode:
                raise RuntimeError(f'Command {self.count} failed ({result.returncode}): {result.stderr}')
            return result
        except subprocess.TimeoutExpired as error:
            def decoded(value):
                return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value
            log.update(timeout=True, stdout=decoded(error.stdout), stderr=decoded(error.stderr))
            raise RuntimeError(f'Command {self.count} exceeded {self.timeout}s') from error
        finally:
            log['elapsed_seconds'] = time.monotonic() - started
            (self.logs / f'{self.count:03d}.json').write_text(
                json.dumps(log, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def selected_device(selected, requested):
    expected = 'cuda' if requested.startswith('cuda:') else 'cpu'
    if selected['selected'] != expected or selected.get('fallback_reason') is not None:
        raise AssertionError(f'Unexpected device selection: {selected}')
    if expected == 'cuda' and (not selected['cuda_compiled']
                              or selected['ordinal'] != int(requested.split(':')[1])):
        raise AssertionError(f'Unexpected CUDA ordinal/build: {selected}')


def execute(runner, source, device):
    result = runner.run('run', source, '--device', device, '--json')
    events = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
    if any(row.get('message_type') not in ('metric', 'execution_device') for row in events):
        raise AssertionError(f'Unexpected diagnostics: {events}')
    selections = [row['device'] for row in events if row.get('message_type') == 'execution_device']
    if len(selections) != 1:
        raise AssertionError('Explicit device selection must be reported exactly once')
    selected_device(selections[0], device)
    return result.stdout, [row for row in events if row.get('message_type') == 'metric']


def near(a, b, label, atol=1e-4, rtol=1e-4):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > atol+rtol*abs(a):
        raise AssertionError(f'{label}: left={a}, right={b}, atol={atol}, rtol={rtol}')


def lm(runner, *arguments):
    return json.loads(runner.run('lm', *arguments, '--json').stdout)


def printed_values(text, label):
    line = next(row for row in text.splitlines() if row.startswith(label + ' '))
    return ast.literal_eval(re.search(r'values=(\[[^\]]*\])', line).group(1))


def primitive_checks(runner, directory, device, report):
    outputs = []
    for requested, name in [('cpu', 'cpu'), (device, 'cuda')]:
        fixture = directory / f'primitives-{name}'
        fixture.mkdir()
        source = fixture / 'probe.nr'
        source.write_text(PROBE, encoding='utf-8')
        ordinary, _ = execute(runner, source, requested)
        source = fixture / 'sequence.nr'
        source.write_text(SEQUENCE_PROBE, encoding='utf-8')
        sequence, _ = execute(runner, source, requested)
        loss = float(sequence.splitlines()[0].split()[1])
        near(loss, 610., f'{requested} independent narrow/concat loss', atol=1e-5, rtol=1e-6)
        for index, (actual, expected) in enumerate(zip(printed_values(sequence, 'gradient'),
                                                      [1., 6., 8., 6.], strict=True)):
            near(actual, expected, f'{requested} independent overlap gradient[{index}]',
                 atol=1e-5, rtol=1e-6)
        if printed_values(sequence, 'view') != [2, 5, 3, 6]:
            raise AssertionError('Strided integer narrow view changed values')
        outputs.append(ordinary)
    losses = [float(text.splitlines()[0].split()[1]) for text in outputs]
    gradients = [printed_values(text, 'gradient') for text in outputs]
    if any(len(gradient) != 6 for gradient in gradients):
        raise AssertionError('Combined probe must return all six parameter gradients')
    near(*losses, 'combined CPU/CUDA loss')
    for index, pair in enumerate(zip(*gradients, strict=True)):
        near(*pair, f'CPU/CUDA gradient[{index}]')
    report['checks'].append({'name': 'embedding-attention-normalization-masked-CE gradients',
                             'cpu_loss': losses[0], 'cuda_loss': losses[1],
                             'atol': 1e-4, 'rtol': 1e-4})
    report['checks'].append({'name': 'narrow/concat independent AD and bounded view host-read consumers',
                             'expected_loss': 610, 'expected_gradient': [1, 6, 8, 6],
                             'boundaries': ['embedding', 'class_cross_entropy', 'count_valid',
                                            'item', 'print', 'decode_tokens', 'save_tensors',
                                            'save_state', 'JSON_checkpoint']})


def legacy_resume(runner, directory, device, report):
    losses = []
    for requested, name in [('cpu', 'cpu'), (device, 'cuda')]:
        project = directory / f'legacy-{name}'
        shutil.copytree(ROOT / 'examples/transformer_byte', project,
                        ignore=shutil.ignore_patterns('*.safetensors', 'checkpoint.neura.json'))
        source = project / 'main.nr'
        source.write_text(source.read_text(encoding='utf-8').replace('range(32)', 'range(4)'),
                          encoding='utf-8')
        resume = project / 'resume.nr'
        resume.write_text(resume.read_text(encoding='utf-8').replace('range(16)', 'range(2)'),
                          encoding='utf-8')
        execute(runner, source, requested)
        _, metrics = execute(runner, resume, requested)
        losses.append(next(row['value'] for row in metrics if row['name'] == 'probe_loss'))
        checkpoint = json.loads((project / 'checkpoint.neura.json').read_text(encoding='utf-8'))
        if checkpoint['state'][1][3] != ['i64', 6]:
            raise AssertionError('Legacy Transformer must resume to step 6')
    near(*losses, 'legacy resumed Transformer loss', atol=0.002, rtol=0.002)
    report['checks'].append({'name': 'legacy fresh-process Transformer checkpoint resume',
                             'cpu_loss': losses[0], 'cuda_loss': losses[1]})


def reference_tokenizer(project, bpe):
    """Small independent ranked-pair implementation for this synthetic fixture."""
    expansions = [bytes([value]) for value in range(256)]
    rules = {}
    if bpe:
        record = json.loads((project / 'tokenizer.json').read_text(encoding='utf-8'))
        contract = record['tokenizer']
        if contract['format'] != 'neura.byte_bpe' or contract['version'] != 1:
            raise AssertionError('Unexpected tokenizer contract')
        for rank, merge in enumerate(contract['merges']):
            token = 256 + rank
            pair = merge['left'], merge['right']
            if any(part >= token for part in pair) or pair in rules:
                raise AssertionError('Invalid BPE merge dependency')
            rules[pair] = rank
            expansions.append(expansions[pair[0]] + expansions[pair[1]])
        train = [row['text'].encode('utf-8') for row in DOCUMENTS if row['split'] == 'train']
        if len(expansions) <= 256 or any(not any(token in doc for doc in train)
                                         for token in expansions[256:]):
            raise AssertionError('BPE must learn nonempty merges from training documents only')
        if record['training_sample_documents'] != len(train):
            raise AssertionError('BPE training provenance has the wrong document count')

    def encode(text):
        ids = list(text.replace('\r\n', '\n').strip().encode('utf-8'))
        while True:
            candidates = [(rules[pair], index) for index, pair in enumerate(zip(ids, ids[1:]))
                          if pair in rules]
            if not candidates:
                return ids
            rank, index = min(candidates)
            ids[index:index+2] = [256 + rank]
    return encode, expansions


def training_receipt(receipt, device, step, resumed_from):
    selected_device(receipt['device'], device)
    if (receipt['step'] != step or receipt['resumed_from_step'] != resumed_from
            or receipt['updates_executed'] != step-resumed_from
            or not receipt['resident_training']
            or receipt['checkpoint_loads_in_update_loop'] != 0
            or receipt['training_program_preparations'] != 1):
        raise AssertionError(f'Resident training/resume contract violated: {receipt}')


def evaluation_receipt(receipt, device, expected_tokens, expected_windows, batch, vocab):
    selected_device(receipt['device'], device)
    if (receipt['tokens'] != expected_tokens or receipt['windows'] != expected_windows
            or not receipt['padding_excluded'] or not receipt['document_boundaries_preserved']
            or not receipt['weights_only_load'] or receipt['batch_size'] != batch
            or receipt['vocab_size'] != vocab):
        raise AssertionError(f'Batched token-weighted evaluation contract violated: {receipt}')
    stats = receipt['inference']
    if (stats['batch_calls'] != math.ceil(expected_windows/batch)
            or stats['exported_logit_elements'] != expected_windows*4*vocab):
        raise AssertionError(f'Evaluation did not use the expected resident batches: {stats}')


def lm_checks(runner, directory, device, report, bpe):
    mode = 'bpe' if bpe else 'byte'
    corpus = directory / f'{mode}-documents.jsonl'
    corpus.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in DOCUMENTS) + '\n',
                      encoding='utf-8')
    project = directory / f'{mode}-project'
    extra = ['--vocab', 260] if bpe else []
    lm(runner, 'new', project, '--corpus', corpus, '--width', 4, '--context', 4,
       '--heads', 2, '--blocks', 2, '--accumulate', 2, *extra)
    encode, expansions = reference_tokenizer(project, bpe)
    vocab = len(expansions)
    lengths = [len(encode(row['text']))-1 for row in DOCUMENTS if row['split'] == 'test']
    tokens, windows = sum(lengths), sum(math.ceil(length/4) for length in lengths)
    if windows < 4 or not any(length % 4 for length in lengths):
        raise AssertionError('Fixture must exercise multiple documents, batches and padding')
    final_losses = []
    for requested, name in [('cpu', 'cpu'), (device, 'cuda')]:
        trained = directory / f'{mode}-{name}'
        receipt = lm(runner, 'train', project, trained, '--steps', 2, '--device', requested)
        training_receipt(receipt, requested, 2, 0)
        resumed = directory / f'{mode}-{name}-resumed'
        receipt = lm(runner, 'resume', trained, resumed, '--steps', 1)
        training_receipt(receipt, requested, 3, 2)
        continuous = directory / f'{mode}-{name}-continuous'
        receipt = lm(runner, 'train', project, continuous, '--steps', 3, '--device', requested)
        training_receipt(receipt, requested, 3, 0)
        row = lm(runner, 'evaluate', resumed, '--split', 'test', '--batch-size', 1)
        batch = lm(runner, 'evaluate', resumed, '--split', 'test', '--batch-size', 4)
        full = lm(runner, 'evaluate', continuous, '--split', 'test', '--batch-size', 4)
        for evaluated, size in [(row, 1), (batch, 4), (full, 4)]:
            evaluation_receipt(evaluated, requested, tokens, windows, size, vocab)
        near(row['mean_token_nll'], batch['mean_token_nll'], f'{mode}/{name} rows vs batches',
             atol=1e-5, rtol=1e-5)
        near(full['mean_token_nll'], batch['mean_token_nll'], f'{mode}/{name} continuous vs resumed',
             atol=1e-5, rtol=1e-5)
        final_losses.append(batch['mean_token_nll'])
        outputs = []
        for cache in ['off', 'on']:
            generated = lm(runner, 'generate', resumed, '--prompt', 'AZ', '--tokens', 7,
                           '--temperature', 0, '--seed', 42, '--cache', cache)
            selected_device(generated['device'], requested)
            ids = generated['generated_tokens']
            if (generated['generated_token_count'] != 7 or len(ids) != 7
                    or any(not 0 <= token < vocab for token in ids)
                    or generated['cache_enabled'] != (cache == 'on')
                    or not generated['weights_only_load']):
                raise AssertionError(f'Generation contract violated: {generated}')
            decoded = b''.join(expansions[token] for token in ids)
            if list(decoded) != generated['generated_bytes'] or len(decoded) != generated['generated_byte_count']:
                raise AssertionError('Generated tokens do not independently decode to the reported bytes')
            stats = generated['inference']
            calls = stats['prefill_calls'] + stats['cached_steps'] + stats['uncached_calls']
            if calls + stats['reused_logits'] != 7 or stats['exported_logit_elements'] != calls*vocab:
                raise AssertionError('Generation must export only final-position logits')
            if cache == 'on':
                if stats['cached_steps'] < 1 or stats['cache_rebuilds'] < 1 or stats['uncached_calls']:
                    raise AssertionError('Fixture did not exercise KV extension and sliding-window rebuild')
            elif stats['uncached_calls'] != 7 or stats['cached_steps'] or stats['prefill_calls']:
                raise AssertionError('Cache-off generation unexpectedly used KV state')
            outputs.append(generated)
        if outputs[0]['generated_tokens'] != outputs[1]['generated_tokens']:
            raise AssertionError(f'{mode}/{name} cached and full-prefix greedy generation disagree')
        report['checks'].append({
            'name': f'{mode}/{name} resident training, split resume, weights-only batch/KV inference',
            'vocab_size': vocab, 'test_tokens': tokens, 'test_windows': windows,
            'mean_token_nll': batch['mean_token_nll'], 'batch_inference': batch['inference'],
            'cached_inference': outputs[1]['inference'], 'generated_tokens': outputs[1]['generated_tokens'],
            'training_program_preparations': 1, 'checkpoint_loads_in_update_loop': 0,
            'counter_source': 'CLI receipts; command stdout/stderr retained'})
    near(*final_losses, f'{mode} CPU/CUDA held-out NLL', atol=0.002, rtol=0.002)
    report['checks'].append({'name': f'{mode} CPU/CUDA token-weighted NLL parity',
                             'cpu_nll': final_losses[0], 'cuda_nll': final_losses[1],
                             'atol': 0.002, 'rtol': 0.002})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=ROOT/'target/cuda-validation.json')
    parser.add_argument('--timeout', type=float, default=300, help='Timeout for each CLI command, in seconds')
    args = parser.parse_args()
    if not re.fullmatch(r'cuda:[0-9]+', args.device):
        parser.error('--device must explicitly select cuda:N')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'device': args.device, 'platform': platform.platform(),
              'binary': str(args.binary), 'checks': [], 'script_sha256': digest(Path(__file__)),
              'scope': 'small deterministic fixtures; resident API via CLI; no throughput certification'}
    report['complementary_gpu_test_not_run_by_script'] = {
        'environment': {'NEURA_TEST_CUDA_ORDINAL': args.device.split(':')[1]},
        'command': ['cargo', 'test', '-p', 'neura-runtime', '--features', 'cuda', '--lib',
                    'tensor::tests::cuda_host_read_materializes_only_the_logical_view_storage',
                    '--', '--ignored', '--exact']}
    directory = Path(tempfile.mkdtemp(prefix=args.output.stem+'-artifacts-', dir=args.output.parent))
    report['artifacts'] = str(directory)
    runner = None
    try:
        binary = args.binary.resolve(strict=True)
        report['binary'] = str(binary)
        report['binary_sha256'] = digest(binary)
        runner = Runner(binary, directory, args.timeout)
        if shutil.which('nvidia-smi'):
            query = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                    '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
            report['nvidia_smi'] = {'returncode': query.returncode, 'stdout': query.stdout.strip(),
                                    'stderr': query.stderr.strip()}
        primitive_checks(runner, directory, args.device, report)
        legacy_resume(runner, directory, args.device, report)
        lm_checks(runner, directory, args.device, report, bpe=False)
        lm_checks(runner, directory, args.device, report, bpe=True)
        if digest(binary) != report['binary_sha256']:
            raise AssertionError('Binary changed during acceptance; rebuild and rerun')
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
    report['commands'] = runner.count if runner else 0
    manifest = [{'path': str(path.relative_to(directory)), 'bytes': path.stat().st_size,
                 'sha256': digest(path)} for path in sorted(directory.rglob('*')) if path.is_file()]
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n',
                                           encoding='utf-8')
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks': len(report['checks']),
                      'report': str(args.output), 'artifacts': str(directory),
                      'error': report.get('error')}))
    raise SystemExit(0 if report['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
