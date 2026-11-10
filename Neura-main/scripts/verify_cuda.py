"""Opt-in numerical acceptance on a real NVIDIA/CUDA host; never falls back to CPU.

Build `cargo build -p neura-cli --release --features cuda --locked`, then pass
that binary. This script uses only the Python standard library. A failure to
initialize CUDA is a failed gate, not a skipped/passed GPU test.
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


def execute(binary, source, device):
    result = subprocess.run([str(binary), 'run', str(source), '--device', device, '--json'],
                            capture_output=True, text=True, encoding='utf-8', timeout=120)
    if result.returncode:
        raise RuntimeError(f'{device} failed ({result.returncode}): {result.stderr}')
    events = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
    if any(row.get('message_type') not in ('metric', 'execution_device') for row in events):
        raise AssertionError(f'Unexpected diagnostics: {events}')
    selections = [row['device'] for row in events if row.get('message_type') == 'execution_device']
    if len(selections) != 1:
        raise AssertionError('Explicit device selection must be reported exactly once')
    selected = selections[0]
    expected = 'cuda' if device.startswith('cuda:') else 'cpu'
    if selected['selected'] != expected or selected.get('fallback_reason') is not None:
        raise AssertionError(f'Unexpected device selection: {selected}')
    if expected == 'cuda' and selected['ordinal'] != int(device.split(':')[1]):
        raise AssertionError(f'Unexpected CUDA ordinal: {selected}')
    metrics = [row for row in events if row.get('message_type') == 'metric']
    return result.stdout, metrics


def near(a, b, label, atol=1e-4, rtol=1e-4):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > atol+rtol*abs(a):
        raise AssertionError(f'{label}: CPU={a}, CUDA={b}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=ROOT/'target/cuda-validation.json')
    args = parser.parse_args()
    if not re.fullmatch(r'cuda:[0-9]+', args.device):
        parser.error('--device must explicitly select cuda:N')
    report = {'status': 'running', 'device': args.device, 'platform': platform.platform(),
              'binary': str(args.binary), 'checks': []}
    try:
        binary = args.binary.resolve(strict=True)
        report['binary'] = str(binary)
        report['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        if shutil.which('nvidia-smi'):
            query = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                    '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
            report['nvidia_smi'] = query.stdout.strip()
        with tempfile.TemporaryDirectory(prefix='neura-cuda-') as folder:
            directory = Path(folder)
            probe = directory/'probe.nr'
            probe.write_text(PROBE, encoding='utf-8')
            outputs = [execute(binary, probe, device)[0] for device in ['cpu', args.device]]
            losses = [float(text.splitlines()[0].split()[1]) for text in outputs]
            gradients = [ast.literal_eval(re.search(r'values=(\[[^\]]*\])', text).group(1)) for text in outputs]
            near(*losses, 'combined loss')
            if len(gradients[0]) != 6 or len(gradients[1]) != 6:
                raise AssertionError('Probe must return all six parameter gradients')
            for index, pair in enumerate(zip(*gradients)):
                near(*pair, f'gradient[{index}]')
            report['checks'].append({'name': 'embedding-attention-normalization-matmul-masked-CE gradients',
                                     'cpu_loss': losses[0], 'cuda_loss': losses[1]})
            final_losses = []
            for device, name in [('cpu', 'cpu'), (args.device, 'cuda')]:
                project = directory/name
                shutil.copytree(ROOT/'examples/transformer_byte', project,
                                ignore=shutil.ignore_patterns('*.safetensors', 'checkpoint.neura.json'))
                main_source = project/'main.nr'
                main_source.write_text(main_source.read_text(encoding='utf-8').replace('range(32)', 'range(4)'), encoding='utf-8')
                resume = project/'resume.nr'
                resume.write_text(resume.read_text(encoding='utf-8').replace('range(16)', 'range(2)'), encoding='utf-8')
                execute(binary, main_source, device)
                _, metrics = execute(binary, resume, device)
                loss = next(row['value'] for row in metrics if row['name'] == 'probe_loss')
                final_losses.append(loss)
                checkpoint = json.loads((project/'checkpoint.neura.json').read_text(encoding='utf-8'))
                if checkpoint['state'][1][3] != ['i64', 6]:
                    raise AssertionError('Training must resume to step 6')
            near(*final_losses, 'resumed Transformer loss', atol=0.002, rtol=0.002)
            report['checks'].append({'name': 'fresh-process Transformer checkpoint resume',
                                     'cpu_loss': final_losses[0], 'cuda_loss': final_losses[1]})
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks': len(report['checks']),
                      'report': str(args.output), 'error': report.get('error')}))
    raise SystemExit(0 if report['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
