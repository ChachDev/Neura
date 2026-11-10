"""Check actual CLI device selection and CPU/CUDA numerical compatibility.

Standard library only; no GPU availability is inferred from a machine name.
CUDA assertions run only after a strict CUDA selection succeeds. --require-cuda
makes absence a failure. CPU-only success never claims that CUDA was exercised.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TIMING_SCOPE = 'synchronized_main_execution_excluding_device_initialization'
PARITY_ATOL, PARITY_RTOL = 3e-5, 3e-4


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def sources():
    files = {ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml'}
    files.update((ROOT / 'crates').rglob('*.rs'))
    files.update((ROOT / 'crates').rglob('Cargo.toml'))
    files.update((ROOT / 'examples/text_classification').glob('*.json'))
    files.update((ROOT / 'examples/training_state').glob('*.nr'))
    return {display(path): digest(path) for path in sorted(files)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def events(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def validate_device(info):
    require(set(info) == {'requested', 'selected', 'ordinal', 'fallback_reason', 'cuda_compiled', 'backend'}, 'Unexpected device metadata fields')
    selected = info['selected']
    require(selected in ['cpu', 'cuda'] and info['backend'] == 'candle-' + selected, 'False backend metadata')
    require(isinstance(info['cuda_compiled'], bool), 'Compiled flag is not boolean')
    if selected == 'cuda':
        require(info['cuda_compiled'] and isinstance(info['ordinal'], int) and 0 <= info['ordinal'] <= 2147483647 and info['fallback_reason'] is None, 'CUDA selection metadata inconsistent')
    else:
        require(info['ordinal'] is None, 'CPU claims a GPU ordinal')
    request = info['requested']
    if request == 'auto':
        if selected == 'cpu':
            require(isinstance(info['fallback_reason'], str) and 0 < len(info['fallback_reason'].encode('utf-8')) <= 4096, 'Automatic CPU selection has no bounded reason')
        else:
            require(info['ordinal'] == 0, 'Auto selected an undocumented ordinal')
    elif request == 'cpu':
        require(selected == 'cpu' and info['fallback_reason'] is None, 'Explicit CPU changed device')
    else:
        require(request == f"cuda:{info['ordinal']}" and selected == 'cuda', 'Strict CUDA silently fell back')


def read_weights(path):
    data = path.read_bytes()
    require(len(data) >= 10, 'Truncated safetensors output')
    size = struct.unpack('<Q', data[:8])[0]
    require(2 <= size <= 1024 * 1024 and 8 + size <= len(data), 'Invalid safetensors header')
    metadata, payload = json.loads(data[8:8 + size]), data[8 + size:]
    tensors, spans = {}, []
    for name, entry in metadata.items():
        if name == '__metadata__':
            continue
        require(entry['dtype'] == 'F32', 'Non-F32 execution output')
        count = math.prod(entry['shape'])
        start, end = entry['data_offsets']
        require(0 <= start <= end <= len(payload) and end - start == count * 4, 'Invalid safetensors offsets')
        values = list(struct.unpack(f'<{count}f', payload[start:end]))
        require(all(map(math.isfinite, values)), 'Nonfinite execution output')
        tensors[name] = {'shape': entry['shape'], 'values': values}
        spans.append((start, end))
    spans.sort()
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'Overlapping safetensors outputs')
    return tensors


def compare_tensors(left, right, atol=PARITY_ATOL, rtol=PARITY_RTOL):
    require(left.keys() == right.keys(), 'CPU/CUDA tensor inventory differs')
    maximum, normalized, count = 0., 0., 0
    for key in left:
        require(left[key]['shape'] == right[key]['shape'], f'CPU/CUDA shape differs: {key}')
        a, b = left[key]['values'], right[key]['values']
        require(len(a) == len(b), 'CPU/CUDA lengths differ')
        for x, y in zip(a, b):
            difference, limit = abs(x - y), atol + rtol * abs(x)
            require(math.isfinite(x) and math.isfinite(y) and difference <= limit, f'CPU/CUDA numerical mismatch in {key}: {x} vs {y}, limit {limit}')
            maximum, normalized = max(maximum, difference), max(normalized, difference / limit)
            count += 1
    return {'values_compared': count, 'max_abs_error': maximum, 'max_fraction_of_tolerance': normalized, 'atol': atol, 'rtol': rtol}


def state_tensors(path):
    value = read_json(path)
    require(value['format'] == 'neura-state' and value['version'] == 1, 'Unknown state encoding')
    tensors, integers = {}, {}

    def visit(node, name):
        if node['kind'] == 'tuple':
            require(node['items'], 'Empty state tuple')
            for index, child in enumerate(node['items']):
                visit(child, name + f'.{index}')
        elif node['kind'] == 'i64':
            integers[name] = node['value']
        else:
            require(node['kind'] == 'tensor', 'Unknown state node')
            encoded = node['bits']
            require(len(encoded) == math.prod(node['shape']) * 8, 'State payload length differs')
            numbers = [struct.unpack('<f', struct.pack('<I', int(encoded[i:i + 8], 16)))[0] for i in range(0, len(encoded), 8)]
            require(all(map(math.isfinite, numbers)), 'Nonfinite state value')
            tensors[name] = {'shape': node['shape'], 'values': numbers}
    visit(value['payload'], 'state')
    return tensors, integers


class Harness:
    def __init__(self, binary, directory):
        self.binary, self.directory = binary, directory
        self.commands, self.assertions = [], []

    def command(self, arguments, success=True):
        started = time.perf_counter()
        output = subprocess.run([str(self.binary), *map(str, arguments)], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=60)
        elapsed = (time.perf_counter() - started) * 1000
        require((output.returncode == 0) == success, f'Unexpected CLI result {arguments}: {output.returncode}, {output.stdout}, {output.stderr}')
        self.commands.append({'arguments':[str(arg).replace(str(self.directory), '${STAGE}') for arg in arguments], 'exit_code':output.returncode, 'full_process_wall_ms':elapsed})
        return output, elapsed

    def cli(self, arguments):
        output, _ = self.command([*arguments, '--json'])
        require(not output.stderr, f'Unexpected workflow stderr: {output.stderr}')
        return json.loads(output.stdout)

    def record(self, name, **details):
        self.assertions.append({'name':name, 'status':'passed', **details})

    def run(self, directory, source, device, expected=True, report='execution.json'):
        directory.mkdir(parents=True, exist_ok=True)
        program = directory / 'main.nr'
        program.write_text(source, encoding='utf-8', newline='\n')
        report_path = directory / report
        arguments = ['run', program, '--device', device, '--execution-report', report_path, '--json', '--max-steps', '10000000', '--max-total-elements', '2000000000', '--max-matmul-work', '100000000000']
        output, wall = self.command(arguments, expected)
        stderr = events(output.stderr)
        selection = [event for event in stderr if event['message_type'] == 'execution_device']
        if expected:
            require(len(selection) == 1 and len(stderr) == 1, 'More than one selection or hidden execution retry')
            info = selection[0]['device']; validate_device(info)
            execution = read_json(report_path)
            require(execution['device'] == info and execution['status'] == 'success' and execution['synchronized'] is True, 'Execution report differs from actual selection')
            require(execution['timing_scope'] == TIMING_SCOPE and math.isfinite(execution['elapsed_ms']) and 0 <= execution['elapsed_ms'] <= wall + 1., 'Invalid synchronized timing')
            require('peak_vram' not in execution and 'memory' not in execution, 'Unmeasured memory claim')
            return info, execution, output
        require(not report_path.exists(), 'Failed run published a success report')
        return stderr, None, output


MODEL = '''fn forward[B](p: (Tensor[f32, 3, 4], Tensor[f32, 4], Tensor[f32, 4, 2], Tensor[f32, 2]), x: Tensor[f32, B, 3]) -> Tensor[f32, B, 2]:
    return tanh(x @ p[0] + p[1]) @ p[2] + p[3]
fn loss[B](p: (Tensor[f32, 3, 4], Tensor[f32, 4], Tensor[f32, 4, 2], Tensor[f32, 2]), x: Tensor[f32, B, 3], y: Tensor[f32, B, 2]) -> Tensor[f32]:
    return cross_entropy(forward(p, x), y)
'''
DATA = '''    let x = tensor([[1.0, -0.5, 0.25], [0.5, 1.0, -0.25], [-1.0, 0.75, 0.5], [0.25, -0.5, 1.0]])
    let y = tensor([[0.8, 0.2], [0.1, 0.9], [0.3, 0.7], [0.9, 0.1]])
'''
MODEL_SOURCE = MODEL + '''fn main() -> unit:
''' + DATA + '''    var p = (randn(42, 3, 4) * 0.2, zeros(4), randn(43, 4, 2) * 0.15, zeros(2))
    var state = adamw_init(p)
    let (initial, gradients) = value_and_grad(loss, p, x, y)
    for step in range(3):
        let (value, grad) = value_and_grad(loss, p, x, y)
        let (updated, moments) = adamw(p, grad, state, 0.01)
        p = updated
        state = moments
    save_tensors("values.safetensors", (initial, gradients[0], gradients[1], gradients[2], gradients[3], p[0], p[1], p[2], p[3], forward(p, x), loss(p, x, y)))
    save_state("model.nstate", (p, state))
'''
CONTINUE_SOURCE = MODEL + '''fn main() -> unit:
''' + DATA + '''    let prototype = (zeros(3, 4), zeros(4), zeros(4, 2), zeros(2))
    let (p, state) = load_state("foreign.nstate", (prototype, adamw_init(prototype)))
    let (value, gradients) = value_and_grad(loss, p, x, y)
    let (updated, moments) = adamw(p, gradients, state, 0.01)
    save_tensors("values.safetensors", updated)
    save_state("continued.nstate", (updated, moments))
'''


def verify_selection(h, cuda_request):
    cpu = h.cli(['doctor', '--device', 'cpu'])['device']; validate_device(cpu)
    automatic = h.cli(['doctor'])['device']; validate_device(automatic)
    require(cpu['selected'] == 'cpu' and automatic['requested'] == 'auto', 'Doctor selected an unexpected request')
    output, _ = h.command(['doctor', '--device', cuda_request, '--json'], success=False) if not cpu['cuda_compiled'] else (None, None)
    if output is None:
        output = subprocess.run([str(h.binary), 'doctor', '--device', cuda_request, '--json'], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=60)
        h.commands.append({'arguments':['doctor', '--device', cuda_request, '--json'], 'exit_code':output.returncode})
    available = output.returncode == 0
    cuda_info = json.loads(output.stdout)['device'] if available else None
    if available:
        validate_device(cuda_info)
        require(cuda_info['selected'] == 'cuda', 'Strict CUDA doctor fell back')
    else:
        errors = events(output.stderr)
        require(len(errors) == 1 and errors[0]['code'] in ['NR-DEVICE-002', 'NR-DEVICE-003'], 'CUDA absence was not a structured availability error')
    h.record('doctor reports explicit CPU, automatic selection reason, compiled capability and strict CUDA availability', cpu=cpu, automatic=automatic, cuda_available=available, cuda=cuda_info)
    source = 'fn main() -> unit:\n    print(17)\n'
    path = h.directory / 'legacy.nr'; path.write_text(source, encoding='utf-8')
    legacy, _ = h.command(['run', path, '--json'])
    require(legacy.stdout == '17\n' and legacy.stderr == '', 'Legacy CPU streams changed')
    info, execution, explicit = h.run(h.directory/'explicit', source, 'cpu')
    require(explicit.stdout == legacy.stdout and info['selected'] == 'cpu', 'Explicit device changed program stdout')
    _, auto_report, _ = h.run(h.directory/'automatic', source, 'auto')
    require(auto_report['device']['selected'] == automatic['selected'], 'Auto execution and inspection differ')
    before = (h.directory/'explicit/execution.json').read_bytes()
    program = h.directory/'explicit/main.nr'
    program.write_text('fn main() -> unit:\n    save_state("must-not-exist.nstate", 1)\n', encoding='utf-8')
    h.command(['run', program, '--execution-report', h.directory/'explicit/execution.json', '--json'], success=False)
    require(not (program.parent/'must-not-exist.nstate').exists() and (program.parent/'execution.json').read_bytes() == before, 'Existing report rejection executed code or replaced evidence')
    h.record('legacy CPU stdout and explicit CPU/auto execution reports are synchronized and never replace an existing report', execution=execution)
    bad_device = 'cuda:2147483647' if available else cuda_request
    error_dir = h.directory/'strict-unavailable'
    stderr, _, _ = h.run(error_dir, 'fn main() -> unit:\n    save_state("must-not-exist.nstate", 1)\n', bad_device, False)
    require(len(stderr) == 1 and stderr[0]['code'] in ['NR-DEVICE-002','NR-DEVICE-003'] and not (error_dir/'must-not-exist.nstate').exists(), 'Unavailable strict CUDA executed user code or fell back')
    h.record('unavailable strict CUDA cannot execute user I/O or publish a success report')
    return available, cuda_info


def verify_no_retry(h, device):
    directory = h.directory/'no-retry'; directory.mkdir()
    (directory/'counter.nstate').write_text(json.dumps({'format':'neura-state','version':1,'payload':{'kind':'i64','value':0}}), encoding='utf-8')
    source = 'fn main() -> unit:\n    let count = load_state("counter.nstate", 0)\n    save_state("counter.nstate", count + 1)\n    let x = zeros(2, 2)\n    assert(false)\n'
    stderr, _, _ = h.run(directory, source, device, False)
    selections = [entry for entry in stderr if entry['message_type'] == 'execution_device']
    require(len(selections) == 1 and len(stderr) == 2, 'Failed execution selected or retried a second backend')
    require(selections[0]['device']['selected'] == ('cuda' if device.startswith('cuda') else 'cpu'), 'Failed execution silently fell back')
    require(read_json(directory/'counter.nstate')['payload']['value'] == 1, 'Program I/O was reexecuted after failure')
    h.record('a failed selected-device run executes its side effect exactly once with no fallback or success report', device=selections[0]['device'])


def verify_model(h, cuda_request):
    cpu, gpu = h.directory/'model-cpu', h.directory/'model-cuda'
    h.run(cpu, MODEL_SOURCE, 'cpu'); h.run(gpu, MODEL_SOURCE, cuda_request)
    numerical = compare_tensors(read_weights(cpu/'values.safetensors'), read_weights(gpu/'values.safetensors'))
    left, left_int = state_tensors(cpu/'model.nstate'); right, right_int = state_tensors(gpu/'model.nstate')
    state_error = compare_tensors(left, right)
    require(left_int == right_int and list(left_int.values()) == [3], 'CPU/GPU optimizer steps differ')
    h.record('full two-layer model CPU/CUDA forward, initial gradients, AdamW updates and checkpoint moments match fixed tolerances', numerical=numerical, state=state_error)
    for origin, destination, reference_device in [(cpu, 'cpu-state-on-cuda', cuda_request), (gpu, 'cuda-state-on-cpu', 'cpu')]:
        target, reference = h.directory/destination, h.directory/(destination+'-reference')
        target.mkdir(); reference.mkdir()
        payload = (origin/'model.nstate').read_bytes()
        (target/'foreign.nstate').write_bytes(payload); (reference/'foreign.nstate').write_bytes(payload)
        other_device = 'cpu' if reference_device.startswith('cuda') else cuda_request
        h.run(target, CONTINUE_SOURCE, reference_device); h.run(reference, CONTINUE_SOURCE, other_device)
        compare_tensors(read_weights(target/'values.safetensors'), read_weights(reference/'values.safetensors'))
        a, ai = state_tensors(target/'continued.nstate'); b, bi = state_tensors(reference/'continued.nstate')
        compare_tensors(a,b); require(ai == bi and list(ai.values()) == [4], 'Cross-device resume changed step')
    h.record('CPU-written and CUDA-written optimizer state can each continue on the opposite device without format or shape changes')


def verify_text(h, cuda_request=None):
    prepared = h.directory/'text-data'
    fixture = ROOT/'examples/text_classification/labeled.json'
    target = ROOT/'examples/text_classification/unlabeled.json'
    before = {path:digest(path) for path in [fixture,target]}
    h.cli(['text','prepare',fixture,prepared,'--epochs','1','--batch','64'])
    run_cpu = h.directory/'text-cpu'; cpu = h.cli(['text','train',prepared,run_cpu,'--device','cpu'])
    require(cpu['device']['selected'] == 'cpu', 'Text CPU training selected CUDA')
    run = run_cpu
    if cuda_request:
        run = h.directory/'text-cuda'; trained = h.cli(['text','train',prepared,run,'--device',cuda_request])
        require(trained['device']['selected'] == 'cuda', 'Text CUDA training fell back')
        compare_tensors(read_weights(run_cpu/'model.safetensors'),read_weights(run/'model.safetensors'))
        a,ai=state_tensors(run_cpu/'optimizer.nstate'); b,bi=state_tensors(run/'optimizer.nstate');compare_tensors(a,b);require(ai==bi,'Text CPU/GPU steps differ')
    receipt_path=run/'run.json'; receipt_bytes=receipt_path.read_bytes();receipt=json.loads(receipt_bytes)
    run_before={path.relative_to(run).as_posix():digest(path) for path in run.rglob('*') if path.is_file()}
    require(receipt['schema_version']==5 and receipt['workflow_version']=='neura-text-v5','Wrong text receipt device contract')
    validate_device(receipt['device'])
    default=h.cli(['text','evaluate',run]);override=h.cli(['text','evaluate',run,'--device','cpu'])
    require(default['device']['selected']==receipt['device']['selected'] and default['recorded_device']==receipt['device'] and not default['device_override'],'Default inference ignored recorded actual selection')
    require(override['device']['selected']=='cpu' and override['device_override'] and override['metrics']==default['metrics'],'Explicit inference override changed fixture metrics')
    proposals=[]
    for index, flags in enumerate([[],['--device','cpu']]):
        path=h.directory/f'proposals-{index}.jsonl';result=h.cli(['text','suggest',run,target,path,*flags])
        require(result['proposed']==6 and result['recorded_device']==receipt['device'],'Suggestion device/provenance mismatch')
        proposals.append(path.read_bytes())
    require(proposals[0]==proposals[1],'CPU/CUDA override changed proposal labels or provenance')
    run_after={path.relative_to(run).as_posix():digest(path) for path in run.rglob('*') if path.is_file()}
    require(receipt_path.read_bytes()==receipt_bytes and run_after==run_before and all(digest(path)==old for path,old in before.items()),'Inference mutated a run artifact or repository fixture')
    h.record('default text training pins receipt3 actual device and evaluation/suggestions support explicit CPU override without mutating sources', recorded_device=receipt['device'], cuda_training_exercised=bool(cuda_request))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'target/debug/neura.exe')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--require-cuda',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'research/results/device-execution.json')
    args=parser.parse_args();binary=args.binary.resolve();binary_hash=digest(binary);snapshot=sources()
    require(args.device=='cuda' or args.device.startswith('cuda:'),'--device must be a strict CUDA request')
    report={'schema_version':1,'status':'failed','scope':'Actual CLI CPU/device and conditional CUDA correctness; no performance or memory claim.','binary':{'path':display(binary),'sha256':binary_hash},'test_file':{'path':'scripts/verify_device_execution.py','sha256':digest(Path(__file__))},'source_sha256':snapshot,'environment':{'platform':platform.platform(),'python_version':platform.python_version()}}
    try:
        with tempfile.TemporaryDirectory(prefix='neura-device-proof-',dir=ROOT/'target') as temporary:
            directory=Path(temporary).resolve();require(directory.parent==(ROOT/'target').resolve(),'Unexpected probe directory')
            h=Harness(binary,directory)
            available,info=verify_selection(h,args.device)
            report['cuda_exercised']=available;report['cuda_device']=info
            require(available or not args.require_cuda,'--require-cuda: strict CUDA selection is unavailable')
            verify_no_retry(h,args.device if available else 'cpu')
            if available:verify_model(h,args.device)
            verify_text(h,args.device if available else None)
            require(digest(binary)==binary_hash and sources()==snapshot,'Binary or source changed during verification')
            report.update(status='passed',assertions=h.assertions,count=len(h.assertions),commands=h.commands)
    except Exception as error:
        report['error']=str(error)
        if 'h' in locals():report.update(assertions=h.assertions,count=len(h.assertions),commands=h.commands)
    report['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if report['status']!='passed':print(report.get('error','Device verification failed'),file=sys.stderr);return 1
    print(f"{report['count']} device-execution assertions passed; CUDA exercised: {report['cuda_exercised']}; {args.output}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
