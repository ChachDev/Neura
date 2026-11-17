"""Paired fresh-process CPU/CUDA training measurements of three fixed programs.

Numerical validation precedes timing. Every measured process performs every
declared step and saves its result. Normal persistent driver caches are retained;
there is no cold-cache, prewarmed-process, memory or universal-speedup claim.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time

sys.dont_write_bytecode = True
from verify_device_execution import (ROOT, TIMING_SCOPE, Harness, compare_tensors,
                                     digest, display, read_weights, sources,
                                     validate_device)

ATOL, RTOL = 3e-4, 3e-3
LIMITS = {'max_steps':10000000, 'max_total_elements':2000000000,
          'max_matmul_work':100000000000, 'max_tensor_elements':4194304}
WORKLOADS = [
    {'name':'tiny_linear_ce_adamw','batch':32,'features':32,'classes':4,'steps':12,'optimizer':'adamw','loss':'cross_entropy','lr':0.01},
    {'name':'medium_mlp_ce_adamw','batch':128,'features':128,'hidden':128,'classes':16,'steps':20,'optimizer':'adamw','loss':'cross_entropy','lr':0.01},
    {'name':'heavier_matmul_mse_sgd','batch':256,'features':512,'classes':256,'steps':12,'optimizer':'sgd','loss':'mse','lr':0.03},
]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def source_for(config):
    batch, width, classes = config['batch'], config['features'], config['classes']
    if 'hidden' in config:
        hidden = config['hidden']
        ptype = f'(Tensor[f32, {width}, {hidden}], Tensor[f32, {hidden}], Tensor[f32, {hidden}, {classes}], Tensor[f32, {classes}])'
        forward = 'tanh(x @ p[0] + p[1]) @ p[2] + p[3]'
        initial = f'(randn(42, {width}, {hidden}) * 0.05, zeros({hidden}), randn(43, {hidden}, {classes}) * 0.05, zeros({classes}))'
    else:
        ptype = f'(Tensor[f32, {width}, {classes}], Tensor[f32, {classes}])'
        forward = 'x @ p[0] + p[1]'
        initial = f'(randn(42, {width}, {classes}) * 0.05, zeros({classes}))'
    if config['loss'] == 'cross_entropy':
        rows = ['[' + ', '.join('1.0' if column == row % classes else '0.0' for column in range(classes)) + ']' for row in range(batch)]
        targets = 'tensor([' + ', '.join(rows) + '])'
    else:
        targets = f'randn(12, {batch}, {classes}) * 0.2'
    state = '    var optimizer = adamw_init(p)\n' if config['optimizer'] == 'adamw' else ''
    if config['optimizer'] == 'adamw':
        update = f'        let (next, next_state) = adamw(p, gradients, optimizer, {config["lr"]})\n        p = next\n        optimizer = next_state\n'
    else:
        update = f'        p = sgd(p, gradients, {config["lr"]})\n'
    return f'''fn forward[B](p: {ptype}, x: Tensor[f32, B, {width}]) -> Tensor[f32, B, {classes}]:
    return {forward}
fn loss[B](p: {ptype}, x: Tensor[f32, B, {width}], y: Tensor[f32, B, {classes}]) -> Tensor[f32]:
    return {config['loss']}(forward(p, x), y)
fn main() -> unit:
    let x = randn(11, {batch}, {width}) * 0.2
    let y = {targets}
    var p = {initial}
{state}    for step in range({config['steps']}):
        let (value, gradients) = value_and_grad(loss, p, x, y)
{update}    save_tensors("weights.safetensors", p)
    print(item(loss(p, x, y)))
'''


def summary(values):
    median = statistics.median(values)
    return {'median':median,'min':min(values),'max':max(values),
            'mean':statistics.mean(values),'stdev':statistics.stdev(values) if len(values)>1 else 0.,
            'range_over_median':(max(values)-min(values))/median if median else None}


def execute(harness, directory, program, device):
    info, execution, output = harness.run(directory, program, device)
    require(info['selected'] == ('cuda' if device.startswith('cuda') else 'cpu'), 'Measured strict device silently changed')
    require(execution['limits'] == LIMITS, 'Measured execution budgets differ')
    loss = float(output.stdout.strip())
    require(math.isfinite(loss), 'Nonfinite final measured loss')
    return info, execution, loss, read_weights(directory/'weights.safetensors')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'dist/neura.exe')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--output',type=Path,default=ROOT/'research/results/training-device-benchmark.json')
    args=parser.parse_args()
    require(1<=args.repetitions<=9,'Repetitions must be 1..9')
    require(args.device=='cuda' or args.device.startswith('cuda:'),'Benchmark requires a strict CUDA request')
    binary=args.binary.resolve();binary_hash=digest(binary);snapshot=sources()
    report={'schema_version':1,'status':'failed','scope':'Three paired CPU/CUDA synthetic training workloads on one binary; not general model quality, memory or universal speedup evidence.',
            'binary':{'path':display(binary),'sha256':binary_hash},'source_sha256':snapshot,
            'test_files':{display(Path(__file__).resolve()):digest(Path(__file__)), 'scripts/verify_device_execution.py':digest(ROOT/'scripts/verify_device_execution.py')},
            'environment':{'platform':platform.platform(),'python_version':platform.python_version()},
            'protocol':{'repetitions':args.repetitions,'dtype':'f32 tensor API; CE and AdamW retain their documented f64 intermediates','pair_order':'cpu,cuda on even repetition indices; cuda,cpu on odd indices','processes':'fresh process per validation and measured execution','validation':'separate full CPU and CUDA executions before timed pairs; all tensor outputs compared','warmup':'no dedicated warmup or skipped training steps; validation executions precede measurement','cache':'normal persistent driver cache retained, not a cold-cache experiment','wall_scope':'whole child process including startup, device initialization, main, save, report and teardown','main_scope':TIMING_SCOPE,'main_contents':'data generation, parameter initialization, all training steps, final save and printed loss','memory_measurement':'not measured','numeric_atol':ATOL,'numeric_rtol':RTOL,'limits':LIMITS},
            'workloads':[]}
    started=time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='neura-training-timing-',dir=ROOT/'target') as temporary:
            root=Path(temporary).resolve();require(root.parent==(ROOT/'target').resolve(),'Unexpected timing directory')
            harness=Harness(binary,root)
            doctor=harness.cli(['doctor','--device',args.device]);validate_device(doctor['device'])
            require(doctor['device']['selected']=='cuda','CUDA is unavailable; no CPU substitute is allowed')
            report['device']=doctor['device']
            for config in WORKLOADS:
                program=source_for(config)
                item={'configuration':config,'program':program,'program_sha256':hashlib.sha256(program.encode()).hexdigest(),'validation':{},'runs':[]}
                references={}
                for device in ['cpu',args.device]:
                    name='cuda' if device.startswith('cuda') else 'cpu'
                    directory=root/config['name']/('validation-'+name)
                    info,execution,loss,tensors=execute(harness,directory,program,device)
                    references[name]=(tensors,loss)
                    item['validation'][name]={'device':info,'loss':loss,'weights_sha256':digest(directory/'weights.safetensors'),'main_ms':execution['elapsed_ms'],'full_process_wall_ms':harness.commands[-1]['full_process_wall_ms']}
                item['validation']['parity']=compare_tensors(references['cpu'][0],references['cuda'][0],ATOL,RTOL)
                require(abs(references['cpu'][1]-references['cuda'][1])<=ATOL+RTOL*abs(references['cpu'][1]),'Validation losses differ')
                for repetition in range(args.repetitions):
                    order=['cpu',args.device] if repetition%2==0 else [args.device,'cpu']
                    for position,device in enumerate(order):
                        require(time.perf_counter()-started<300,'Benchmark exceeded the predeclared five-minute execution window')
                        name='cuda' if device.startswith('cuda') else 'cpu'
                        directory=root/config['name']/f'repeat-{repetition}-{name}'
                        # Harness starts the process timer immediately around subprocess.run.
                        before=len(harness.commands)
                        info,execution,loss,tensors=execute(harness,directory,program,device)
                        require(len(harness.commands)==before+1,'Unexpected extra measured process')
                        command=harness.commands[-1]
                        parity=compare_tensors(references[name][0],tensors,ATOL,RTOL)
                        require(abs(loss-references[name][1])<=ATOL+RTOL*abs(references[name][1]),'Measured run differs from its validation')
                        item['runs'].append({'repetition':repetition,'pair_position':position,'device':info,'full_process_wall_ms':command['full_process_wall_ms'],'synchronized_main_ms':execution['elapsed_ms'],'final_loss':loss,'weights_sha256':digest(directory/'weights.safetensors'),'execution_report':execution,'validation_parity':parity})
                item['summary']={}
                for name in ['cpu','cuda']:
                    runs=[run for run in item['runs'] if run['device']['selected']==name]
                    item['summary'][name]={'full_process_wall_ms':summary([run['full_process_wall_ms'] for run in runs]),'synchronized_main_ms':summary([run['synchronized_main_ms'] for run in runs])}
                item['cpu_over_cuda_median_ratio']={scope:item['summary']['cpu'][scope]['median']/item['summary']['cuda'][scope]['median'] for scope in ['full_process_wall_ms','synchronized_main_ms']}
                report['workloads'].append(item)
            require(digest(binary)==binary_hash and sources()==snapshot,'Binary or source changed during benchmark')
            report['commands']=harness.commands
            report['status']='passed'
    except Exception as error:
        report['error']=str(error)
    report['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    report['total_wall_seconds']=time.perf_counter()-started
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if report['status']!='passed':print(report.get('error','Benchmark failed'),file=sys.stderr);return 1
    print(f"Three training workloads measured in {report['total_wall_seconds']:.2f}s; {args.output}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
