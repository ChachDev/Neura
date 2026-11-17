from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'Cargo.toml').is_file() and (p/'crates').is_dir())
RAW = ROOT/'target/cuda-hardening-final-20261116'
DEST = ROOT/'research/results/cuda-hardening-20261116'

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def read(name):
    return json.loads((RAW/name).read_text(encoding='utf-8'))

def main():
    validation = read('validation-summary.json')
    cpu = read('cpu-summary.json')
    lm = read('lm-extensions.json')
    strict = read('lm-extensions-require-bf16.json')
    benchmark = read('training-benchmark.json')
    assert validation['status']=='passed' and benchmark['status']=='passed'
    assert cpu['status']=='passed'
    assert lm['status']=='passed_with_unsupported_bf16' and not lm['bf16_exercised']
    assert strict['status']=='failed' and strict['bf16_status']=='unsupported'
    DEST.mkdir(exist_ok=False)
    for path in sorted(RAW.iterdir()):
        if path.is_file() and path.suffix in ('.json','.log','.py'):
            shutil.copyfile(path,DEST/path.name)
        elif path.is_dir() and path.name.endswith('-artifacts') and (path/'commands').is_dir():
            shutil.copytree(path/'commands',DEST/path.name/'commands')
    shutil.copyfile(ROOT/'target/audit-20261116/cuda_env_command.py',DEST/'cuda_env_command.py')
    shutil.copyfile(ROOT/'target/audit-20261116/bf16-gate-controlflow-syntax.json',DEST/'bf16-gate-controlflow-syntax.json')
    initial=ROOT/'target/cuda-hardening-20261116'
    historical=DEST/'initial-checks'
    historical.mkdir()
    for name in ('initial-runtime-compile-error.log','initial-validation-summary.json','cuda-clippy.log','cpu-clippy.log'):
        if (initial/name).is_file():
            shutil.copyfile(initial/name,historical/name)
    modified = subprocess.check_output(['git','diff','--name-only','--','crates','docs','scripts'],cwd=ROOT,text=True).splitlines()
    added = subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','crates','docs','scripts'],cwd=ROOT,text=True).splitlines()
    patch = subprocess.check_output(['git','diff','--','crates','docs','scripts'],cwd=ROOT,encoding='utf-8')
    for name in added:
        patch += ''.join(difflib.unified_diff([], (ROOT/name).read_text(encoding='utf-8').splitlines(keepends=True),fromfile='/dev/null',tofile='b/'+name))
    (DEST/'working-tree.patch').write_text(patch,encoding='utf-8')
    sources={name:sha(ROOT/name) for name in sorted(set(modified+added))}
    checks={item['name']:item for item in validation['checks']}
    report={
        'format':'neura.cuda.hardening.v1',
        'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'status':'remaining_audit_findings_remediated_on_available_hardware_bf16_unsupported',
        'summary_ru':'Исправлены пустые BF16 произведения, ранняя проверка реального CUDA BF16-контракта, Windows сохранение весов, временный LM cache и benchmark metadata. F32 CUDA и переносимость подтверждены. На GTX 1650 Ti/sm_75 полные BF16 kernels отсутствуют: проверен явный отказ NR-BF16-001 до публикации, численный CUDA BF16 не выполнен.',
        'audit':'research/results/project-cuda-audit-20261116.json',
        'previous_kv_cache_fix':'research/results/cuda-kv-cache-fix-20261116.json',
        'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_sha256':sources,
        'source_unchanged_during_cuda_validation':validation['source_unchanged'],
        'binary':{'path':'target/cuda-audit/release/neura.exe','sha256':validation['binary_sha256'],'profile':'release','features':['cuda'],'cuda_compute_cap':'75','hardware':'NVIDIA GeForce GTX 1650 Ti, 4096 MiB, driver 617.42'},
        'dispositions':[
            {'finding':'CUDA-001','status':'fixed_previously_and_reverified','evidence':'F32 cache on/off/default, cold prefixes 1/2/3 tokens, byte/BPE/RoPE/LoRA and window rebuilds'},
            {'finding':'CUDA-002','status':'fixed','evidence':'Empty contraction, batch, rows and columns plus gradients and conservative allocation budget tested on CPU and real CUDA'},
            {'finding':'CUDA-003','status':'capability_detected_and_rejected_before_publication','native_bf16_supported_on_this_build':False,'native_bf16_exercised_on_gpu':False,'diagnostic':'NR-BF16-001','evidence':'Session-cached compiled-symbol and graph acceptance; train/resume/recover/evaluate/generate reject unsupported BF16 without outputs/source mutation; F32 stays on CUDA'},
            {'finding':'IO-001','status':'fixed','evidence':'Stream F32 safetensors through reserved handle, sync/close, one bounded atomic publication; exact Candle byte compatibility including views, empty/scalar/escaped names and raw f32 bits; transient and persistent Windows lock regressions'},
            {'finding':'TEST-001','status':'fixed','evidence':'Original training benchmark runs unchanged workloads/steps/repetitions/tolerances with actual max_tensor_elements metadata'},
            {'finding':'CLEANUP-001','status':'fixed','evidence':'Exact owned worker/cache cleanup; starter byte/BPE success/failure leaves no temporary entries; unrelated entries preserved'},
        ],
        'checks':{'cpu':cpu,'cuda':checks,'lm_extensions':{'status':lm['status'],'command_count':lm['command_count'],'f32_cache_acceptance':lm['f32_cache_acceptance'],'bf16_status':lm['bf16_status'],'bf16_supported':lm['bf16_supported'],'bf16_exercised':lm['bf16_exercised']},'strict_bf16_gate':{'status':strict['status'],'bf16_status':strict['bf16_status'],'expected_exit_code':1},'benchmark':{'status':benchmark['status'],'protocol':benchmark['protocol'],'workloads':benchmark['workloads']},'test_counts_overlap':True},
        'limits':['Native BF16 graph acceptance success branch requires compatible CUDA hardware/build and was not exercised on sm_75.','LM publication preflight applies to config.precision=bf16-rounded. A BF16 builtin manually inserted into an F32-configured source is rejected by the runtime at its operation.','Small deterministic correctness fixtures and three synthetic training workloads do not establish large-model quality, VRAM fit or sustained stability.','Windows retry is bounded; persistent locks remain errors and preserve previous weights.','No commit, push, system driver update or global environment modification was performed.'],
        'initial_check_repairs':['Borrow the diagnostic span in the CUDA-only regression test, then repeat hardware compilation and tests.','Use the equivalent fixed-size as_chunks_mut API required by Rust 1.99 strict Clippy, then rebuild and repeat final validation.'],
        'evidence_directory':str(DEST.relative_to(ROOT)).replace('\\','/'),
    }
    report['evidence']=[{'path':str(path.relative_to(ROOT)).replace('\\','/'),'sha256':sha(path)} for path in sorted(DEST.rglob('*')) if path.is_file()]
    target=DEST.with_suffix('.json')
    assert not target.exists()
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'report':str(target),'evidence_files':len(report['evidence']),'status':report['status']},ensure_ascii=False))

if __name__=='__main__':
    main()
