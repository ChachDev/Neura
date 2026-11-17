from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'Cargo.toml').is_file() and (p/'crates').is_dir())
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'target/audit-20261116'))
from cuda_env_command import environment

ENV = environment()
CARGO = str(Path.home()/'.cargo/bin/cargo.exe')
BIN = ROOT/'target/cuda-audit/release/neura.exe'
BASE = ['--release', '--features', 'cuda', '--locked', '--target-dir', 'target/cuda-audit']

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def main():
    paths = sorted(p for root in ('crates', 'scripts') for p in (ROOT/root).rglob('*')
                   if p.is_file() and p.suffix in ('.rs', '.toml', '.py'))
    report = {'format':'neura.cuda.hardening.validation.v1', 'started_at_utc':datetime.now(timezone.utc).isoformat(),
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}, 'checks':[]}
    checks = [
        ('cuda-build', [CARGO,'build','-p','neura-cli',*BASE], 600, 0),
        ('runtime-default', [CARGO,'test','-p','neura-runtime',*BASE,'--','--test-threads=1'], 600, 0),
        ('runtime-hardware', [CARGO,'test','-p','neura-runtime',*BASE,'--','--ignored','--test-threads=1'], 300, 0),
        ('lm-preflight-default', [CARGO,'test','-p','neura-cli','--test','lm_precision_preflight',*BASE,'--','--test-threads=1'], 300, 0),
        ('lm-preflight-hardware', [CARGO,'test','-p','neura-cli','--test','lm_precision_preflight',*BASE,'--','--ignored','--test-threads=1'], 300, 0),
        ('transformer', [sys.executable,'scripts/verify_cuda.py','--binary',str(BIN),'--device','cuda:0','--output',str(OUT/'transformer.json')], 300, 0),
        ('lm-extensions', [sys.executable,'scripts/verify_lm_extensions.py','--binary',str(BIN),'--device','cuda:0','--output',str(OUT/'lm-extensions.json')], 300, 0),
        ('lm-extensions-require-bf16', [sys.executable,'scripts/verify_lm_extensions.py','--binary',str(BIN),'--device','cuda:0','--require-bf16','--output',str(OUT/'lm-extensions-require-bf16.json')], 300, 1),
        ('numerics', [sys.executable,'scripts/verify_numerics.py','--binary',str(BIN),'--require-cuda','--output',str(OUT/'numerics.json')], 300, 0),
        ('accumulation', [sys.executable,'scripts/verify_accumulation.py','--binary',str(BIN),'--require-cuda','--output',str(OUT/'accumulation.json')], 300, 0),
        ('text-resume', [sys.executable,'scripts/verify_text_resume.py','--binary',str(BIN),'--require-cuda','--output',str(OUT/'text-resume.json')], 300, 0),
        ('cuda-clippy', [CARGO,'clippy','--workspace','--all-targets',*BASE,'--','-D','warnings'], 600, 0),
    ]
    for name, command, timeout, expected in checks:
        print('START',name,flush=True)
        started=time.monotonic()
        log=OUT/(name+'.log')
        with log.open('w',encoding='utf-8') as file:
            try:
                result=subprocess.run(command,cwd=ROOT,env=ENV,stdout=file,stderr=subprocess.STDOUT,timeout=timeout)
                item={'name':name,'command':command,'exit_code':result.returncode,'expected_exit_code':expected,
                      'status':'passed' if result.returncode==expected else 'failed'}
            except subprocess.TimeoutExpired:
                item={'name':name,'command':command,'status':'timeout'}
        item.update(elapsed_seconds=time.monotonic()-started,log=str(log.relative_to(ROOT)))
        rows=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;',log.read_text(encoding='utf-8',errors='replace'))
        if rows:
            item['tests']={key:sum(int(row[i]) for row in rows) for i,key in enumerate(('passed','failed','ignored'))}
        if name=='lm-extensions-require-bf16' and item['status']=='passed':
            strict=json.loads((OUT/'lm-extensions-require-bf16.json').read_text(encoding='utf-8'))
            if not (strict['status']=='failed' and strict['bf16_status']=='unsupported' and strict['f32_cache_acceptance']=='passed'):
                item.update(status='failed',error='Strict BF16 rejection report does not match expected semantics')
        report['checks'].append(item)
        if name=='cuda-build' and item['status']=='passed':
            report['binary_sha256']=sha(BIN)
        if 'binary_sha256' in report:
            report['binary_unchanged']=sha(BIN)==report['binary_sha256']
        report['source_unchanged']=all(sha(ROOT/n)==value for n,value in report['source_sha256'].items())
        report['status']='passed' if all(c['status']=='passed' for c in report['checks']) and report['source_unchanged'] and report.get('binary_unchanged',True) else 'failed'
        (OUT/'validation-summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('END',name,item['status'],round(item['elapsed_seconds'],2),flush=True)
        if item['status']!='passed':
            print(log.read_text(encoding='utf-8',errors='replace')[-12000:],flush=True)
            return 1
    print('FINISHED',report['status'],flush=True)
    return 0 if report['status']=='passed' else 1

if __name__=='__main__':
    raise SystemExit(main())
