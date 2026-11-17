import json
import os
from pathlib import Path
import subprocess
import shutil
import sys

ROOT = next(path for path in Path(__file__).resolve().parents if (path / 'Cargo.toml').is_file() and (path / 'crates').is_dir())
TOOLKIT = ROOT / 'target/cuda-toolchain/cuda-13.2.1'
VCVARS = Path('C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Auxiliary/Build/vcvars64.bat')

def environment():
    result = subprocess.run(f'call "{VCVARS}" >nul && set', shell=True, capture_output=True, text=True, check=True)
    env = {key.upper(): value for key, value in os.environ.items()}
    for line in result.stdout.splitlines():
        if '=' in line and not line.startswith('='):
            key, value = line.split('=', 1)
            env[key.upper()] = value
    env['PATH'] = ';'.join([str(Path.home() / '.cargo/bin'), str(TOOLKIT / 'bin'), str(TOOLKIT / 'bin/x64'), env['PATH']])
    env['CUDA_PATH'] = str(TOOLKIT)
    env['CUDA_HOME'] = str(TOOLKIT)
    env['CUDA_COMPUTE_CAP'] = '75'
    env['CUDAFORGE_THREADS'] = '2'
    env['CARGO_BUILD_JOBS'] = '2'
    env['NVCC_PREPEND_FLAGS'] = '-Xcompiler=/Zc:preprocessor -Xcompiler=/MD'
    env.pop('NVCC_CCBIN', None)
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    env['NEURA_TEST_CUDA_ORDINAL'] = '0'
    return env

if __name__ == '__main__':
    env = environment()
    command = sys.argv[1:]
    command[0] = shutil.which(command[0], path=env['PATH']) or command[0]
    raise SystemExit(subprocess.call(command, env=env, cwd=ROOT))
