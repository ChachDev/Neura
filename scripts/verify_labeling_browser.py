"""Run installed-Chromium annotation UI regressions against disposable local projects.

No browser, package or external service is downloaded. Set NEURA_BROWSER when
Chrome/Edge/Chromium is installed at a nonstandard path. Reports include screenshots.
"""
import argparse
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[1]


def run_suite(binary, output, suite):
    destination = output / suite
    destination.mkdir(parents=True, exist_ok=True)
    copied_binary = destination / binary.name
    shutil.copy2(binary, copied_binary)
    project = destination / 'project.json'
    suffix = 0
    while project.exists():
        suffix += 1
        project = destination / f'project-{suffix}.json'
    command = [str(copied_binary), 'label', 'create', str(project), '--classes', 'alpha,beta']
    for flag, fixture in [('text', 'notes.txt'), ('image', 'parcel.svg'), ('video', 'flower.webm'), ('audio', 'tone.wav')]:
        command.extend(['--' + flag, str(ROOT / 'examples/labeling' / fixture)])
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=45)
    if suite == 'browser':
        # The original regression suite exercises the initial media editor before
        # navigating to the other modalities. CLI creation groups text first.
        fixture_project = json.loads(project.read_text(encoding='utf-8'))
        fixture_project['samples'].sort(key=lambda sample: sample['kind'] not in ('video', 'audio'))
        project.write_text(json.dumps(fixture_project, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    server = subprocess.Popen([str(copied_binary), 'label', 'serve', str(project)], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
    try:
        startup = queue.Queue()
        threading.Thread(target=lambda: startup.put(server.stdout.readline()), daemon=True).start()
        url = startup.get(timeout=20).strip()
        if not url.startswith('http://127.0.0.1:') or '#token=' not in url:
            raise RuntimeError('Local annotation server did not announce its session URL')
        command = ['node', str(ROOT / f'tests/label_studio_{suite}.mjs'), '--url', url,
                   '--helper', str(ROOT / 'tests/cdp_helper.mjs'), '--allow-mutate',
                   '--out', str(destination), '--report', str(destination / 'report.json')]
        result = subprocess.run(command, cwd=ROOT, text=True, encoding='utf-8', capture_output=True, timeout=300)
        # Test reports omit the session token. Avoid retaining it in incidental errors.
        token = url.split('#token=', 1)[1]
        (destination / 'test.log').write_text((result.stdout + '\n' + result.stderr).replace(token, '[redacted]'), encoding='utf-8')
        if (destination / 'report.json').exists():
            report = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
            print(json.dumps({'suite': suite, 'status': report['status'],
                              'assertions': report.get('count', len(report.get('assertions', []))),
                              'error': report.get('error'), 'report': str(destination / 'report.json')}, ensure_ascii=True), flush=True)
        else:
            print(f'{suite}: browser test did not produce a report; see {destination / "test.log"}', flush=True)
        return result.returncode == 0
    finally:
        server.terminate()
        server.communicate(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--suite', choices=['browser', 'configuration', 'keyboard', 'all'], default='all')
    parser.add_argument('--output', type=Path, default=ROOT / 'target/labeling-browser')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    suites = ['browser', 'configuration', 'keyboard'] if args.suite == 'all' else [args.suite]
    success = True
    for suite in suites:
        success = run_suite(binary, output, suite) and success
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
