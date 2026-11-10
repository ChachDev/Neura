"""Verify a built Neura binary's versioned dataset configuration and profile workflow.

Standard library only. All projects, profiles and servers are disposable; source
fixtures are read only. This does not measure labeling speed or model quality.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'research/results/labeling-configuration-workflow.json')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    report = {'schema_version': 1, 'status': 'running', 'binary_sha256': digest(binary),
              'test_file': {'path': 'scripts/verify_labeling_configuration.py',
                            'sha256': digest(Path(__file__))}, 'assertions': []}

    def passed(name, **details):
        report['assertions'].append({'name': name, 'status': 'passed', **details})
        print('PASS ' + name, flush=True)

    try:
        with tempfile.TemporaryDirectory(prefix='neura-labeling-config-') as temporary:
            scratch = Path(temporary)

            def command(arguments, success=True):
                result = subprocess.run([str(binary), *map(str, arguments)], cwd=scratch,
                                        capture_output=True, text=True, encoding='utf-8', timeout=45)
                require((result.returncode == 0) == success,
                        f'{arguments}: exit {result.returncode}: {result.stdout} {result.stderr}')
                return result

            manifest = scratch / 'configuration.json'
            command(['label', 'create', manifest, '--classes', 'alpha,beta,unused',
                     '--text', ROOT / 'examples/labeling/notes.txt',
                     '--image', ROOT / 'examples/labeling/parcel.svg',
                     '--video', ROOT / 'examples/labeling/flower.webm',
                     '--audio', ROOT / 'examples/labeling/tone.wav', '--json'])
            original = json.loads(manifest.read_text(encoding='utf-8'))
            require('labeling' not in original, 'Legacy project unexpectedly gained settings')
            by_kind = {sample['kind']: sample for sample in original['samples']}
            require(set(by_kind) == {'text', 'image', 'video', 'audio'}, 'Fixture modalities missing')
            fixtures = [
                ('text', {'id': 'accepted-model', 'label': 'alpha', 'status': 'accepted',
                          'origin': 'model', 'confidence': .61, 'producer': 'configuration-fixture@1',
                          'color': '#aB12Cd', 'target': {'kind': 'class'}}),
                ('image', {'id': 'proposed-rule', 'label': 'alpha', 'status': 'proposed',
                           'origin': 'rule', 'confidence': .42, 'producer': 'rule-fixture@1',
                           'target': {'kind': 'box', 'x': .1, 'y': .2, 'width': .3, 'height': .4}}),
                ('audio', {'id': 'rejected-human', 'label': 'alpha', 'status': 'rejected',
                           'origin': 'human', 'color': '#1256AA',
                           'target': {'kind': 'segment', 'start_ms': 100, 'end_ms': 700}}),
                ('video', {'id': 'accepted-track', 'label': 'beta', 'status': 'accepted',
                           'origin': 'human', 'target': {'kind': 'video_track', 'start_ms': 500,
                           'end_ms': 2000, 'keyframes': [{'time_ms': 800, 'x': .2, 'y': .1,
                                                       'width': .25, 'height': .2}]}}),
            ]
            for kind, annotation in fixtures:
                by_kind[kind]['annotations'].append(annotation)
            manifest.write_text(json.dumps(original, ensure_ascii=False), encoding='utf-8')
            command(['label', 'validate', manifest, '--json'])
            passed('legacy project without optional settings validates with mixed-status provenance fixtures')

            server = subprocess.Popen([str(binary), 'label', 'serve', str(manifest)], cwd=scratch,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, encoding='utf-8')
            try:
                startup = queue.Queue()
                threading.Thread(target=lambda: startup.put(server.stdout.readline()), daemon=True).start()
                parsed = urlsplit(startup.get(timeout=20).strip())
                require(parsed.hostname == '127.0.0.1' and parsed.fragment.startswith('token='),
                        'Local server did not announce a valid private URL')
                token = parsed.fragment.removeprefix('token=')

                def request(method, route, body=None, headers=None, authenticated=True):
                    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
                    combined = {'Authorization': f'Bearer {token}'} if authenticated else {}
                    combined.update(headers or {})
                    if body is not None:
                        body = json.dumps(body, ensure_ascii=False).encode('utf-8')
                        combined['Content-Type'] = 'application/json'
                    connection.request(method, route, body=body, headers=combined)
                    response = connection.getresponse()
                    result = response.status, dict(response.getheaders()), response.read()
                    connection.close()
                    return result

                html_status, _, html = request('GET', '/', authenticated=False)
                require(html_status == 200, 'Studio HTML unavailable')
                report['served_html_sha256'] = hashlib.sha256(html).hexdigest()
                route = '/api/project/configuration'
                status, headers, payload = request('GET', '/api/project')
                require(status == 200, 'Initial project unreadable')
                current, etag = json.loads(payload), headers['ETag']

                def write(project, config=True, expected=None):
                    nonlocal current, etag
                    result = request('POST', route if config else '/api/project', project,
                                     {'If-Match': expected or etag})
                    require(result[0] == 200, f'Project write failed: {result[0]} {result[2]}')
                    current, etag = json.loads(result[2]), result[1]['ETag']
                    loaded = request('GET', '/api/project')
                    require(loaded[0] == 200 and json.loads(loaded[2]) == current
                            and loaded[1]['ETag'] == etag, 'Configuration broke later GET/ETag')
                    require(json.loads(manifest.read_text(encoding='utf-8')) == current,
                            'HTTP response differs from the actual saved project')

                def rejected(project, expected_status=422, config=True, headers=None, authenticated=True):
                    before_hash = digest(manifest)
                    result = request('POST', route if config else '/api/project', project,
                                     {'If-Match': etag, **(headers or {})}, authenticated)
                    require(result[0] == expected_status,
                            f'Invalid transaction accepted/wrong status: {result[0]} {result[2]}')
                    loaded = request('GET', '/api/project')
                    require(loaded[0] == 200 and loaded[1]['ETag'] == etag
                            and json.loads(loaded[2]) == current and digest(manifest) == before_hash,
                            'Rejected transaction partially changed data or version')

                configured = copy.deepcopy(current)
                configured['classes'].append('срочный')
                configured['labeling'] = {
                    'instructions': 'Отмечайте только видимые объекты. <b>Это текст, не HTML.</b>',
                    'class_settings': [
                        {'label': 'alpha', 'color': '#aA12Ff', 'description': 'Исходный класс'},
                        {'label': 'срочный', 'color': '#12aB34', 'description': 'Требует внимания'}],
                    'profiles': [{'kind': 'image', 'tools': ['class', 'box'], 'default_tool': 'box'},
                                 {'kind': 'video', 'tools': ['segment'], 'default_tool': 'segment'}]}
                rejected(configured, config=False)
                require(request('POST', route, configured)[0] == 428, 'Configuration lacks If-Match guard')
                rejected(configured, 401, authenticated=False)
                rejected(configured, 403, headers={'Host': 'outside.example'})
                rejected(configured, 403, headers={'Origin': 'https://outside.example'})
                passed('configuration route keeps authentication, Host/Origin and version guards; ordinary annotation route rejects settings changes')

                before_annotations = [copy.deepcopy(sample['annotations']) for sample in current['samples']]
                write(configured)
                require(current['labeling'] == configured['labeling'], 'Configuration changed on save')
                require([sample['annotations'] for sample in current['samples']] == before_annotations,
                        'Changing creation profile modified existing out-of-profile annotations')
                passed('add class and bounded metadata/profile transaction persists; later GET works and old tracks/provenance remain unchanged')

                edited = copy.deepcopy(current)
                new_annotation = {'id': 'new-configured-label', 'label': 'срочный', 'status': 'accepted',
                                  'origin': 'human', 'color': '#12aB34', 'target': {'kind': 'class'}}
                edited['samples'][0]['annotations'].append(new_annotation)
                write(edited, config=False)
                require(current['samples'][0]['annotations'][-1] == new_annotation,
                        'New class could not be used through the normal annotation save')
                passed('normal annotation save accepts the newly configured class without changing settings')

                renamed = copy.deepcopy(current)
                renamed['classes'] = ['переименован' if label == 'alpha' else label for label in renamed['classes']]
                for setting in renamed['labeling']['class_settings']:
                    if setting['label'] == 'alpha':
                        setting['label'] = 'переименован'
                for sample in renamed['samples']:
                    for annotation in sample['annotations']:
                        if annotation['label'] == 'alpha':
                            annotation['label'] = 'переименован'
                write(renamed)
                require(current == renamed, 'Rename lost fields or partially relabeled records')
                passed('atomic rename across accepted/proposed/rejected records preserves every field except the intended class name')

                invalid = copy.deepcopy(current)
                invalid['classes'].remove('переименован')
                invalid['labeling']['class_settings'] = [setting for setting in invalid['labeling']['class_settings']
                                                       if setting['label'] != 'переименован']
                rejected(invalid)
                invalid = copy.deepcopy(current)
                invalid['classes'].append('invalid-partial-rename')
                invalid['samples'][0]['annotations'][0]['label'] = 'not-declared'
                rejected(invalid)
                passed('removing a referenced class or submitting a partial invalid relabel leaves full project, disk hash and ETag unchanged')

                old_etag = etag
                reordered = copy.deepcopy(current)
                reordered['classes'] = list(reversed(reordered['classes']))
                reordered['classes'].remove('unused')
                write(reordered)
                require(current['samples'] == renamed['samples'], 'Reorder/delete-unused touched annotations or sources')
                rejected(current, 409, headers={'If-Match': old_etag})
                passed('class reorder and unused-class removal persist without changing annotation identities; stale configuration conflicts do not write')

                invalid_cases = []
                def invalid_setting(name, change):
                    value = copy.deepcopy(current)
                    change(value)
                    invalid_cases.append((name, value))
                invalid_setting('duplicate class', lambda value: value['classes'].append(value['classes'][0]))
                invalid_setting('unknown class settings', lambda value: value['labeling']['class_settings'].append({'label': 'unknown'}))
                invalid_setting('duplicate class settings', lambda value: value['labeling']['class_settings'].append(copy.deepcopy(value['labeling']['class_settings'][0])))
                invalid_setting('invalid color', lambda value: value['labeling']['class_settings'][0].update(color='#12ZZ90'))
                invalid_setting('null labeling', lambda value: value.update(labeling=None))
                invalid_setting('null instructions', lambda value: value['labeling'].update(instructions=None))
                invalid_setting('null color', lambda value: value['labeling']['class_settings'][0].update(color=None))
                invalid_setting('null description', lambda value: value['labeling']['class_settings'][0].update(description=None))
                invalid_setting('UTF8 instruction bytes', lambda value: value['labeling'].update(instructions='я' * 8193))
                invalid_setting('UTF8 description bytes', lambda value: value['labeling']['class_settings'][0].update(description='я' * 1025))
                invalid_setting('duplicate modality', lambda value: value['labeling']['profiles'].append(copy.deepcopy(value['labeling']['profiles'][0])))
                invalid_setting('empty tools', lambda value: value['labeling']['profiles'][0].update(tools=[]))
                invalid_setting('wrong modality tool', lambda value: value['labeling']['profiles'][0].update(tools=['segment'], default_tool='segment'))
                invalid_setting('default not enabled', lambda value: value['labeling']['profiles'][0].update(default_tool='class', tools=['box']))
                invalid_setting('unknown settings field', lambda value: value['labeling'].update(unrecognized=True))
                for name, value in invalid_cases:
                    rejected(value)
                passed('invalid metadata, UTF8 byte limits, duplicate/unsupported tools and unknown fields reject atomically', cases=[name for name, _ in invalid_cases])

                protected_cases = []
                for config in (False, True):
                    for name in ('text', 'asset', 'sha256', 'source', 'id', 'order'):
                        invalid = copy.deepcopy(current)
                        samples = {sample['kind']: sample for sample in invalid['samples']}
                        if name == 'text':
                            samples['text']['text'] += ' changed'
                            samples['text']['sha256'] = hashlib.sha256(samples['text']['text'].encode()).hexdigest()
                        elif name == 'asset':
                            samples['image']['asset'] += '.different'
                        elif name == 'sha256':
                            samples['video']['sha256'] = '0' * 64
                        elif name == 'source':
                            samples['audio']['source'] = 'changed provenance'
                        elif name == 'id':
                            samples['image']['id'] = 'changed-id'
                        else:
                            invalid['samples'].reverse()
                        rejected(invalid, config=config)
                        protected_cases.append(('configuration' if config else 'annotation') + ':' + name)
                passed('both write routes preserve immutable text/media fingerprints, paths, provenance, ids and sample order', cases=protected_cases)
            finally:
                server.terminate()
                server.communicate(timeout=10)

            accepted = scratch / 'accepted.jsonl'
            command(['label', 'export', manifest, accepted, '--json'])
            rows = [json.loads(line) for line in accepted.read_text(encoding='utf-8').splitlines()]
            require(rows and all(annotation['status'] == 'accepted' for row in rows for annotation in row['annotations']),
                    'Export included an unreviewed or rejected record')
            require(all('labeling' not in row and 'classes' not in row for row in rows),
                    'Existing sample-row JSONL was replaced by a configuration envelope')
            exported_annotations = {annotation['id']: annotation for row in rows for annotation in row['annotations']}
            expected_annotations = {annotation['id']: annotation for sample in current['samples']
                                    for annotation in sample['annotations'] if annotation['status'] == 'accepted'}
            require(exported_annotations == expected_annotations, 'Export lost renamed labels or provenance/geometry/color')
            passed('accepted-only JSONL retains its sample-row shape and exact renamed annotation metadata')

            profile_path = scratch / 'portable-profile.json'
            command(['label', 'export-profile', manifest, profile_path, '--json'])
            profile = json.loads(profile_path.read_text(encoding='utf-8'))
            require(set(profile) == {'schema_version', 'name', 'classes', 'labeling'}
                    and profile['schema_version'] == 1 and profile['classes'] == current['classes']
                    and profile['labeling'] == current['labeling'], 'Portable profile is not configuration-only')
            before_profile_hash = digest(profile_path)
            command(['label', 'export-profile', manifest, profile_path, '--json'], success=False)
            require(digest(profile_path) == before_profile_hash, 'export-profile overwrote an existing file')
            passed('CLI exports a strict source-free reusable profile and refuses to overwrite an existing destination')

            created_path = scratch / 'new-dataset.json'
            command(['label', 'create', created_path, '--profile', profile_path,
                     '--text', ROOT / 'examples/labeling/notes.txt', '--json'])
            created = json.loads(created_path.read_text(encoding='utf-8'))
            require(created['classes'] == current['classes'] and created['labeling'] == current['labeling'],
                    'create --profile lost configuration')
            require(len(created['samples']) == 1 and created['samples'][0]['kind'] == 'text'
                    and created['samples'][0]['annotations'] == [] and created['name'] != profile['name'],
                    'Profile copied old samples/annotations or replaced the new dataset name')
            imported_path = scratch / 'new-csv-dataset.json'
            command(['label', 'import-csv', ROOT / 'examples/labeling/tickets.csv', 'text',
                     imported_path, '--profile', profile_path, '--json'])
            imported = json.loads(imported_path.read_text(encoding='utf-8'))
            require(imported['classes'] == current['classes'] and imported['labeling'] == current['labeling']
                    and len(imported['samples']) == 4 and all(not sample['annotations'] for sample in imported['samples']),
                    'import-csv --profile failed to reuse configuration on new sources')
            passed('create and import-csv reuse classes/settings on new data without importing old samples, marks or dataset name')

            for operation in ('create', 'import-csv'):
                output = scratch / f'conflicting-{operation}.json'
                arguments = ['label', operation]
                if operation == 'import-csv':
                    arguments.extend([ROOT / 'examples/labeling/tickets.csv', 'text', output])
                else:
                    arguments.extend([output, '--text', ROOT / 'examples/labeling/notes.txt'])
                command([*arguments, '--profile', profile_path, '--classes', 'other', '--json'], success=False)
                require(not output.exists(), 'Conflicting --classes/--profile created a partial project')
            invalid_profile = scratch / 'invalid-profile.json'
            invalid_profile.write_text(json.dumps({**profile, 'samples': original['samples']}), encoding='utf-8')
            rejected_path = scratch / 'invalid-profile-output.json'
            command(['label', 'create', rejected_path, '--profile', invalid_profile,
                     '--text', ROOT / 'examples/labeling/notes.txt', '--json'], success=False)
            require(not rejected_path.exists(), 'A profile containing dataset sources was accepted')
            passed('conflicting configuration flags and source-bearing profiles reject before creating any output')

            # Field limits count decoded UTF-8 bytes; JSON escapes can expand a
            # valid profile well beyond 512 KiB without exceeding those limits.
            escaped_classes = [f'escaped-{index:03d}' for index in range(128)]
            escaped_profile = {'schema_version': 1, 'name': 'Escaped configuration',
                               'classes': escaped_classes, 'labeling': {
                                   'instructions': '\x02' * 16384,
                                   'class_settings': [{'label': label, 'description': '\x01' * 2048}
                                                      for label in escaped_classes],
                                   'profiles': [{'kind': 'text', 'tools': ['class'], 'default_tool': 'class'}]}}
            escaped_input = scratch / 'escaped-input-profile.json'
            escaped_input.write_text(json.dumps(escaped_profile, ensure_ascii=False), encoding='utf-8')
            require(512 * 1024 < escaped_input.stat().st_size <= 2 * 1024 * 1024,
                    'Escaped fixture must exercise the valid profile-file expansion case')
            escaped_project = scratch / 'escaped-dataset.json'
            command(['label', 'create', escaped_project, '--profile', escaped_input,
                     '--text', ROOT / 'examples/labeling/notes.txt', '--json'])
            escaped_export = scratch / 'escaped-export-profile.json'
            command(['label', 'export-profile', escaped_project, escaped_export, '--json'])
            escaped_actual = json.loads(escaped_export.read_text(encoding='utf-8'))
            require(escaped_actual['classes'] == escaped_classes
                    and escaped_actual['labeling'] == escaped_profile['labeling'],
                    'Profile export changed valid escaped instructions/descriptions')
            require(512 * 1024 < escaped_export.stat().st_size <= 2 * 1024 * 1024,
                    'Exported escaped profile does not exercise the file limit')
            escaped_roundtrip = scratch / 'escaped-roundtrip.json'
            command(['label', 'create', escaped_roundtrip, '--profile', escaped_export,
                     '--text', ROOT / 'examples/labeling/notes.txt', '--json'])
            require(json.loads(escaped_roundtrip.read_text(encoding='utf-8'))['labeling']
                    == escaped_profile['labeling'], 'Exported escaped profile cannot be reused')
            passed('valid escaped profile above 512 KiB exports and creates new datasets without losing bounded UTF8 fields',
                   encoded_profile_bytes=escaped_export.stat().st_size)

        require(digest(binary) == report['binary_sha256'], 'Tested binary changed during the workflow')
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': report['status'], 'assertions': len(report['assertions']),
                          'report': str(args.output)}), flush=True)


if __name__ == '__main__':
    main()
