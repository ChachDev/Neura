"""Exercise a built Neura executable: CSV training, weight reload and annotation API.

Python standard library only. Test projects and outputs are isolated and removed.
This verifies HTTP behavior; it does not claim a human labeling-speed improvement.
"""
import argparse
import copy
import hashlib
import http.client
import json
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit
import wave

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/data-workflow.json')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    records = []

    with tempfile.TemporaryDirectory(prefix='neura-data-workflow-') as temporary:
        scratch = Path(temporary)

        def command(arguments, expected=0):
            result = subprocess.run([str(binary), *map(str, arguments)], cwd=scratch,
                                    capture_output=True, text=True, encoding='utf-8', timeout=45)
            require(result.returncode == expected,
                    f'{arguments}: exit {result.returncode}: {result.stdout} {result.stderr}')
            records.append({'args': list(map(str, arguments)), 'exit_code': result.returncode,
                            'stdout': result.stdout, 'stderr': result.stderr})
            return result

        # Train with CSV minibatches, then load weights in a separate process.
        project = scratch / 'моя модель'
        created = json.loads(command(['new', project, '--json']).stdout)
        require(len(created['files']) == 6, 'CSV project template is incomplete')
        check = command(['check', project, '--json'])
        require(json.loads(check.stdout.splitlines()[-1])['status'] in ('verified', 'guarded'),
                'CSV project was not checked')
        trained = command(['run', project])
        require('validation MSE:' in trained.stdout, 'held-out validation did not run')
        require((project / 'model.safetensors').is_file(), 'model weights were not saved')
        predicted = command(['run', project / 'predict.nr'])
        require('loaded model predictions:' in predicted.stdout, 'fresh-process prediction failed')
        for mode in ('stream', 'eager'):
            scan = json.loads(command(['data', 'scan', project / 'train.csv', '--features', 'x1,x2',
                                       '--targets', 'y', '--batch', '4', '--mode', mode, '--json']).stdout)
            require((scan['rows'], scan['batches']) == (9, 3), 'partial CSV batch was lost')
            require(scan['stats']['numeric_values_copied'] == 27, 'wrong CSV projection')

        csv = scratch / 'tickets.csv'
        shutil.copyfile(ROOT / 'examples/labeling/tickets.csv', csv)
        labels = scratch / 'tickets.json'
        imported = json.loads(command(['label', 'import-csv', csv, 'text', labels, '--classes',
                                       'положительно,проблема,вопрос', '--json']).stdout)
        require(imported['samples'] == 4, 'quoted multiline CSV import lost rows')
        imported_project = json.loads(labels.read_text(encoding='utf-8'))
        require([sample['source'].rsplit('#record=', 1)[-1] for sample in imported_project['samples']]
                == ['2', '3', '4', '5'], 'CSV provenance must include header record 1')
        rules = ROOT / 'examples/labeling/keywords.json'
        suggestions = json.loads(command(['label', 'suggest', labels, rules, '--json']).stdout)
        require(suggestions['added'] == 4 and suggestions['accepted_automatically'] == 0,
                'rule suggestions were accepted automatically')
        require(json.loads(command(['label', 'suggest', labels, rules, '--json']).stdout)['added'] == 0,
                'repeated rule suggestions were not idempotent')
        draft_export = scratch / 'unreviewed.jsonl'
        command(['label', 'export', labels, draft_export, '--json'])
        require(draft_export.read_bytes() == b'', 'unreviewed labels leaked into training export')

        # The synthetic WAV verifies an actual decoder-compatible audio container.
        audio_fixture = ROOT / 'examples/labeling/tone.wav'
        with wave.open(str(audio_fixture), 'rb') as audio:
            require((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                     audio.getnframes()) == (1, 2, 16000, 48000), 'audio fixture format changed')

        # A real mixed-media project, served by the Rust binary.
        mixed = scratch / 'mixed.json'
        command(['label', 'create', mixed, '--classes', 'положительно,проблема,вопрос',
                 '--text', ROOT / 'examples/labeling/notes.txt',
                 '--image', ROOT / 'examples/labeling/parcel.svg',
                 '--video', ROOT / 'examples/labeling/flower.webm',
                 '--audio', audio_fixture, '--json'])
        source = json.loads(mixed.read_text(encoding='utf-8'))
        by_kind = {sample['kind']: sample for sample in source['samples']}
        require(set(by_kind) == {'text', 'image', 'video', 'audio'}, 'mixed-media creation lost a modality')
        require(by_kind['audio']['sha256'] == hashlib.sha256(audio_fixture.read_bytes()).hexdigest(),
                'audio source fingerprint is wrong')
        validation = json.loads(command(['label', 'validate', mixed, '--json']).stdout)
        require(validation['report']['audio_samples'] == 1, 'audio validation count is wrong')
        track = {'kind': 'video_track', 'start_ms': 500, 'end_ms': 2500, 'keyframes': [
            {'time_ms': 750, 'x': 0.1, 'y': 0.2, 'width': 0.2, 'height': 0.3},
            {'time_ms': 2000, 'x': 0.5, 'y': 0.4, 'width': 0.25, 'height': 0.2}]}
        proposal = {'sample_id': source['samples'][0]['id'],
                    'source_sha256': source['samples'][0]['sha256'],
                    'annotation': {'id': 'model-1', 'label': 'положительно', 'status': 'proposed',
                                   'origin': 'model', 'producer': 'fixture@1', 'confidence': 0.25,
                                   'target': {'kind': 'class'}}}
        proposals = scratch / 'proposals.jsonl'
        media_proposals = [proposal]
        for kind, target in [('audio', {'kind': 'segment', 'start_ms': 100, 'end_ms': 900}),
                             ('video', {'kind': 'frame_box', 'time_ms': 750, 'x': 0.1,
                                        'y': 0.2, 'width': 0.3, 'height': 0.4})]:
            media_proposals.append({
                'sample_id': by_kind[kind]['id'], 'source_sha256': by_kind[kind]['sha256'],
                'annotation': {'id': f'model-{kind}', 'label': 'вопрос', 'status': 'proposed',
                               'origin': 'model', 'producer': 'fixture@1', 'confidence': 0.25,
                               'target': target}})
        media_proposals.append({
            'sample_id': by_kind['video']['id'], 'source_sha256': by_kind['video']['sha256'],
            'annotation': {'id': 'model-track', 'label': 'проблема', 'status': 'proposed',
                           'origin': 'model', 'producer': 'manual-anchors-fixture@1',
                           'confidence': 0.6, 'color': '#6A35A0', 'target': track}})
        proposals.write_text(''.join(json.dumps(value, ensure_ascii=False) + '\n'
                                     for value in media_proposals), encoding='utf-8')
        imported = json.loads(command(['label', 'import-proposals', mixed, proposals, '--json']).stdout)
        require(imported['added'] == 4, 'audio/video/track proposals were not imported')
        pending = scratch / 'pending-media.jsonl'
        command(['label', 'export', mixed, pending, '--json'])
        require(pending.read_bytes() == b'', 'unreviewed media proposals leaked into export')
        invalid_proposal = copy.deepcopy(proposal)
        invalid_proposal['source_sha256'] = '0' * 64
        proposals.write_text(json.dumps(invalid_proposal) + '\n', encoding='utf-8')
        before = mixed.read_bytes()
        command(['label', 'import-proposals', mixed, proposals, '--json'], expected=1)
        require(mixed.read_bytes() == before, 'stale proposals changed the project')

        frame = {'kind': 'frame_box', 'time_ms': 750, 'x': 0.1, 'y': 0.2,
                 'width': 0.3, 'height': 0.4}
        invalid_cases = [
            ('audio-frame-box', 'audio', frame, 'NR-LABEL-001'),
            ('image-frame-box', 'image', frame, 'NR-LABEL-001'),
            ('text-segment', 'text', {'kind': 'segment', 'start_ms': 0, 'end_ms': 1}, 'NR-LABEL-001'),
            ('frame-time-cap', 'video', {**frame, 'time_ms': 604800001}, 'NR-LABEL-001'),
            ('frame-geometry', 'video', {**frame, 'x': 0.9, 'width': 0.2}, 'NR-LABEL-001'),
            ('frame-negative-time', 'video', {**frame, 'time_ms': -1}, 'NR-LABEL-002'),
            ('frame-fractional-time', 'video', {**frame, 'time_ms': 1.5}, 'NR-LABEL-002'),
            ('audio-reversed', 'audio', {'kind': 'segment', 'start_ms': 500, 'end_ms': 100}, 'NR-LABEL-001'),
            ('audio-time-cap', 'audio', {'kind': 'segment', 'start_ms': 0, 'end_ms': 604800001}, 'NR-LABEL-001'),
        ]
        for case, kind, target, expected_code in invalid_cases:
            invalid = copy.deepcopy(json.loads(mixed.read_text(encoding='utf-8')))
            sample = next(sample for sample in invalid['samples'] if sample['kind'] == kind)
            sample['annotations'].append({'id': 'invalid-fixture', 'label': 'вопрос',
                                          'status': 'accepted', 'origin': 'human', 'target': target})
            invalid_path = scratch / f'invalid-{case}.json'
            invalid_path.write_text(json.dumps(invalid, ensure_ascii=False), encoding='utf-8')
            failure = command(['label', 'validate', invalid_path, '--json'], expected=1)
            diagnostic = json.loads(failure.stderr)
            require(diagnostic['code'] == expected_code, f'{case}: wrong validation error')
        records.append({'check': 'media_target_validation', 'status': 'passed',
                        'cases': [case for case, *_ in invalid_cases],
                        'time_bound': 'schema cap 7 days; backend does not decode media duration'})

        first_key = track['keyframes'][0]
        bad_key = lambda **changes: {**first_key, **changes}
        invalid_tracks = [
            ('track-on-audio', 'audio', track, 'NR-LABEL-001'),
            ('track-on-image', 'image', track, 'NR-LABEL-001'),
            ('track-on-text', 'text', track, 'NR-LABEL-001'),
            ('track-empty-period', 'video', {**track, 'end_ms': 500}, 'NR-LABEL-001'),
            ('track-time-cap', 'video', {**track, 'end_ms': 604800001}, 'NR-LABEL-001'),
            ('track-empty-keys', 'video', {**track, 'keyframes': []}, 'NR-LABEL-001'),
            ('track-key-before-period', 'video', {**track, 'keyframes': [bad_key(time_ms=499)]}, 'NR-LABEL-001'),
            ('track-key-after-period', 'video', {**track, 'keyframes': [bad_key(time_ms=2501)]}, 'NR-LABEL-001'),
            ('track-key-order', 'video', {**track, 'keyframes': [bad_key(time_ms=1500), first_key]}, 'NR-LABEL-001'),
            ('track-duplicate-time', 'video', {**track, 'keyframes': [first_key, first_key]}, 'NR-LABEL-001'),
            ('track-box-outside', 'video', {**track, 'keyframes': [bad_key(x=0.9, width=0.2)]}, 'NR-LABEL-001'),
            ('track-box-empty', 'video', {**track, 'keyframes': [bad_key(height=0)]}, 'NR-LABEL-001'),
            ('track-too-many-keys', 'video', {**track, 'keyframes': [bad_key(time_ms=500+i) for i in range(257)]}, 'NR-LABEL-001'),
            ('track-negative-time', 'video', {**track, 'start_ms': -1}, 'NR-LABEL-002'),
            ('track-fractional-key-time', 'video', {**track, 'keyframes': [bad_key(time_ms=750.5)]}, 'NR-LABEL-002'),
            ('track-unknown-key-field', 'video', {**track, 'keyframes': [bad_key(score=1)]}, 'NR-LABEL-002'),
            ('track-missing-key-field', 'video', {**track, 'keyframes': [{key: value for key, value in first_key.items() if key != 'height'}]}, 'NR-LABEL-002'),
        ]
        for case, kind, target, expected_code in invalid_tracks:
            invalid = copy.deepcopy(json.loads(mixed.read_text(encoding='utf-8')))
            sample = next(sample for sample in invalid['samples'] if sample['kind'] == kind)
            sample['annotations'].append({'id': 'invalid-track', 'label': 'вопрос',
                                          'status': 'accepted', 'origin': 'human', 'target': target})
            invalid_path = scratch / f'invalid-{case}.json'
            invalid_path.write_text(json.dumps(invalid, ensure_ascii=False), encoding='utf-8')
            diagnostic = json.loads(command(['label', 'validate', invalid_path, '--json'], expected=1).stderr)
            require(diagnostic['code'] == expected_code, f'{case}: wrong track validation diagnostic')
        records.append({'check': 'video_track_validation', 'status': 'passed',
                        'cases': [case for case, *_ in invalid_tracks],
                        'contract': 'video only; [start,end) visibility; inclusive endpoint anchors; <=256 ordered unique keyframes'})

        invalid_colors = ['red', '#abc', '#12345G', '#1234567', ' #123456', '#１２３４５６']
        for index, color in enumerate(invalid_colors):
            invalid = copy.deepcopy(json.loads(mixed.read_text(encoding='utf-8')))
            invalid['samples'][0]['annotations'][0]['color'] = color
            invalid_path = scratch / f'invalid-color-{index}.json'
            invalid_path.write_text(json.dumps(invalid, ensure_ascii=False), encoding='utf-8')
            failure = command(['label', 'validate', invalid_path, '--json'], expected=1)
            require(json.loads(failure.stderr)['code'] == 'NR-LABEL-001',
                    'invalid display color did not produce a validation diagnostic')
        records.append({'check': 'annotation_color_validation', 'status': 'passed',
                        'invalid': invalid_colors, 'format': '#RRGGBB ASCII hexadecimal'})

        server = subprocess.Popen([str(binary), 'label', 'serve', str(mixed)], cwd=scratch,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, encoding='utf-8')
        try:
            startup = queue.Queue()
            threading.Thread(target=lambda: startup.put(server.stdout.readline()), daemon=True).start()
            try:
                url = startup.get(timeout=20).strip()
            except queue.Empty:
                raise AssertionError('local studio did not print its URL within 20 seconds') from None
            parsed = urlsplit(url)
            require(parsed.hostname == '127.0.0.1' and parsed.fragment.startswith('token='),
                    f'local studio did not start: {url}')
            token = parsed.fragment.removeprefix('token=')

            def request(method, path, body=None, headers=None, authenticated=True):
                connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
                combined = {'Authorization': f'Bearer {token}'} if authenticated else {}
                combined.update(headers or {})
                if body is not None:
                    body = json.dumps(body, ensure_ascii=False).encode('utf-8')
                    combined['Content-Type'] = 'application/json'
                connection.request(method, path, body=body, headers=combined)
                response = connection.getresponse()
                payload = response.read()
                result = response.status, dict(response.getheaders()), payload
                connection.close()
                return result

            require(request('GET', '/api/project', authenticated=False)[0] == 401,
                    'private project does not require a token')
            require(request('GET', '/api/project', headers={'Host': 'outside.example'})[0] == 403,
                    'unexpected Host was accepted')
            require(request('GET', '/api/project', headers={'Origin': 'https://outside.example'})[0] == 403,
                    'cross-origin request was accepted')
            status, headers, payload = request('GET', '/api/project')
            require(status == 200 and 'ETag' in headers, 'project has no version hash')
            etag = headers['ETag']
            current = json.loads(payload)
            require(request('POST', '/api/project', current)[0] == 428,
                    'unversioned edits were accepted')
            modified = copy.deepcopy(current)
            modified['samples'][0]['text'] = 'changed source'
            require(request('POST', '/api/project', modified, {'If-Match': etag})[0] == 422,
                    'source edits were accepted by annotation endpoint')
            colored = copy.deepcopy(current)
            colored_audio = next(sample for sample in colored['samples'] if sample['kind'] == 'audio')
            prior_model = copy.deepcopy(colored_audio['annotations'][0])
            require(prior_model['status'] == 'proposed' and prior_model['origin'] == 'model',
                    'color fixture must begin as an unreviewed model proposal')
            chosen_color = '#aB36C0'
            colored_audio['annotations'][0]['color'] = chosen_color
            status, color_headers, _ = request('POST', '/api/project', colored, {'If-Match': etag})
            require(status == 200, 'per-annotation display color was not saved')
            current = json.loads(request('GET', '/api/project')[2])
            actual_model = next(sample for sample in current['samples'] if sample['kind'] == 'audio')['annotations'][0]
            require(actual_model == {**prior_model, 'color': chosen_color},
                    'changing only a color changed model provenance, review status or target')
            require('color' not in current['samples'][0]['annotations'][0],
                    'legacy annotation without color was rewritten with a new field')
            etag = color_headers['ETag']
            invalid = copy.deepcopy(current)
            invalid['samples'][0]['annotations'][0]['color'] = '#12ZZ90'
            require(request('POST', '/api/project', invalid, {'If-Match': etag})[0] == 422,
                    'HTTP annotation save accepted an invalid display color')
            require(request('GET', '/api/project')[1]['ETag'] == etag,
                    'rejected color edit changed project version')
            records.append({'check': 'annotation_color_http', 'status': 'passed',
                            'color': chosen_color,
                            'checks': ['mixed_case_preserved', 'model_proposal_metadata_unchanged',
                                       'legacy_color_omitted', 'invalid_color_rejected_without_write']})
            for sample in current['samples'][1:]:
                status, media_headers, data = request('GET', f"/asset/{sample['id']}",
                                                      headers={'Range': 'bytes=0-63'})
                require(status == 206 and len(data) == 64 and 'Content-Range' in media_headers,
                        'media range delivery failed')
                require(request('GET', f"/asset/{sample['id']}",
                                headers={'Range': 'bytes=999999999999-'})[0] == 416,
                        'out-of-range media request was accepted')
            audio_sample = next(sample for sample in current['samples'] if sample['kind'] == 'audio')
            audio_path = f"/asset/{audio_sample['id']}"
            audio_bytes = audio_fixture.read_bytes()
            status, audio_headers, data = request('HEAD', audio_path)
            require(status == 200 and data == b''
                    and audio_headers.get('Content-Length') == str(len(audio_bytes))
                    and 'Transfer-Encoding' not in audio_headers,
                    'audio HEAD must expose exact bounded size without chunked transfer')
            status, audio_headers, data = request('GET', audio_path, headers={'Range': 'bytes=0-63'})
            require(status == 206 and data == audio_bytes[:64]
                    and audio_headers['Content-Type'] == 'audio/wav'
                    and audio_headers['Content-Range'] == f'bytes 0-63/{len(audio_bytes)}',
                    'audio range MIME/content/length is wrong')
            status, audio_headers, data = request('GET', audio_path, headers={'Range': 'bytes=-16'})
            require(status == 206 and data == audio_bytes[-16:]
                    and audio_headers['Content-Range'] == f'bytes {len(audio_bytes)-16}-{len(audio_bytes)-1}/{len(audio_bytes)}',
                    'audio suffix range failed')

            for kind, target in [('audio', frame), ('video', {**frame, 'time_ms': 604800001})]:
                invalid = copy.deepcopy(current)
                sample = next(sample for sample in invalid['samples'] if sample['kind'] == kind)
                sample['annotations'].append({'id': 'invalid-http', 'label': 'вопрос',
                                              'status': 'accepted', 'origin': 'human', 'target': target})
                require(request('POST', '/api/project', invalid, {'If-Match': etag})[0] == 422,
                        'HTTP annotation save accepted invalid media target')
                require(request('GET', '/api/project')[1]['ETag'] == etag,
                        'rejected media edit changed project version')
            for invalid_target in ({**track, 'keyframes': []},
                                   {**track, 'keyframes': [bad_key(x=-0.1)]},
                                   {**track, 'keyframes': [bad_key(time_ms=2501)]}):
                invalid = copy.deepcopy(current)
                next(sample for sample in invalid['samples'] if sample['kind'] == 'video')['annotations'].append({
                    'id': 'invalid-track-http', 'label': 'вопрос', 'status': 'accepted',
                    'origin': 'human', 'target': invalid_target})
                require(request('POST', '/api/project', invalid, {'If-Match': etag})[0] == 422,
                        'HTTP annotation save accepted an invalid track')
                unchanged = request('GET', '/api/project')
                require(unchanged[1]['ETag'] == etag and json.loads(unchanged[2]) == current,
                        'rejected track edit changed the project or its version')

            edited = copy.deepcopy(current)
            edited['samples'][0]['annotations'][0]['status'] = 'accepted'
            text = edited['samples'][0]['text']
            start = len(text[:text.index('🧠')].encode('utf-8'))
            edited['samples'][0]['annotations'].append({
                'id': 'human-span', 'label': 'вопрос', 'status': 'accepted', 'origin': 'human',
                'target': {'kind': 'text_span', 'start': start, 'end': start + 4}})
            edited['samples'][1]['annotations'].append({
                'id': 'human-box', 'label': 'проблема', 'status': 'accepted', 'origin': 'human',
                'target': {'kind': 'box', 'x': 0.2, 'y': 0.2, 'width': 0.4, 'height': 0.5}})
            edited['samples'][2]['annotations'].append({
                'id': 'human-segment', 'label': 'вопрос', 'status': 'accepted', 'origin': 'human',
                'target': {'kind': 'segment', 'start_ms': 100, 'end_ms': 500}})
            edited_by_kind = {sample['kind']: sample for sample in edited['samples']}
            edited_by_kind['video']['annotations'].append({
                'id': 'human-frame-box', 'label': 'проблема', 'status': 'accepted', 'origin': 'human',
                'target': {**frame, 'time_ms': 1500}})
            next(annotation for annotation in edited_by_kind['video']['annotations']
                 if annotation['id'] == 'model-track')['status'] = 'accepted'
            endpoint_track = {**copy.deepcopy(track), 'start_ms': 2800, 'end_ms': 3500,
                              'keyframes': [bad_key(time_ms=3500)]}
            edited_by_kind['video']['annotations'].append({
                'id': 'human-track', 'label': 'вопрос', 'status': 'accepted', 'origin': 'human',
                'color': '#2B806C', 'target': endpoint_track})
            edited_by_kind['audio']['annotations'][0]['status'] = 'accepted'
            edited_by_kind['audio']['annotations'].append({
                'id': 'human-audio-segment', 'label': 'вопрос', 'status': 'accepted', 'origin': 'human',
                'target': {'kind': 'segment', 'start_ms': 1000, 'end_ms': 1750}})
            status, saved_headers, _ = request('POST', '/api/project', edited, {'If-Match': etag})
            require(status == 200 and saved_headers['ETag'] != etag, 'review decisions were not saved')
            require(request('POST', '/api/project', current, {'If-Match': etag})[0] == 409,
                    'stale editor overwrote a newer decision')
            reloaded = json.loads(request('GET', '/api/project')[2])
            require(reloaded == edited, 'save/reload changed annotation values')
            require(reloaded['samples'][0]['annotations'][0]['origin'] == 'model',
                    'accepting a model proposal erased its provenance')
            audio_reloaded = next(sample for sample in reloaded['samples'] if sample['kind'] == 'audio')
            require(audio_reloaded['annotations'][0]['origin'] == 'model'
                    and audio_reloaded['annotations'][0]['confidence'] == 0.25
                    and audio_reloaded['annotations'][0]['color'] == chosen_color,
                    'accepting audio proposal erased model provenance')
            accepted_track = next(annotation for sample in reloaded['samples'] if sample['kind'] == 'video'
                                  for annotation in sample['annotations'] if annotation['id'] == 'model-track')
            require(accepted_track == {**media_proposals[-1]['annotation'], 'status': 'accepted'},
                    'accepting a video track changed its anchors/color/model provenance')
            corrected_project = copy.deepcopy(reloaded)
            corrected_track = next(annotation for sample in corrected_project['samples'] if sample['kind'] == 'video'
                                   for annotation in sample['annotations'] if annotation['id'] == 'model-track')
            corrected_track['target']['keyframes'][0]['x'] = 0.12
            corrected_track['origin'] = 'human'
            corrected_track.pop('confidence')
            corrected_track.pop('producer')
            status, corrected_headers, _ = request('POST', '/api/project', corrected_project,
                                                    {'If-Match': saved_headers['ETag']})
            require(status == 200 and corrected_headers['ETag'] != saved_headers['ETag'],
                    'same-id keyframe correction was not saved')
            require(json.loads(request('GET', '/api/project')[2]) == corrected_project,
                    'track correction changed unrelated annotations or failed roundtrip')
            records.append({'check': 'video_track_http', 'status': 'passed',
                            'checks': ['proposals_not_autoaccepted', 'invalid_target_no_write',
                                       'accepted_model_metadata_preserved', 'inclusive_endpoint_anchor',
                                       'same_id_human_correction', 'full_project_roundtrip']})
            records.append({'check': 'local_annotation_http', 'status': 'passed',
                            'modalities': ['text_utf8_span', 'image_box', 'video_segment',
                                           'video_frame_box', 'video_track', 'audio_segment'],
                            'checks': ['auth', 'host', 'origin', 'etag', 'immutable_sources',
                                       'range_seek', 'audio_head_length', 'audio_mime_and_suffix_range',
                                       'invalid_media_save_rejected', 'review_save_reload',
                                       'stale_edit_rejected']})
        finally:
            server.terminate()
            server.communicate(timeout=10)

        exported = scratch / 'accepted.jsonl'
        command(['label', 'export', mixed, exported, '--json'])
        samples = [json.loads(line) for line in exported.read_text(encoding='utf-8').splitlines()]
        require(len(samples) == 4 and all(annotation['status'] == 'accepted'
                                         for sample in samples for annotation in sample['annotations']),
                'export is not accepted-only')
        require(all(Path(sample['asset']).is_absolute() for sample in samples if 'asset' in sample),
                'exported media paths depend on original manifest location')
        exported_by_kind = {sample['kind']: sample for sample in samples}
        require(any(annotation['target'] == {**frame, 'time_ms': 1500}
                    for annotation in exported_by_kind['video']['annotations']),
                'saved video frame box was not exported exactly')
        exported_tracks = {annotation['id']: annotation for annotation in exported_by_kind['video']['annotations']
                           if annotation['target']['kind'] == 'video_track'}
        require(exported_tracks == {'model-track': corrected_track, 'human-track':
                next(annotation for annotation in edited_by_kind['video']['annotations'] if annotation['id'] == 'human-track')},
                'export changed corrected track identity, keyframes, period, color or provenance')
        require(len(exported_by_kind['audio']['annotations']) == 2
                and all(annotation['target']['kind'] == 'segment'
                        for annotation in exported_by_kind['audio']['annotations']),
                'accepted audio segments were not exported')
        exported_model = next(annotation for annotation in exported_by_kind['audio']['annotations']
                              if annotation['id'] == 'model-audio')
        require(exported_model['color'] == chosen_color and exported_model['origin'] == 'model'
                and exported_model['producer'] == 'fixture@1' and exported_model['confidence'] == 0.25,
                'accepted-only export changed display color or model provenance')
        command(['label', 'validate', mixed, '--json'])

    require(hashlib.sha256(binary.read_bytes()).hexdigest() == binary_hash,
            'tested executable changed during the workflow')
    report = {'schema_version': 1, 'status': 'passed', 'scope': 'built binary data/weights/HTTP workflows',
              'binary_sha256': binary_hash, 'checks': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'passed', 'checks': len(records), 'report': str(args.output)}))


if __name__ == '__main__':
    main()
