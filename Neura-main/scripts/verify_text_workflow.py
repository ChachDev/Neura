"""Verify the actual CLI text workflow with independent numerical references.

Standard library only. The linear oracle applies only to the generated baseline,
not arbitrary user programs. Disposable .nr probes execute the saved predict
function to check the runtime's scores and MSE without parsing wrapper internals.
This is a correctness fixture, not a quality or performance benchmark.
"""

import argparse
import ast
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
FEATURES = 256
TRANSFORM = 'word-hash-l2-sha256-v1'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def word_features(text):
    # Independent fixture reference: Python Unicode alphanumerics and lowercase.
    # No claim that different Unicode database versions are interchangeable.
    tokens = []
    current = []
    for character in text:
        if character.isalnum():
            current.append(character)
        elif current:
            tokens.append(''.join(current))
            current = []
    if current:
        tokens.append(''.join(current))
    counts = [0] * FEATURES
    for token in tokens:
        counts[hashlib.sha256(token.lower().encode('utf-8')).digest()[0]] += 1
    norm = math.sqrt(sum(count * count for count in counts))
    return [f32(count / norm) if norm else 0.0 for count in counts]


def read_table(path, classes):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.reader(stream))
    require(rows[0] == [f'x{i}' for i in range(FEATURES)]
            + [f'y{i}' for i in range(classes)], 'Unexpected numeric CSV header')
    data = [[f32(float(value)) for value in row] for row in rows[1:]]
    require(all(len(row) == FEATURES + classes and all(map(math.isfinite, row))
                for row in data), 'Invalid generated numeric row')
    return [(row[:FEATURES], row[FEATURES:]) for row in data]


def read_weights(path, classes):
    """Read little-endian F32 safetensors directly, without backend libraries."""
    data = path.read_bytes()
    require(8 <= len(data) <= 64 * 1024 * 1024, 'Invalid weight file length')
    header_size = struct.unpack('<Q', data[:8])[0]
    require(2 <= header_size <= 1024 * 1024 and 8 + header_size <= len(data),
            'Invalid weight header bound')
    header = json.loads(data[8:8 + header_size])
    require(set(header) - {'__metadata__'} == {'tuple.0', 'tuple.1'},
            'Baseline weight structure changed')
    payload = memoryview(data)[8 + header_size:]
    result = []
    intervals = []
    for key, shape in [('tuple.0', [FEATURES, classes]), ('tuple.1', [classes])]:
        tensor = header[key]
        require(tensor['dtype'] == 'F32' and tensor['shape'] == shape,
                f'Unexpected {key} dtype/shape')
        begin, end = tensor['data_offsets']
        count = math.prod(shape)
        require(0 <= begin <= end <= len(payload) and end - begin == count * 4,
                'Invalid safetensors payload offsets')
        intervals.append((begin, end))
        values = list(struct.unpack(f'<{count}f', payload[begin:end]))
        require(all(map(math.isfinite, values)), 'Nonfinite saved baseline weights')
        result.append(values)
    require(sorted(intervals)[0][1] <= sorted(intervals)[1][0], 'Overlapping weights')
    return result


def scores_for(features, weights, classes, offset=None):
    matrix, bias = weights
    return [math.fsum(features[i] * matrix[i * classes + c]
                      for i in range(FEATURES)) + bias[c]
            + (offset[c] if offset else 0.0) for c in range(classes)]


def argmax(values):
    require(values and all(map(math.isfinite, values)), 'Nonfinite reference scores')
    return max(range(len(values)), key=values.__getitem__)


def reference_metrics(table, weights, classes, majority, offset=None):
    confusion = [[0] * classes for _ in range(classes)]
    correct = majority_correct = 0
    squared = []
    all_scores = []
    for features, target in table:
        scores = scores_for(features, weights, classes, offset)
        predicted, actual = argmax(scores), argmax(target)
        correct += predicted == actual
        majority_correct += majority == actual
        confusion[actual][predicted] += 1
        squared.extend((score - expected) ** 2 for score, expected in zip(scores, target))
        all_scores.extend(scores)
    rows = len(table)
    return ({'rows': rows, 'correct': correct, 'accuracy': correct / rows,
             'majority_correct': majority_correct, 'majority_accuracy': majority_correct / rows,
             'confusion': confusion}, math.fsum(squared) / len(squared), all_scores)


def compare_metrics(actual, expected):
    for name, value in expected.items():
        if isinstance(value, float):
            require(math.isclose(actual[name], value, rel_tol=0, abs_tol=1e-12),
                    f'Metric {name}: {actual[name]} != {value}')
        else:
            require(actual[name] == value, f'Metric {name} differs from independent reference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'dist/neura.exe')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/results/text-workflow.json')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    sources = [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'rust-toolchain.toml']
    sources += sorted((ROOT / 'crates').glob('*/src/*.rs'))
    sources += sorted((ROOT / 'examples/text_classification').glob('*.json'))
    source_hashes = {path.relative_to(ROOT).as_posix(): file_sha(path) for path in sources}
    report = {
        'schema_version': 1, 'status': 'running',
        'scope': 'Real CLI generated-baseline correctness, snapshots, and reviewable proposals. '
                 'Not a real-world quality, user-convenience, performance, resume or GPU benchmark.',
        'binary': {'path': binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT)
                   else binary.name, 'sha256': file_sha(binary)},
        'test_file': {'path': 'scripts/verify_text_workflow.py', 'sha256': file_sha(Path(__file__))},
        'source_sha256': source_hashes,
        'environment': {'platform': platform.platform(), 'python_version': platform.python_version(),
                        'python_unicode_version': unicodedata.unidata_version},
        'oracle': {'one_update_atol': 1e-6, 'score_and_mse_atol': 2e-6,
                   'weights': 'independent struct-based F32 safetensors decoding',
                   'features': 'SHA256 word-hash L2, independent Python fixture reference',
                   'model': 'generated linear MSE/SGD only; separate explicit offset edit fixture'},
        'assertions': [], 'commands': [],
    }

    def passed(name, **details):
        report['assertions'].append({'name': name, 'status': 'passed', **details})
        print('PASS ' + name, flush=True)

    try:
        (ROOT / 'target').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='text-workflow-verify-', dir=ROOT / 'target') as temporary:
            stage = Path(temporary)

            def clean(value):
                if isinstance(value, str):
                    return value.replace(str(stage), '${STAGE}').replace(str(ROOT), '${WORKSPACE}')
                if isinstance(value, list):
                    return [clean(item) for item in value]
                if isinstance(value, dict):
                    return {key: clean(item) for key, item in value.items()}
                return value

            def command(arguments, success=True, json_output=True):
                arguments = list(map(str, arguments))
                if json_output:
                    arguments.append('--json')
                result = subprocess.run([str(binary), *arguments], cwd=stage, capture_output=True,
                                        text=True, encoding='utf-8', timeout=45)
                report['commands'].append({'arguments': clean(arguments), 'exit_code': result.returncode})
                require(result.returncode in (0, 1, 2), 'CLI crashed or returned an internal failure')
                require((result.returncode == 0) == success,
                        clean(f'{arguments}: exit {result.returncode}: {result.stdout} {result.stderr}'))
                if not success:
                    diagnostic = json.loads(result.stderr)
                    require(diagnostic.get('message_type') == 'diagnostic', 'Missing failure diagnostic')
                    return diagnostic
                if json_output:
                    return json.loads(result.stdout)
                return result.stdout

            def prepare(project, destination, epochs=20, batch=16):
                return command(['text', 'prepare', project, destination, '--recipe', 'sgd', '--epochs', epochs,
                                '--batch', batch, '--lr', '0.25'])

            def tree_hashes(directory):
                return {path.relative_to(directory).as_posix(): file_sha(path)
                        for path in sorted(directory.rglob('*')) if path.is_file()}

            labeled = ROOT / 'examples/text_classification/labeled.json'
            unlabeled = ROOT / 'examples/text_classification/unlabeled.json'
            project = read_json(labeled)
            original_sources = {labeled: file_sha(labeled), unlabeled: file_sha(unlabeled)}
            prepared, prepared_copy = stage / 'prepared', stage / 'prepared-copy'
            result = prepare(labeled, prepared)
            require(result['message_type'] == 'text_prepared', 'Unexpected prepare response')
            manifest = read_json(prepared / 'manifest.json')
            settings = read_json(prepared / 'settings.json')
            require(settings['preparation_binary_sha256'] == report['binary']['sha256'],
                    'Preparation did not pin the executing binary')
            classes = manifest['classes']
            count = len(classes)
            require(count == 3 and manifest['feature_count'] == FEATURES
                    and manifest['transform_version'] == TRANSFORM, 'Wrong baseline contract')
            prepare(labeled, prepared_copy)
            require(tree_hashes(prepared) == tree_hashes(prepared_copy), 'Prepare is not byte deterministic')
            passed('prepare is byte-deterministic for the same project and settings',
                   prepared_sha256=tree_hashes(prepared))

            by_sample = {sample['id']: sample for sample in project['samples']}
            tables = {}
            content_splits = {}
            for split in ['train', 'validation', 'test']:
                path = prepared / f'{split}.csv'
                require(file_sha(path) == manifest['files'][f'{split}_sha256'], 'CSV digest mismatch')
                table = read_table(path, count)
                tables[split] = table
                refs = [row for row in manifest['rows'] if row['split'] == split]
                require(len(table) == len(refs) == manifest['counts'][f'{split}_rows'], 'Row count drift')
                for index, ((features, target), row) in enumerate(zip(table, refs), 1):
                    sample = by_sample[row['sample_id']]
                    accepted = [ann for ann in sample['annotations']
                                if ann['status'] == 'accepted' and ann['target']['kind'] == 'class']
                    require(len(accepted) == 1 and accepted[0]['id'] == row['annotation_id'],
                            'A CSV row is not backed by exactly one accepted annotation')
                    require(row['row_index'] == index
                            and row['content_sha256'] == sha(sample['text'].encode('utf-8')),
                            'CSV provenance mismatch')
                    require(features == word_features(sample['text']), 'Feature transform differs from reference')
                    expected_target = [float(label == accepted[0]['label']) for label in classes]
                    require(target == expected_target, 'Wrong target class projection')
                    prior = content_splits.setdefault(row['content_sha256'], split)
                    require(prior == split, 'Identical content leaked across dataset splits')
            train_counts = [sum(argmax(target) == i for _, target in tables['train']) for i in range(count)]
            majority = argmax(train_counts)
            require(manifest['majority_class_index'] == majority, 'Majority used held-out targets')
            passed('CSV hashes, every accepted row, features, class order and duplicate split boundary match reference',
                   rows={key: len(value) for key, value in tables.items()}, majority_class=classes[majority])

            mixed = copy.deepcopy(project)
            duplicate = copy.deepcopy(mixed['samples'][0])
            duplicate['id'] = 'verify-duplicate'
            duplicate['annotations'][0]['id'] = 'verify-duplicate-label'
            mixed['samples'].append(duplicate)
            for identifier, text, annotations in [
                ('verify-unlabeled', 'Unlabeled text', []),
                ('verify-no-tokens', '!!! ...', [copy.deepcopy(project['samples'][0]['annotations'][0])]),
                ('verify-ambiguous', 'Ambiguous accepted text', [copy.deepcopy(project['samples'][0]['annotations'][0]),
                                                             copy.deepcopy(project['samples'][1]['annotations'][0])]),
            ]:
                for i, annotation in enumerate(annotations):
                    annotation['id'] = f'{identifier}-label-{i}'
                mixed['samples'].append({'id': identifier, 'kind': 'text', 'text': text,
                                         'sha256': sha(text.encode('utf-8')), 'annotations': annotations})
            mixed['samples'].append({'id': 'verify-image', 'kind': 'image', 'asset': 'not-opened.png',
                                     'sha256': '0' * 64, 'annotations': []})
            mixed_path = stage / 'mixed.json'
            write_json(mixed_path, mixed)
            prepare(mixed_path, stage / 'mixed-prepared')
            mixed_manifest = read_json(stage / 'mixed-prepared/manifest.json')
            excluded = {item['sample_id']: item['reason'] for item in mixed_manifest['exclusions']}
            require(excluded == {'verify-unlabeled': 'no_accepted_class', 'verify-no-tokens': 'no_tokens',
                                 'verify-ambiguous': 'ambiguous_class', 'verify-image': 'non_text'},
                    'Missing or incorrect exclusion reasons')
            duplicate_rows = [row for row in mixed_manifest['rows']
                              if row['content_sha256'] == duplicate['sha256']]
            require(len(duplicate_rows) == 2 and len({row['split'] for row in duplicate_rows}) == 1,
                    'Duplicate content was not grouped')
            passed('CLI reports every exclusion and keeps duplicated accepted text in one split',
                   exclusions=excluded)

            one_prepared, one_run = stage / 'one-prepared', stage / 'one-run'
            prepare(labeled, one_prepared, epochs=1, batch=64)
            one_table = read_table(one_prepared / 'train.csv', count)
            require(0 < len(one_table) <= 64, 'One-update fixture no longer fits one batch')
            one_result = command(['text', 'train', one_prepared, one_run])
            one_weights = read_weights(one_run / 'model.safetensors', count)
            scale = 2 * 0.25 / (len(one_table) * count)
            expected_matrix = [scale * math.fsum(x[i] * y[c] for x, y in one_table)
                               for i in range(FEATURES) for c in range(count)]
            expected_bias = [scale * sum(y[c] for _, y in one_table) for c in range(count)]
            errors = [abs(a - b) for actual, expected in zip(one_weights, [expected_matrix, expected_bias])
                      for a, b in zip(actual, expected)]
            require(max(errors) <= 1e-6, 'Actual .nr SGD update differs from independent analytic gradient')
            passed('one actual Neura SGD update matches every W and bias element',
                   elements=len(errors), max_abs_error=max(errors), atol=1e-6,
                   rows=len(one_table), weight_sha256=file_sha(one_run / 'model.safetensors'))

            run_path = stage / 'run'
            trained = command(['text', 'train', prepared, run_path])
            receipt = read_json(run_path / 'run.json')
            weights = read_weights(run_path / 'model.safetensors', count)
            require(trained['message_type'] == 'text_trained' and trained['test_evaluated'] is False,
                    'Training unexpectedly selected or evaluated the test split')
            require(receipt['program_edited'] is False
                    and receipt['generation_settings'] == settings
                    and receipt['runtime_binary_sha256'] == report['binary']['sha256'],
                    'Wrong training snapshot settings or binary')
            for name, fingerprint in receipt['files'].items():
                require(file_sha(run_path / name) == fingerprint, f'Run snapshot drift: {name}')
            require(receipt['files']['main.nr'] == file_sha(prepared / 'main.nr'),
                    'Run does not contain the chosen Neura source')
            passed('training snapshots actual Neura code, tables, settings and weights without evaluating test',
                   run_id=receipt['run_id'], weight_sha256=file_sha(run_path / 'model.safetensors'))

            train_expected, train_mse, _ = reference_metrics(tables['train'], weights, count, majority)
            compare_metrics(trained['train'], train_expected)
            compare_metrics(receipt['train_metrics'], train_expected)
            require(train_mse < 1.0 / count, 'The baseline did not reduce training MSE from zero initialization')
            passed('training metrics match independent saved-weight scores and MSE decreases',
                   metrics=train_expected, mse=train_mse, zero_init_mse=1.0 / count)

            validation_expected, validation_mse, _ = reference_metrics(tables['validation'], weights, count, majority)
            compare_metrics(trained['validation'], validation_expected)
            compare_metrics(receipt['validation_metrics'], validation_expected)
            validation = command(['text', 'evaluate', run_path, '--split', 'validation'])
            compare_metrics(validation['metrics'], validation_expected)
            passed('validation accuracy and confusion match independent reference',
                   metrics=validation_expected, mse=validation_mse)

            test_expected, test_mse, test_scores = reference_metrics(tables['test'], weights, count, majority)
            evaluated = command(['text', 'evaluate', run_path, '--split', 'test'])
            compare_metrics(evaluated['metrics'], test_expected)
            require(evaluated['classes'] == classes and evaluated['majority_class'] == classes[majority]
                    and evaluated['scores_are_probabilities'] is False, 'Wrong evaluation interpretation')
            require(test_expected['accuracy'] > test_expected['majority_accuracy'],
                    'Synthetic held-out fixture did not beat its training-majority baseline')
            passed('held-out test accuracy and confusion match reference and beat the synthetic majority baseline',
                   metrics=test_expected, mse=test_mse,
                   limitation='Small synthetic fixture, not measured generalization on user data')

            def actual_scores(directory, split, table, oracle_scores, oracle_mse):
                probe = stage / f'probe-{directory.name}-{split}'
                probe.mkdir()
                shutil.copyfile(directory / 'model.safetensors', probe / 'model.safetensors')
                shutil.copyfile(directory / f'{split}.csv', probe / 'probe.csv')
                code = (directory / 'main.nr').read_text(encoding='utf-8')
                code, replacements = re.subn(r'(?m)^fn main\(\) -> unit:', 'fn original_training_main() -> unit:', code)
                require(replacements == 1, 'Generated program has no unique training entry')
                feature_columns = ','.join(f'x{i}' for i in range(FEATURES))
                target_columns = ','.join(f'y{i}' for i in range(count))
                code += (f'\nfn main() -> unit:\n    let data = csv_batches("probe.csv", "{feature_columns}", "{target_columns}", 16)\n'
                         '    for batch in data:\n        let (x, y) = batch\n        let scores = predict(x)\n'
                         '        print(scores)\n        print(item(mse(scores, y)))\n')
                (probe / 'main.nr').write_bytes(code.encode('utf-8'))
                output = command(['run', probe], json_output=False)
                lines = output.splitlines()
                actual = []
                weighted_mse = 0.0
                seen = 0
                require(len(lines) % 2 == 0, 'Unexpected raw prediction probe output')
                for index in range(0, len(lines), 2):
                    match = re.fullmatch(r'Tensor\(shape=(\[.*?\]), values=(\[.*\])\)', lines[index])
                    require(match is not None, 'Actual predict did not expose the bounded score tensor')
                    shape = ast.literal_eval(match.group(1))
                    values = ast.literal_eval(match.group(2))
                    require(len(shape) == 2 and shape[1] == count and len(values) == math.prod(shape),
                            'Wrong actual prediction dimensions')
                    actual.extend(values)
                    seen += shape[0]
                    weighted_mse += float(lines[index + 1]) * shape[0]
                require(seen == len(table) and len(actual) == len(oracle_scores), 'Prediction rows lost')
                error = max(abs(a - b) for a, b in zip(actual, oracle_scores))
                require(error <= 2e-6,
                        f'Actual .nr predict scores differ from saved-weight oracle: max abs {error}')
                require(abs(weighted_mse / seen - oracle_mse) <= 2e-6,
                        'Actual Neura MSE differs from independent reference')
                return error, weighted_mse / seen

            score_error, actual_mse = actual_scores(run_path, 'test', tables['test'], test_scores, test_mse)
            passed('ordinary .nr predict and MSE match every independent held-out score',
                   scores=len(test_scores), max_abs_error=score_error, actual_mse=actual_mse)

            target = stage / 'target.json'
            shutil.copyfile(unlabeled, target)
            target_before = target.read_bytes()
            target_project = read_json(target)
            proposals = stage / 'proposals.jsonl'
            suggested = command(['text', 'suggest', run_path, target, proposals])
            require(target.read_bytes() == target_before, 'Suggest modified the target project')
            lines = [json.loads(line) for line in proposals.read_text(encoding='utf-8').splitlines()]
            require(suggested['proposed'] == len(lines) == len(target_project['samples'])
                    and suggested['imported'] is False, 'Unexpected suggestion population')
            predictions = {}
            for sample, proposal in zip(target_project['samples'], lines):
                predicted = classes[argmax(scores_for(word_features(sample['text']), weights, count))]
                annotation = proposal['annotation']
                require(proposal['sample_id'] == sample['id']
                        and proposal['source_sha256'] == sample['sha256']
                        and annotation['label'] == predicted and annotation['target'] == {'kind': 'class'}
                        and annotation['status'] == 'proposed' and annotation['origin'] == 'model'
                        and 'confidence' not in annotation
                        and annotation['producer'] == 'neura-text@' + receipt['run_id'],
                        'Suggestion differs from independent transform/weights or provenance contract')
                predictions[sample['id']] = predicted
            passed('proposals match independently hashed texts and saved-weight argmax without target mutation or fake confidence',
                   predictions=predictions, proposals_sha256=file_sha(proposals))

            another = stage / 'proposals-again.jsonl'
            command(['text', 'suggest', run_path, target, another])
            require(another.read_bytes() == proposals.read_bytes(), 'Suggestions are not byte deterministic')
            command(['label', 'import-proposals', target, proposals])
            imported = target.read_bytes()
            imported_project = read_json(target)
            for original, current in zip(target_project['samples'], imported_project['samples']):
                require({k: v for k, v in current.items() if k != 'annotations'}
                        == {k: v for k, v in original.items() if k != 'annotations'}, 'Import changed source identity')
                require(len(current['annotations']) == 1 and current['annotations'][0]['status'] == 'proposed',
                        'Imported label was silently accepted')
            command(['label', 'import-proposals', target, proposals])
            require(target.read_bytes() == imported, 'Reimport is not idempotent')
            passed('suggestions are deterministic and existing label import is reviewable and idempotent')

            reviewed = copy.deepcopy(imported_project)
            reviewed['samples'][0]['annotations'][0]['status'] = 'rejected'
            reviewed_path = stage / 'reviewed.json'
            write_json(reviewed_path, reviewed)
            reviewed_before = reviewed_path.read_bytes()
            replay_path = stage / 'reviewed-replay.jsonl'
            replay = command(['text', 'suggest', run_path, reviewed_path, replay_path])
            require(replay['proposed'] == 0 and replay['skipped'] == len(reviewed['samples'])
                    and replay_path.read_bytes() == b'' and reviewed_path.read_bytes() == reviewed_before,
                    'The same run revived or duplicated an existing reviewed proposal')
            passed('same-run suggestions do not revive rejected or duplicate existing proposal IDs')

            reordered = copy.deepcopy(target_project)
            reordered['classes'].reverse()
            reordered_path = stage / 'reordered.json'
            write_json(reordered_path, reordered)
            reordered_proposals = stage / 'reordered-proposals.jsonl'
            command(['text', 'suggest', run_path, reordered_path, reordered_proposals])
            require(reordered_proposals.read_bytes() == proposals.read_bytes(),
                    'Target display order changed the saved model class mapping')
            passed('target class reordering preserves the trained class-to-score mapping')

            accepted = copy.deepcopy(target_project)
            accepted['samples'][0]['annotations'].append({'id': 'keep-accepted', 'label': classes[0],
                'status': 'accepted', 'origin': 'human', 'color': '#aB12Cd', 'target': {'kind': 'class'}})
            accepted_path = stage / 'accepted.json'
            write_json(accepted_path, accepted)
            accepted_before = accepted_path.read_bytes()
            skipped_file = stage / 'skipped-proposals.jsonl'
            skipped = command(['text', 'suggest', run_path, accepted_path, skipped_file])
            require(skipped['proposed'] == len(target_project['samples']) - 1 and skipped['skipped'] == 1,
                    'An accepted whole-text label was proposed again')
            require(accepted_path.read_bytes() == accepted_before, 'Suggest altered accepted provenance')
            passed('accepted labels are skipped with exact target/provenance preservation')

            before_prepared, before_run, before_proposals = tree_hashes(prepared), tree_hashes(run_path), proposals.read_bytes()
            command(['text', 'prepare', labeled, prepared], success=False)
            command(['text', 'train', prepared, run_path], success=False)
            command(['text', 'suggest', run_path, target, proposals], success=False)
            require(tree_hashes(prepared) == before_prepared and tree_hashes(run_path) == before_run
                    and proposals.read_bytes() == before_proposals, 'No-overwrite failure mutated an artifact')
            passed('prepare, train and suggest refuse existing destinations without changing them')

            bad_csv = stage / 'bad-csv'
            shutil.copytree(prepared, bad_csv)
            with (bad_csv / 'train.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.reader(stream))
            rows[1][0] = str(float(rows[1][0]) + 0.125)
            with (bad_csv / 'train.csv').open('w', encoding='utf-8', newline='') as stream:
                csv.writer(stream, lineterminator='\n').writerows(rows)
            diagnostic = command(['text', 'train', bad_csv, stage / 'must-not-publish-csv'], success=False)
            require(diagnostic['code'] == 'NR-TEXT-107' and not (stage / 'must-not-publish-csv').exists(),
                    'Changed training CSV was accepted or published')
            passed('prepared CSV fingerprint drift is rejected before a run is published')

            drift_codes = {}
            for name in ['main.nr', 'model.safetensors']:
                directory = stage / ('drift-' + name.replace('.', '-'))
                shutil.copytree(run_path, directory)
                path = directory / name
                data = bytearray(path.read_bytes())
                data[-1] ^= 1
                path.write_bytes(data)
                diagnostic = command(['text', 'evaluate', directory], success=False)
                require(diagnostic['code'] == 'NR-TEXT-107', 'Run drift was not caught by fingerprint validation')
                drift_codes[name] = diagnostic['code']
            passed('saved code and weight drift are independently rejected', diagnostic_codes=drift_codes)

            malformed = stage / 'malformed-settings'
            shutil.copytree(prepared, malformed)
            bad_settings = read_json(malformed / 'settings.json')
            bad_settings['batch'] = 0
            write_json(malformed / 'settings.json', bad_settings)
            command(['text', 'train', malformed, stage / 'must-not-publish-settings'], success=False)
            require(not (stage / 'must-not-publish-settings').exists(), 'Invalid settings published a run')
            for flag, value in [('--epochs', '0'), ('--batch', '0'), ('--lr', 'NaN'),
                                ('--validation-percent', '0')]:
                destination = stage / ('invalid-' + flag[2:])
                command(['text', 'prepare', labeled, destination, flag, value], success=False)
                require(not destination.exists(), 'Invalid options published a dataset')
            passed('malformed settings and invalid epoch, batch, learning-rate and split options refuse publication')

            stale = copy.deepcopy(target_project)
            stale['samples'][0]['text'] += ' changed'
            stale_path = stage / 'stale.json'
            write_json(stale_path, stale)
            command(['text', 'suggest', run_path, stale_path, stage / 'must-not-publish-stale'], success=False)
            require(not (stage / 'must-not-publish-stale').exists(), 'Stale source produced proposals')
            stale['samples'][0]['sha256'] = sha(stale['samples'][0]['text'].encode('utf-8'))
            write_json(stale_path, stale)
            stale_before = stale_path.read_bytes()
            command(['label', 'import-proposals', stale_path, proposals], success=False)
            require(stale_path.read_bytes() == stale_before, 'Old proposals mutated a changed source project')
            passed('stale inline sources and proposals for a prior source hash are rejected without mutation')

            wrong_classes = copy.deepcopy(target_project)
            wrong_classes['classes'][0] = 'incompatible-class'
            wrong_path = stage / 'wrong-classes.json'
            write_json(wrong_path, wrong_classes)
            diagnostic = command(['text', 'suggest', run_path, wrong_path, stage / 'must-not-publish-classes'], success=False)
            require(diagnostic['code'] == 'NR-TEXT-112'
                    and not (stage / 'must-not-publish-classes').exists(), 'Class mismatch was accepted')
            passed('incompatible target class sets are rejected without output')

            edited_prepared, edited_run = stage / 'edited-prepared', stage / 'edited-run'
            shutil.copytree(one_prepared, edited_prepared)
            code_path = edited_prepared / 'main.nr'
            code = code_path.read_text(encoding='utf-8')
            original = '    return x @ p[0] + p[1]\n'
            require(code.count(original) == 1, 'Generated baseline changed; update the explicit edit fixture')
            # A unit-scale offset still dominates this explicit fixture while
            # keeping its f32 rounding within the declared absolute tolerance.
            offset = [0.0, 0.0, 3.0]
            code = code.replace(original, original.rstrip('\n') + f' + tensor({json.dumps(offset)})\n')
            code_path.write_bytes(code.encode('utf-8'))
            edited = command(['text', 'train', edited_prepared, edited_run])
            require(edited['program_edited'] is True, 'User-edited code was not recorded')
            edited_weights = read_weights(edited_run / 'model.safetensors', count)
            edited_table = read_table(edited_run / 'test.csv', count)
            edited_metrics, edited_mse, edited_scores = reference_metrics(edited_table, edited_weights, count, majority, offset)
            compare_metrics(command(['text', 'evaluate', edited_run])['metrics'], edited_metrics)
            error, _ = actual_scores(edited_run, 'test', edited_table, edited_scores, edited_mse)
            edited_proposals = stage / 'edited-proposals.jsonl'
            command(['text', 'suggest', edited_run, reordered_path, edited_proposals])
            changed = [json.loads(line) for line in edited_proposals.read_text(encoding='utf-8').splitlines()]
            require(all(line['annotation']['label'] == classes[2] for line in changed)
                    and any(label != classes[2] for label in predictions.values()),
                    'Edited forward did not control actual inference/proposals')
            passed('editing ordinary Neura forward changes actual training, predict, metrics and proposals',
                   explicit_fixture_offset=offset, max_abs_score_error=error,
                   program_edited=True, limitation='Known explicit fixture, not a generic Python model executor')

            require(all(file_sha(path) == fingerprint for path, fingerprint in original_sources.items()),
                    'A source example was modified')
            require(file_sha(binary) == report['binary']['sha256'], 'Executable changed during verification')
            changed = [path for path, fingerprint in source_hashes.items()
                       if file_sha(ROOT / path) != fingerprint]
            require(not changed,
                    f'Source code changed during verification: {changed}; rerun against a coherent snapshot')
            require(file_sha(Path(__file__)) == report['test_file']['sha256'],
                    'Verification script changed during execution')
            passed('original source fixtures, binary and implementation snapshot remain unchanged')
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error).replace(str(ROOT), '${WORKSPACE}')
        raise
    finally:
        report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['count'] = len(report['assertions'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
        print(json.dumps({'status': report['status'], 'count': report['count'], 'report': str(args.output)}))


if __name__ == '__main__':
    main()
