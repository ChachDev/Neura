// Focused regressions execute actual HTML transaction/validation/Undo helpers.
// No DOM rendering, browser or mirror implementation of class edits is used.
// node tests/labeling_configuration_helpers.mjs [optional.html] [--output report.json]
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

let sourceArgument, output;
for (let index = 2; index < process.argv.length; index++) {
  const argument = process.argv[index];
  if (argument === '--output') {
    assert.ok(!output && process.argv[index + 1] && !process.argv[index + 1].startsWith('--'));
    output = resolve(process.argv[++index]);
  } else {
    assert.ok(!sourceArgument && !argument.startsWith('--'));
    sourceArgument = argument;
  }
}
const repoRoot = fileURLToPath(new URL('../', import.meta.url));
const sourcePath = sourceArgument ? resolve(sourceArgument) : fileURLToPath(new URL('../crates/neura-cli/assets/label-studio.html', import.meta.url));
const sourceBytes = readFileSync(sourcePath), html = sourceBytes.toString('utf8');
function section(startName, endName) {
  const start = html.indexOf(`function ${startName}(`), end = html.indexOf(`function ${endName}(`, start);
  assert.ok(start >= 0 && end > start, `Actual helper section ${startName} must exist`);
  return html.slice(start, end);
}
const toolDeclaration = html.match(/^const KIND_TOOLS=.*;$/m)?.[0];
assert.ok(toolDeclaration, 'Use the actual modality/tool definition');
const actualHelpers = [
  toolDeclaration,
  section('canonicalLabeling', 'effectiveProfile'),
  section('classUseCount', 'configurationError'),
  section('validateConfigurationValue', 'afterConfigurationChange'),
  section('applyConfigurationDraft', 'renderDatasetInstructions'),
  section('undo', 'addAnnotation'),
].join('\n');
new vm.Script(actualHelpers, { filename: 'actual-label-studio-configuration.js' });
const CAP = 8 * 1024 * 1024;
const plain = value => JSON.parse(JSON.stringify(value));
const bytes = value => Buffer.byteLength(JSON.stringify(value));
const prettyBytes = value => Buffer.byteLength(JSON.stringify(value, null, 2) + '\n');
const hash = text => createHash('sha256').update(text).digest('hex');

function harness(project, rows, instructions = project.labeling?.instructions || '') {
  const errors = [], announcements = [];
  let closed = 0;
  const context = vm.createContext({
    project, saving: false, encoder: new TextEncoder(), clone: value => structuredClone(value),
    configurationDraft: { name: project.name, rows, instructions, profiles: [], preferredLabel: null },
    history: [], future: [], HISTORY_LIMIT: 50,
    configurationError: message => errors.push(message), announce: message => announcements.push(message),
    $: id => id === 'configuration-name' ? { value: project.name } : { close() { closed++; } },
    afterConfigurationChange() {}, cancelRangeHold() {}, cancelObjectGesture() {}, cancelTrackPeriodGesture() {}, cancelTimelineGesture() {},
  });
  vm.runInContext(actualHelpers, context, { filename: 'actual-label-studio-configuration.js' });
  return { context, errors, announcements, closed: () => closed };
}
function projectWithClasses(classes = ['a']) {
  return {
    schema_version: 1, name: 'Dataset', classes: [...classes],
    labeling: { class_settings: classes.map(label => ({ label, color: '#ffffff' })) },
    samples: [],
  };
}
const row = (originalLabel, label = originalLabel) => ({ originalLabel, label, color: '#ffffff', description: '' });
function expectRejectedWithoutMutation(h, before) {
  const history = JSON.stringify(h.context.history), future = JSON.stringify(h.context.future);
  assert.equal(h.context.applyConfigurationDraft(), false);
  assert.equal(JSON.stringify(h.context.project), before, 'Rejected transaction must not mutate annotations or metadata');
  assert.equal(JSON.stringify(h.context.history), history, 'Rejected transaction must not add Undo history');
  assert.equal(JSON.stringify(h.context.future), future, 'Rejected transaction must not clear Redo history');
  assert.equal(h.closed(), 0, 'Rejected settings must remain open for correction');
  assert.ok(h.errors.length > 0, 'The rejected transaction must explain its size error');
}

function prospectiveRenamedLabelsAreBudgetedBeforeMutation() {
  const project = projectWithClasses();
  project.samples = Array.from({ length: 600 }, (_, sample) => ({
    id: `row-${sample}`, kind: 'text', text: 'hi', sha256: hash('hi'),
    annotations: Array.from({ length: 50 }, (_, annotation) => ({
      id: `a${annotation}`, label: 'a', status: 'accepted', origin: 'human', target: { kind: 'class' },
    })),
  }));
  const newLabel = '"'.repeat(128), before = JSON.stringify(project);
  assert.ok(bytes(project) < CAP && prettyBytes(project) < CAP, 'Original fixture must fit both serialization budgets');
  const h = harness(project, [row('a', newLabel)]);
  h.context.future.push({ label: 'existing redo witness' });
  // Independent prospective fixture is constructed from the intended outcome,
  // rather than calling the implementation's rename or size helper.
  const expected = plain(project); expected.classes = [newLabel]; expected.labeling.class_settings[0].label = newLabel;
  for (const sample of expected.samples) for (const annotation of sample.annotations) annotation.label = newLabel;
  assert.ok(bytes(expected) > CAP, 'Long escaped labels must make the intended result exceed the compact limit');
  expectRejectedWithoutMutation(h, before);
  return { annotations: 30000, original_compact_bytes: bytes(project), prospective_compact_bytes: bytes(expected) };
}

function prettySaveOverflowIsRejectedEvenWhenRequestFits() {
  const project = projectWithClasses();
  project.samples = Array.from({ length: 32 }, (_, sample) => ({ id: `row-${sample}`, kind: 'text', text: '', sha256: hash(''), annotations: [] }));
  const textLength = Math.floor((CAP - 1024 - prettyBytes(project)) / project.samples.length);
  assert.ok(textLength > 0 && textLength <= 262144);
  const text = 'a'.repeat(textLength);
  for (const sample of project.samples) { sample.text = text; sample.sha256 = hash(text); }
  assert.ok(prettyBytes(project) < CAP, 'Original pretty project must be saveable');
  const instructions = 'z'.repeat(2048), expected = plain(project); expected.labeling.instructions = instructions;
  assert.ok(bytes(expected) < CAP, 'The request must fit the compact HTTP body limit');
  assert.ok(prettyBytes(expected) > CAP, 'Only the canonical pretty save must exceed the limit');
  const h = harness(project, [row('a')], instructions); h.context.future.push({ label: 'redo witness' });
  expectRejectedWithoutMutation(h, JSON.stringify(project));
  return { compact_request_bytes: bytes(expected), pretty_save_bytes: prettyBytes(expected) };
}

function colorsRequireStringsAndOptionalVectorsRejectNull() {
  const h = harness(projectWithClasses(), [row('a')]);
  const valid = { schema_version: 1, name: 'Profile', classes: ['a'], labeling: { class_settings: [{ label: 'a', color: '#Ab12EF' }] } };
  assert.equal(h.context.validateConfigurationValue(valid), '');
  for (const color of [['#abcdef'], null, 123456, { color: '#abcdef' }]) {
    const malformed = structuredClone(valid); malformed.labeling.class_settings[0].color = color;
    assert.notEqual(h.context.validateConfigurationValue(malformed), '', 'A color must be a string, never a coercible value');
  }
  for (const field of ['class_settings', 'profiles']) {
    const malformed = structuredClone(valid); malformed.labeling[field] = null;
    assert.notEqual(h.context.validateConfigurationValue(malformed), '', `${field} may be absent, but cannot be null`);
  }
  assert.equal(h.context.validateConfigurationValue({ schema_version: 1, name: 'Legacy', classes: ['a'] }), '');
  for (const mutate of [
    value => { value.labeling = null; },
    value => { value.labeling.instructions = null; },
    value => { value.labeling.class_settings[0].description = null; },
  ]) {
    const malformed = structuredClone(valid); mutate(malformed);
    assert.notEqual(h.context.validateConfigurationValue(malformed), '', 'Optional configuration values may be omitted but cannot be null');
  }
}

function swapThenReorderRenamesRecordsEvenWithIdenticalConfigurationAndSupportsUndo() {
  const project = projectWithClasses(['A', 'B']);
  project.samples = [{ id: 'row-1', kind: 'text', text: 'hi', sha256: hash('hi'), annotations: [
    { id: 'one', label: 'A', status: 'proposed', origin: 'model', producer: 'fixture@1', confidence: .25, color: '#AAbBcC', target: { kind: 'class' } },
    { id: 'two', label: 'B', status: 'rejected', origin: 'rule', producer: 'rules@2', target: { kind: 'class' } },
  ] }];
  const original = plain(project), expected = plain(project);
  expected.samples[0].annotations[0].label = 'B'; expected.samples[0].annotations[1].label = 'A';
  const h = harness(project, [row('B', 'A'), row('A', 'B')]);
  assert.equal(JSON.stringify(h.context.configurationSnapshot()), JSON.stringify(h.context.configurationFromDraft()), 'The final metadata/order deliberately matches the initial configuration');
  assert.equal(h.context.applyConfigurationDraft(), true);
  assert.deepEqual(plain(project), expected, 'A simultaneous mapping must change only the requested annotation labels');
  assert.equal(h.context.history.length, 1); assert.equal(h.context.history[0].type, 'configuration');
  h.context.undo(); assert.deepEqual(plain(project), original, 'Undo must restore all original metadata and provenance exactly');
  assert.equal(h.context.history.length, 0); assert.equal(h.context.future.length, 1);
  h.context.undo(true); assert.deepEqual(plain(project), expected, 'Redo must apply the same simultaneous mapping once');
  assert.equal(h.context.history.length, 1); assert.equal(h.context.future.length, 0);
}

const cases = [];
for (const test of [prospectiveRenamedLabelsAreBudgetedBeforeMutation, prettySaveOverflowIsRejectedEvenWhenRequestFits, colorsRequireStringsAndOptionalVectorsRejectNull, swapThenReorderRenamesRecordsEvenWithIdenticalConfigurationAndSupportsUndo]) {
  try {
    const details = test(); cases.push({ name: test.name, status: 'passed', ...(details || {}) }); console.log(`PASS ${test.name}`);
  } catch (error) {
    cases.push({ name: test.name, status: 'failed', error: error.message }); console.error(`FAIL ${test.name}: ${error.message}`);
  }
}
const report = {
  schema_version: 1, generated_at_utc: new Date().toISOString(),
  status: cases.every(test => test.status === 'passed') ? 'passed' : 'failed',
  method: 'Actual HTML configuration transaction, validation and Undo functions executed in isolated Node contexts; UI rendering callbacks stubbed, independent expected record states and serialized byte counts.',
  source_html: { path: relative(repoRoot, sourcePath).replaceAll('\\', '/'), sha256: createHash('sha256').update(sourceBytes).digest('hex') },
  test_file: { path: relative(repoRoot, fileURLToPath(import.meta.url)).replaceAll('\\', '/'), sha256: createHash('sha256').update(readFileSync(fileURLToPath(import.meta.url))).digest('hex') },
  environment: { node: process.version }, count: cases.length, cases,
};
if (output) writeFileSync(output, JSON.stringify(report, null, 2) + '\n', 'utf8');
console.log(`${cases.filter(test => test.status === 'passed').length}/${cases.length} configuration helper regressions passed.`);
if (report.status !== 'passed') process.exitCode = 1;
