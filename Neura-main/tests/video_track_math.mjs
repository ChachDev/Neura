// Regression tests execute the actual UI helpers, with no DOM or media decoding.
// Run: node tests/video_track_math.mjs [optional/path/to/label-studio.html] [--output report.json]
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
    assert.ok(!output && process.argv[index + 1] && !process.argv[index + 1].startsWith('--'), '--output requires one report path');
    output = resolve(process.argv[++index]);
  } else {
    assert.ok(!sourceArgument && !argument.startsWith('--'), 'Expected one optional HTML path and --output report.json');
    sourceArgument = argument;
  }
}
const sourcePath = sourceArgument
  ? resolve(sourceArgument)
  : fileURLToPath(new URL('../crates/neura-cli/assets/label-studio.html', import.meta.url));
const sourceBytes = readFileSync(sourcePath), html = sourceBytes.toString('utf8');
function actualSection(startName, endName) {
  const start = html.indexOf(`function ${startName}(`), end = html.indexOf(`function ${endName}(`, start);
  assert.ok(start >= 0 && end > start, `Actual UI section ${startName} must remain available`);
  return html.slice(start, end);
}
const actualMath = actualSection('trackCurveAt', 'commitTrackTarget');
const actualValidation = actualSection('validateTrackTarget', 'trackBudgetError');
const actualCancel = actualSection('cancelObjectGesture', 'startObjectGesture');
for (const source of [actualMath, actualValidation, actualCancel]) new vm.Script(source);

function mathHarness() {
  const context = vm.createContext({ clone: value => structuredClone(value), video: { duration: 10 } });
  vm.runInContext(actualMath + actualValidation, context, { filename: 'actual-label-studio-track-helpers.js' });
  return context;
}
const dimensions = ['x', 'y', 'width', 'height'];
function expectBox(actual, expected, message) {
  assert.ok(actual, `${message}: expected a visible box`);
  for (const key of dimensions) {
    assert.ok(Math.abs(actual[key] - expected[key]) <= 1e-12, `${message}: ${key}: ${actual[key]} != ${expected[key]}`);
  }
}
function expectPreservedCurve(h, original, trimmed) {
  for (let time = trimmed.start_ms; time < trimmed.end_ms; time += 13) {
    expectBox(h.trackBoxAt(trimmed, time), h.trackBoxAt(original, time), `Preserved curve at ${time} ms`);
  }
  assert.equal(h.trackBoxAt(trimmed, trimmed.start_ms - 1), null, 'A track is hidden before its period');
  assert.equal(h.trackBoxAt(trimmed, trimmed.end_ms), null, 'The period end is exclusive even when it has an anchor');
  assert.equal(h.validateTrackTarget(trimmed, { kind: 'video' }), '', 'The actual UI validator must accept the trimmed track');
}

function heldEdgeTrimKeeps256PositionsAndAllCoordinates() {
  const h = mathHarness();
  const original = {
    kind: 'video_track', start_ms: 0, end_ms: 10000,
    keyframes: Array.from({ length: 256 }, (_, index) => ({
      time_ms: 1000 + index * 30,
      x: .1 + index / 2000, y: .15 + index / 3000,
      width: .2 + index / 10000, height: .1 + index / 20000,
    })),
  };
  const before = JSON.stringify(original);
  const trimmed = h.trimTrackTarget(original, 500, 9500);
  assert.equal(trimmed.keyframes.length, 256, 'Trimming only held margins must not manufacture anchors above the 256-position limit');
  assert.equal(trimmed.keyframes[0].time_ms, 1000);
  assert.equal(trimmed.keyframes.at(-1).time_ms, 8650);
  for (let index = 0; index < 256; index++) {
    assert.notEqual(trimmed.keyframes[index], original.keyframes[index], 'Trimmed keyframes must not alias the original');
    for (const key of ['time_ms', ...dimensions]) assert.equal(trimmed.keyframes[index][key], original.keyframes[index][key]);
  }
  expectPreservedCurve(h, original, trimmed);
  assert.equal(JSON.stringify(original), before, 'A staged trim must leave the source target unchanged');
}

function slopedBoundaryTrimPreservesMotionAndExclusiveEnd() {
  const h = mathHarness();
  const original = {
    kind: 'video_track', start_ms: 0, end_ms: 10000,
    keyframes: [
      { time_ms: 1000, x: .1, y: .2, width: .2, height: .1 },
      { time_ms: 5000, x: .5, y: .1, width: .3, height: .2 },
      { time_ms: 9000, x: .2, y: .3, width: .1, height: .4 },
    ],
  };
  const before = JSON.stringify(original), trimmed = h.trimTrackTarget(original, 2500, 7000);
  assert.equal(JSON.stringify(trimmed.keyframes.map(key => key.time_ms)), '[2500,5000,7000]');
  expectBox(trimmed.keyframes[0], { x: .25, y: .1625, width: .2375, height: .1375 }, 'Interpolated start anchor');
  expectBox(trimmed.keyframes.at(-1), { x: .35, y: .2, width: .2, height: .3 }, 'Interpolated end anchor');
  expectBox(h.trackBoxAt(trimmed, 3500), { x: .35, y: .1375, width: .2625, height: .1625 }, 'Motion before the retained anchor');
  expectBox(h.trackBoxAt(trimmed, 6000), { x: .425, y: .15, width: .25, height: .25 }, 'Motion after the retained anchor');
  expectPreservedCurve(h, original, trimmed);
  // Both boundaries fall between two anchors; neither original anchor survives.
  expectPreservedCurve(h, original, h.trimTrackTarget(original, 3000, 4000));
  assert.equal(JSON.stringify(original), before, 'Synthesizing boundary anchors must not mutate the source');
}

function trimWithoutRemainingAnchorsHoldsHeadAndTailGeometry() {
  const h = mathHarness();
  const original = {
    kind: 'video_track', start_ms: 0, end_ms: 10000,
    keyframes: [
      { time_ms: 2000, x: .1, y: .2, width: .2, height: .1 },
      { time_ms: 8000, x: .5, y: .1, width: .3, height: .2 },
    ],
  };
  const before = JSON.stringify(original);
  for (const [start, end, expected] of [[100, 1500, original.keyframes[0]], [8500, 9500, original.keyframes[1]]]) {
    const trimmed = h.trimTrackTarget(original, start, end);
    assert.equal(trimmed.keyframes.length, 1, 'A fully held period only needs one position');
    assert.equal(trimmed.keyframes[0].time_ms, start, 'The fallback anchor must stay inside the new period');
    expectBox(trimmed.keyframes[0], expected, 'Held endpoint geometry');
    expectPreservedCurve(h, original, trimmed);
  }
  assert.equal(JSON.stringify(original), before);
}

function cancelAcrossSamplesDoesNotLeakSharedAnnotationSelection() {
  // chooseSample changes selectedId before disposeMedia cancels the old gesture.
  // Annotation IDs are unique per sample, so the same ID is valid in both samples.
  const samples = [
    { id: 'old-sample', annotations: [{ id: 'shared-id', status: 'proposed', origin: 'model' }] },
    { id: 'new-sample', annotations: [{ id: 'shared-id', status: 'accepted', origin: 'human' }] },
  ];
  const before = JSON.stringify(samples);
  for (const sameSample of [false, true]) {
    let cleanups = 0, renders = 0, resolved = 'pending';
    const clearedTimers = [];
    const state = { objectWaiter: { timer: 17, resolve: value => { resolved = value; } } };
    const context = vm.createContext({
      mediaState: state, selectedId: sameSample ? 'old-sample' : 'new-sample',
      selectedAnnotation: sameSample ? 'temporary-selection' : null,
      objectGesture: { state, sampleId: 'old-sample', beforeSelected: 'shared-id', cleanup() { cleanups++; } },
      renderAnnotationViews() { renders++; }, clearTimeout: timer => clearedTimers.push(timer),
    });
    vm.runInContext(actualCancel, context, { filename: 'actual-label-studio-track-cancel.js' });
    context.cancelObjectGesture();
    assert.equal(context.selectedAnnotation, sameSample ? 'shared-id' : null, 'Cancel must restore selection only in the original sample');
    assert.equal(context.objectGesture, null);
    assert.equal(cleanups, 1);
    assert.equal(renders, sameSample ? 1 : 0, 'Cancelling an old sample must not rerender the new sample with its selection');
    assert.equal(state.objectWaiter, null);
    assert.equal(resolved, null, 'Navigation must settle pending object-clock work');
    assert.deepEqual(clearedTimers, [17]);
    assert.equal(JSON.stringify(samples), before, 'Cancel must not modify either sample annotation');
  }
}

const cases = [];
for (const test of [heldEdgeTrimKeeps256PositionsAndAllCoordinates, slopedBoundaryTrimPreservesMotionAndExclusiveEnd, trimWithoutRemainingAnchorsHoldsHeadAndTailGeometry, cancelAcrossSamplesDoesNotLeakSharedAnnotationSelection]) {
  try {
    test(); cases.push({ name: test.name, status: 'passed' }); console.log(`PASS ${test.name}`);
  } catch (error) {
    cases.push({ name: test.name, status: 'failed', error: error.message }); console.error(`FAIL ${test.name}: ${error.message}`);
  }
}
const repoRoot = fileURLToPath(new URL('../', import.meta.url)), testPath = fileURLToPath(import.meta.url);
const report = {
  schema_version: 1,
  generated_at_utc: new Date().toISOString(),
  status: cases.every(test => test.status === 'passed') ? 'passed' : 'failed',
  method: 'Actual HTML track math, validation and cancellation helpers executed in isolated Node contexts; analytic coordinates and staged-state invariants, without browser media decoding.',
  source_html: { path: relative(repoRoot, sourcePath).replaceAll('\\', '/'), sha256: createHash('sha256').update(sourceBytes).digest('hex') },
  test_file: { path: relative(repoRoot, testPath).replaceAll('\\', '/'), sha256: createHash('sha256').update(readFileSync(testPath)).digest('hex') },
  environment: { node: process.version },
  count: cases.length,
  cases,
};
if (output) writeFileSync(output, JSON.stringify(report, null, 2) + '\n', 'utf8');
console.log(`${cases.filter(test => test.status === 'passed').length}/${cases.length} video track helper regressions passed (actual HTML functions).`);
if (report.status !== 'passed') process.exitCode = 1;
