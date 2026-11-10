// Deterministic state-machine regressions using the actual media functions in the UI.
// These controlled media/DOM callbacks complement browser tests; they do not decode video.
// Run: node tests/media_capture_races.mjs [optional/path/to/label-studio.html] [--output report.json]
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
const start = html.indexOf('let mediaState = null, visual = null;');
const end = html.indexOf('function targetDescription(', start);
assert.ok(start >= 0 && end > start, 'Actual media functions must remain available for this regression harness');
const actualMediaFunctions = html.slice(start, end);
new vm.Script(actualMediaFunctions, { filename: 'actual-label-studio-media.js' });

function harness() {
  const elements = new Map(), timers = new Map(), announcements = [];
  let nextTimer = 0, nextFrame = 0;
  class Element {
    constructor(tag = 'div') {
      this.tag = tag; this.children = []; this.listeners = new Map();
      this.dataset = {}; this.style = { setProperty() {} }; this.classList = { toggle() {} };
      this.value = '0'; this.width = 0; this.height = 0; this.draws = [];
      this.readyState = 4; this.duration = 10; this.currentTime = 5; this.pixelSeconds = 0.2;
      this.videoWidth = 320; this.videoHeight = 180; this.paused = true; this.seeking = false;
      this.frames = new Map(); this.allFrames = new Map();
    }
    set id(value) { this._id = value; elements.set(value, this); }
    get id() { return this._id; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(name, value) { this[name] = String(value); }
    removeAttribute(name) { delete this[name]; }
    addEventListener(name, callback, options) {
      if (!this.listeners.has(name)) this.listeners.set(name, []);
      this.listeners.get(name).push({ callback, signal: options?.signal });
    }
    emit(name) {
      for (const { callback, signal } of this.listeners.get(name) || []) {
        if (!signal?.aborted) callback({ target: this });
      }
    }
    pause() { this.paused = true; }
    load() { this.loads = (this.loads || 0) + 1; }
    requestVideoFrameCallback(callback) {
      const id = ++nextFrame; this.frames.set(id, callback); this.allFrames.set(id, callback); return id;
    }
    cancelVideoFrameCallback(id) { this.frames.delete(id); }
    getContext() {
      return { drawImage: media => this.draws.push({ pixelSeconds: media.pixelSeconds }) };
    }
  }
  const lookup = id => {
    if (!elements.has(id)) { const element = new Element(); element.id = id; }
    return elements.get(id);
  };
  const context = vm.createContext({
    AbortController, console,
    $: lookup, node: tag => new Element(tag), button: () => new Element('button'),
    sample: () => ({ id: 'video-1', kind: 'video', annotations: [] }),
    assetURL: () => '/asset/video-1', announce: (...args) => announcements.push(args),
    mediaGeneration: 1, video: null, frameTime: null, draftBox: null, mode: 'segment',
    // Held-range cancellation is a separate UI state machine, covered by its
    // own tests. This harness has no active keyboard/pointer range gesture.
    cancelRangeHold() {},
    renderModes() {}, renderClasses() {}, updateSelectionNote() {},
    setTimeout(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); }, cancelAnimationFrame() {}, requestAnimationFrame() { return 1; },
  });
  vm.runInContext(actualMediaFunctions, context, { filename: 'actual-label-studio-media.js' });
  // Isolate rendering unrelated to the media capture state machine. All capture,
  // frame-clock, seek lifecycle and disposal functions above remain the actual UI code.
  vm.runInContext(`
    buildPlayer = function() {};
    updatePlayer = function() {};
    updateVideoTime = function() {};
    makeVisual = function() {};
    showMediaView = function() {};
    renderBoxes = function() {};
    renderTimeline = function() {};
    renderTimedMedia({id:'video-1',kind:'video',annotations:[]});
  `, context);
  const state = vm.runInContext('mediaState', context), media = state.media;
  return {
    state, media, timers, announcements,
    run: code => vm.runInContext(code, context),
    latestFrame: () => [...media.frames.keys()].at(-1),
    deliver(id, time, pixels = time) {
      const callback = media.allFrames.get(id); assert.ok(callback, 'Expected a scheduled video frame callback');
      media.frames.delete(id); media.pixelSeconds = pixels; callback(0, { mediaTime: time });
    },
    fireTimer(id = [...timers.keys()][0]) {
      const callback = timers.get(id); assert.ok(callback, 'Expected a capture timeout');
      timers.delete(id); callback();
    },
  };
}

async function seekCallbacksCannotPairOldTimeWithNewPixels() {
  const h = harness();
  h.media.seeking = true; h.media.emit('seeking');
  const whileSeeking = h.latestFrame();
  const capture = h.run('captureFrame(5000)');
  h.deliver(whileSeeking, 0.2, 0.2);
  assert.equal(h.state.lastFrame, null, 'A callback during seek must never become a post-seek timestamp candidate');
  h.media.seeking = false; h.media.currentTime = 5; h.media.pixelSeconds = 5;
  const queuedBeforeSeeked = h.latestFrame();
  h.media.emit('seeked');
  assert.equal(h.state.canvas.draws.length, 0, 'seeked must wait for a fresh presented callback');
  h.deliver(queuedBeforeSeeked, 0.2, 5);
  assert.equal(h.state.canvas.draws.length, 0, 'An already queued callback from the previous seek epoch must be inert');
  h.deliver(h.latestFrame(), 5, 5);
  assert.equal(await capture, true);
  assert.equal(h.state.frozen.timeMs, 5000);
  assert.equal(h.state.frozen.clock, 'presented');
  assert.equal(h.state.canvas.draws.at(-1).pixelSeconds * 1000, h.state.frozen.timeMs);
}

async function unresolvedSeekCannotFallBackToRequestedTimeWithOldPixels() {
  const h = harness();
  h.media.seeking = true; h.media.emit('seeking');
  const capture = h.run('captureFrame(5000)');
  h.media.pixelSeconds = 0.2;
  h.fireTimer();
  assert.equal(await capture, false, 'A capture timeout during seek must fail instead of labelling the old bitmap with the requested time');
  assert.equal(h.state.canvas.draws.length, 0);
  assert.equal(h.state.frozen, null);
  assert.equal(h.state.capture, null);
}

async function navigationCancelsCaptureAndMakesQueuedWorkInert() {
  const h = harness();
  const queuedFrame = h.latestFrame();
  const capture = h.run('captureFrame(5000)');
  const timeout = [...h.timers.values()][0];
  const waveAbort = h.state.waveAbort = new AbortController();
  let contextClosed = 0;
  h.state.waveContext = { close() { contextClosed++; return Promise.resolve(); } };
  h.run('disposeMedia()');
  assert.equal(await capture, false, 'Leaving the sample must settle its pending capture');
  assert.equal(h.state.abort.signal.aborted, true);
  assert.equal(waveAbort.signal.aborted, true);
  assert.equal(contextClosed, 1);
  assert.equal(h.state.canvas.width, 0);
  assert.equal(h.state.canvas.height, 0);
  assert.equal(h.timers.size, 0);
  h.deliver(queuedFrame, 5, 5); timeout();
  assert.equal(h.state.canvas.draws.length, 0, 'Stale callbacks and even an already queued timeout must not draw after navigation');
  assert.equal(h.state.frozen, null);
}

const cases = [];
for (const test of [seekCallbacksCannotPairOldTimeWithNewPixels, unresolvedSeekCannotFallBackToRequestedTimeWithOldPixels, navigationCancelsCaptureAndMakesQueuedWorkInert]) {
  try {
    await test(); cases.push({ name: test.name, status: 'passed' }); console.log(`PASS ${test.name}`);
  } catch (error) {
    cases.push({ name: test.name, status: 'failed', error: error.message }); console.error(`FAIL ${test.name}: ${error.message}`);
  }
}
const repoRoot = fileURLToPath(new URL('../', import.meta.url)), testPath = fileURLToPath(import.meta.url);
const report = {
  schema_version: 1,
  generated_at_utc: new Date().toISOString(),
  status: cases.every(test => test.status === 'passed') ? 'passed' : 'failed',
  method: 'Actual HTML media functions executed with deterministic media, DOM and timer callbacks; no browser decoding claim.',
  source_html: { path: relative(repoRoot, sourcePath).replaceAll('\\', '/'), sha256: createHash('sha256').update(sourceBytes).digest('hex') },
  test_file: { path: relative(repoRoot, testPath).replaceAll('\\', '/'), sha256: createHash('sha256').update(readFileSync(testPath)).digest('hex') },
  count: cases.length,
  cases,
};
if (output) writeFileSync(output, JSON.stringify(report, null, 2) + '\n', 'utf8');
console.log(`${cases.filter(test => test.status === 'passed').length}/${cases.length} media capture race regressions passed (actual HTML functions; controlled callbacks).`);
if (report.status !== 'passed') process.exitCode = 1;
