#!/usr/bin/env node
// Actual key/pointer events against a disposable LOCAL Neura labeling project.
// No npm dependencies. Node22+ and an existing installed Chrome/Edge CDP helper.
// node tests/label_studio_keyboard.mjs --url http://127.0.0.1:PORT/#token=TOKEN \
//   --helper /absolute/path/to/design-taste-frontend/scripts/lib/cdp.mjs --allow-mutate
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const option = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
assert.ok(args.includes('--allow-mutate'), 'Supply --allow-mutate only for a disposable project; this workflow saves annotations.');
const target = new URL(option('--url', ''));
assert.equal(target.protocol, 'http:');
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname), 'Only local test servers are permitted.');
assert.equal(target.pathname, '/');
const token = new URLSearchParams(target.hash.slice(1)).get('token');
assert.ok(token, 'A local server token is required.');
const helper = option('--helper', process.env.NEURA_CDP_HELPER);
assert.ok(helper, 'Supply an existing --helper CDP module; nothing is installed.');
const { Browser, sleep } = await import(pathToFileURL(resolve(helper)).href);
const repoRoot = fileURLToPath(new URL('../', import.meta.url));
const output = resolve(option('--out', 'target/keyboard-ranges-browser'));
const reportPath = resolve(option('--report', 'research/results/keyboard-ranges-browser.json'));
mkdirSync(output, { recursive: true });
const relativePath = path => relative(repoRoot, path).replaceAll('\\', '/');
const sanitize = value => String(value).replaceAll(target.href, target.origin + '/').replaceAll(token, '[redacted]');
const report = {
  schema_version: 1, status: 'running', origin: target.origin,
  method: 'Installed browser with trusted CDP keyboard/pointer events, actual media playback, UI save/reload and read-only DOM/API assertions; no direct annotation mutator calls.',
  test_file: { path: relativePath(fileURLToPath(import.meta.url)), sha256: createHash('sha256').update(readFileSync(fileURLToPath(import.meta.url))).digest('hex') },
  assertions: [], screenshots: [],
};
let browser, page, audio, video, firstAnnotation;

async function projectFromServer() {
  const response = await fetch(new URL('/api/project', target), { headers: { Authorization: `Bearer ${token}` }, redirect: 'error' });
  assert.equal(response.status, 200, 'Local project must be readable.');
  return response.json();
}
async function servedHtml() {
  const response = await fetch(new URL('/', target), { cache: 'no-store', redirect: 'error' });
  assert.equal(response.status, 200);
  const bytes = Buffer.from(await response.arrayBuffer());
  return { path: 'crates/neura-cli/assets/label-studio.html', sha256: createHash('sha256').update(bytes).digest('hex'), bytes: bytes.length };
}
async function waitFor(predicate, description, argument, timeout = 15000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await page.eval(predicate, argument)) return;
    await sleep(40);
  }
  throw new Error(`Timed out: ${description}`);
}
async function point(selector, text) {
  return page.eval(({ selector, text }) => {
    const candidates = [...document.querySelectorAll(selector)].filter(el => text === undefined || el.textContent.trim() === text);
    if (candidates.length !== 1) throw new Error(`Expected one control: ${selector}; found ${candidates.length}`);
    const element = candidates[0];
    if (element.disabled) throw new Error(`Disabled control: ${selector}`);
    element.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const r = element.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) throw new Error(`Invisible control: ${selector}`);
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  }, { selector, text });
}
async function pointer(type, at, pressed = false) {
  await page.send('Input.dispatchMouseEvent', { type, ...at, button: type === 'mouseMoved' ? 'none' : 'left', buttons: pressed ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1 });
}
async function click(selector, text) {
  const at = await point(selector, text);
  await pointer('mouseMoved', at); await pointer('mousePressed', at, true); await pointer('mouseReleased', at);
}
async function key(type, code, value, extra = {}) {
  await page.send('Input.dispatchKeyEvent', { type, code, key: value, ...extra });
}
async function press(code, value, extra) { await key('keyDown', code, value, extra); await key('keyUp', code, value, extra); }
async function snapshot() {
  return page.eval(() => {
    const preview = document.querySelector('#range-hold-preview'), media = document.querySelector('#source-audio,#source-video');
    return {
      annotations: [{ id: document.querySelector('#sample-title').textContent, annotations: [...document.querySelectorAll('#annotations .annotation')].map(row => ({
        id: row.dataset.annotationId,
        label: row.querySelector('.annotation-title button').lastChild.textContent,
        status: ['accepted', 'proposed', 'rejected'].find(status => row.classList.contains(status)),
        originText: row.querySelector('.annotation-origin').textContent,
        targetText: row.querySelector('.annotation-target').textContent,
        color: row.querySelector('.annotation-color').value,
      })) }],
      sampleId: document.querySelector('#sample-title').textContent,
      selected: document.querySelector('#annotations .annotation.selected')?.dataset.annotationId || null,
      editId: document.querySelector('#annotations .edit-form')?.closest('.annotation')?.dataset.annotationId || null,
      regionId: document.querySelector('#draft-target-summary')?.dataset.saved === 'true' ? document.querySelector('#annotations .annotation.selected')?.dataset.annotationId : null,
      draftVisible: document.querySelector('#draft-region') ? !document.querySelector('#draft-region').hidden : false,
      stats: document.querySelector('#session-stats').textContent,
      dirty: !document.querySelector('#save').disabled,
      start: document.querySelector('#segment-start')?.value, end: document.querySelector('#segment-end')?.value,
      preview: preview ? { ...preview.dataset } : null,
      holdState: document.querySelector('#range-hold')?.dataset.state,
      currentTime: media?.currentTime, paused: media?.paused,
    };
  });
}
const annotationsFor = (state, id) => state.annotations.find(item => item.id === id).annotations;
function expectRestored(before, after) {
  assert.deepEqual(after.annotations, before.annotations, 'Cancellation must never change any sample annotations.');
  assert.equal(after.stats, before.stats); assert.equal(after.dirty, before.dirty);
  for (const field of ['sampleId', 'selected', 'editId', 'regionId', 'draftVisible', 'start', 'end']) assert.equal(after[field], before[field], `Cancelled hold must restore ${field}.`);
  assert.equal(after.preview, null, 'Cancelled hold must remove its live preview.');
  assert.equal(after.holdState, 'idle');
}
async function choose(id, segment = true) {
  if (await page.eval(() => innerWidth <= 900 && document.querySelector('#app').dataset.pane !== 'queue')) await click('.mobile-tabs button[data-pane="queue"]');
  await click('.sample-id', id);
  await waitFor(() => !!document.querySelector('#source-audio,#source-video') && !document.querySelector('#source-audio,#source-video').seeking && document.querySelector('#source-audio,#source-video').readyState >= 2, 'media becomes ready');
  if (segment && await page.eval(() => document.querySelector('.work').dataset.mode !== 'segment')) await click('.mode', 'Отрезок');
}
async function pause() { if (!(await snapshot()).paused) await click('#media-play'); }
async function play() {
  if ((await snapshot()).paused) await click('#media-play');
  const start = (await snapshot()).currentTime;
  await waitFor(start => !document.querySelector('#source-audio,#source-video').paused && document.querySelector('#source-audio,#source-video').currentTime > start + .04, 'actual player clock advances', start);
}
async function seek(fraction) {
  const at = await page.eval(fraction => {
    const element = document.querySelector('#media-seek'); element.scrollIntoView({ block: 'nearest' });
    const r = element.getBoundingClientRect(); return { x: r.x + 8 + (r.width - 16) * fraction, y: r.y + r.height / 2 };
  }, fraction);
  await pointer('mouseMoved', at); await pointer('mousePressed', at, true); await pointer('mouseReleased', at);
  await waitFor(() => !document.querySelector('#source-audio,#source-video').seeking && document.querySelector('#source-audio,#source-video').readyState >= 2, 'native seek completes');
}
async function beginHold(value = 'b') {
  await key('keyDown', 'KeyB', value);
  await waitFor(() => !!document.querySelector('#range-hold-preview'), 'B begins a preview');
}
async function growHold(milliseconds = 180) {
  await waitFor(ms => Number(document.querySelector('#range-hold-preview')?.dataset.durationMs) >= ms, 'held preview grows with media clock', milliseconds);
}
async function releaseHold(value = 'b') {
  await key('keyUp', 'KeyB', value);
  await waitFor(() => !document.querySelector('#range-hold-preview'), 'release ends preview');
}
async function save() {
  await click('#save');
  await waitFor(() => document.querySelector('#save').disabled && document.querySelector('#save-state').textContent === 'Все правки сохранены', 'UI save completes');
}
async function reload() {
  const loaded = new Promise((resolveLoaded, reject) => {
    const timer = setTimeout(() => reject(new Error('Page reload timed out.')), 15000);
    const off = browser.on(page.sessionId, 'Page.loadEventFired', () => { clearTimeout(timer); off(); resolveLoaded(); });
  });
  await page.send('Page.reload', { ignoreCache: true }); await loaded;
  await waitFor(() => document.querySelectorAll('.sample-row').length > 0, 'project reloads');
}
async function screenshot(name) {
  const path = resolve(output, name);
  await page.screenshot({ path, format: 'png' });
  report.screenshots.push({ path: relativePath(path), sha256: createHash('sha256').update(readFileSync(path)).digest('hex') });
}
async function gate(name, action) {
  const details = await action(); report.assertions.push({ name, status: 'passed', ...(details || {}) }); console.log(`PASS ${name}`);
}
async function selectSavedRange() {
  await choose(audio.id); await pause();
  await click(`.annotation[data-annotation-id="${firstAnnotation.id}"] .annotation-title button`);
  await waitFor(() => !document.querySelector('#source-audio').seeking, 'selected range seek settles');
}

try {
  const initial = await projectFromServer();
  assert.ok(initial.classes.length >= 2, 'Use a disposable fixture with at least two classes.');
  audio = initial.samples.find(item => item.kind === 'audio'); video = initial.samples.find(item => item.kind === 'video');
  assert.ok(audio && video && initial.samples.length >= 3, 'Fixture needs audio, video and another sample for navigation.');
  report.source_html = await servedHtml();
  browser = await Browser.launch(); page = await browser.newPage({ width: 1440, height: 1000 });
  report.environment = { node: process.version, browser: (await browser.send('Browser.getVersion')).product };
  await page.goto(target.href);
  await waitFor(() => document.querySelectorAll('.sample-row').length > 0, 'project opens');

  await gate('audio physical B grows preview on actual playback; repeats yield one chosen-class/current-color accepted human range', async () => {
    await choose(audio.id); await pause(); await seek(.08); await click('#media-time');
    await press('Digit2', '2');
    assert.equal(await page.eval(() => document.querySelector('#active-label').value), initial.classes[1]);
    await click('#color-presets button[aria-label="Цвет #a24d73"]');
    const color = await page.eval(() => document.querySelector('#active-color').value);
    await play(); const before = await snapshot();
    await beginHold('и'); const first = await snapshot();
    await key('keyDown', 'KeyB', 'и', { autoRepeat: true }); await key('keyDown', 'KeyB', 'и', { autoRepeat: true });
    await growHold(250); const growing = await snapshot();
    assert.equal(await page.eval(() => document.querySelector('#add-segment').disabled), true, 'Legacy I/O Add must remain disabled during an unpublished hold.');
    assert.deepEqual(growing.annotations, before.annotations, 'A growing preview is not an annotation.');
    assert.equal(growing.preview.startMs, first.preview.startMs, 'Repeated keydown must not restart the held range.');
    assert.ok(growing.currentTime > before.currentTime + .15, 'The real audio clock advances while B is held.');
    assert.ok(Number(growing.preview.currentMs) > Number(first.preview.currentMs));
    await screenshot('audio-b-held-preview.png');
    await releaseHold('и'); await pause();
    const after = await snapshot(), oldIds = new Set(annotationsFor(before, audio.id).map(ann => ann.id));
    const added = annotationsFor(after, audio.id).filter(ann => !oldIds.has(ann.id));
    assert.equal(added.length, 1);
    assert.equal(added[0].label, initial.classes[1]); assert.equal(added[0].color.toLowerCase(), color.toLowerCase());
    assert.equal(added[0].status, 'accepted'); assert.equal(added[0].originText, 'Человек');
    const selectedTarget = await page.eval(() => ({ ...document.querySelector('#selected-target-summary').dataset }));
    assert.equal(selectedTarget.kind, 'segment');
    firstAnnotation = { id: added[0].id, label: added[0].label, status: 'accepted', origin: 'human', color: added[0].color, target: { kind: 'segment', start_ms: Number(selectedTarget.startMs), end_ms: Number(selectedTarget.endMs) } };
    assert.ok(Number.isSafeInteger(firstAnnotation.target.start_ms) && Number.isSafeInteger(firstAnnotation.target.end_ms));
    assert.equal(firstAnnotation.target.start_ms, Number(first.preview.startMs));
    assert.ok(firstAnnotation.target.end_ms >= Number(growing.preview.currentMs));
    await screenshot('audio-b-released-range.png');
    return { target: firstAnnotation.target, repeat_keydowns: 2, physical_code_with_non_latin_key: 'KeyB' };
  });

  await gate('held range supports Undo/Redo and UI save survives actual reload unchanged', async () => {
    const created = await snapshot(); await click('#undo');
    assert.ok(!annotationsFor(await snapshot(), audio.id).some(ann => ann.id === firstAnnotation.id));
    await click('#redo'); assert.deepEqual((await snapshot()).annotations, created.annotations);
    await save();
    assert.deepEqual((await projectFromServer()).samples.find(item => item.id === audio.id).annotations.find(ann => ann.id === firstAnnotation.id), firstAnnotation);
    await reload(); await choose(audio.id);
    const loaded = annotationsFor(await snapshot(), audio.id).find(ann => ann.id === firstAnnotation.id);
    assert.equal(loaded.label, firstAnnotation.label); assert.equal(loaded.color, firstAnnotation.color); assert.equal(loaded.status, 'accepted');
  });

  await gate('focused input/select/contenteditable and open dialog prevent keyboard range creation', async () => {
    const tested = [];
    for (const kind of ['input', 'select', 'contenteditable', 'dialog']) {
      await pause(); await seek(.05); await play(); const before = await snapshot();
      if (kind === 'dialog') await click('#help');
      else await page.eval(kind => {
        let element = document.querySelector(kind === 'input' ? '#search' : '#active-label');
        if (kind === 'contenteditable') { element = document.createElement('div'); element.id = 'qa-keyboard-editable'; element.contentEditable = 'true'; element.textContent = 'QA'; document.body.append(element); }
        element.focus();
      }, kind);
      await key('keyDown', 'KeyB', 'b'); await sleep(170);
      assert.equal((await snapshot()).preview, null, `No preview while ${kind} has focus.`);
      await releaseHold(); assert.deepEqual((await snapshot()).annotations, before.annotations);
      if (kind === 'dialog') await click('#close-help');
      if (kind === 'contenteditable') await page.eval(() => document.querySelector('#qa-keyboard-editable').remove());
      await pause(); tested.push(kind);
    }
    return { guarded_contexts: tested };
  });

  await gate('Escape cancels held range and restores selected range and exact original fields', async () => {
    await selectSavedRange();
    await click(`.annotation[data-annotation-id="${firstAnnotation.id}"] .annotation-actions button`, 'Изменить');
    await play(); const before = await snapshot(); assert.equal(before.editId, firstAnnotation.id);
    await beginHold(); await growHold(); await press('Escape', 'Escape'); await releaseHold();
    expectRestored(before, await snapshot()); await pause();
  });

  await gate('window blur event cancels held range and restores an unsaved I/O draft', async () => {
    await choose(audio.id); await pause(); await seek(.1); await click('#media-time'); await press('KeyI', 'i');
    await seek(.35); await click('#media-time'); await press('KeyO', 'o'); await seek(.1); await play();
    const before = await snapshot(); assert.equal(before.draftVisible, true);
    await beginHold(); await growHold();
    // Headless Chrome reports both separate windows focused, even after
    // bringToFront/focus emulation. Exercise its real DOM event listener explicitly.
    await page.eval(() => window.dispatchEvent(new Event('blur')));
    await waitFor(() => !document.querySelector('#range-hold-preview'), 'blur cancels preview');
    await releaseHold();
    expectRestored(before, await snapshot()); await pause();
    return { blur_method: 'Dispatched window blur event; headless Chrome does not expose native OS focus transitions.' };
  });

  await gate('real media seek cancels held range without changing selected range or annotations', async () => {
    await selectSavedRange(); await play(); const before = await snapshot();
    await beginHold(); await growHold(); await seek(.65); await releaseHold();
    expectRestored(before, await snapshot()); await pause();
  });

  await gate('navigation while B is held creates no old-sample or destination annotation on release', async () => {
    await choose(audio.id); await pause(); await seek(.08); await play(); const before = await snapshot();
    await beginHold(); await growHold();
    const destination = initial.samples.find(item => item.id !== audio.id && !['audio', 'video'].includes(item.kind));
    await click('.sample-id', destination.id); await key('keyUp', 'KeyB', 'b');
    const after = await snapshot();
    assert.equal(after.stats, before.stats); assert.equal(after.dirty, before.dirty);
    assert.equal(after.sampleId, destination.id);
    await choose(audio.id); assert.deepEqual((await snapshot()).annotations, before.annotations);
  });

  await gate('video B is inert in object mode and creates a segment only in explicit segment mode', async () => {
    await choose(video.id, false); await pause(); await seek(.05); await play(); const before = await snapshot();
    assert.equal(await page.eval(() => document.querySelector('.work').dataset.mode), 'video_track');
    await key('keyDown', 'KeyB', 'b'); await sleep(180); assert.equal((await snapshot()).preview, null); await releaseHold();
    assert.deepEqual((await snapshot()).annotations, before.annotations);
    await click('.mode', 'Отрезок'); await beginHold(); await growHold(); await releaseHold(); await pause();
    const added = annotationsFor(await snapshot(), video.id).filter(ann => !annotationsFor(before, video.id).some(old => old.id === ann.id));
    assert.equal(added.length, 1); assert.equal(added[0].originText, 'Человек'); assert.equal(added[0].status, 'accepted');
    assert.equal(await page.eval(() => document.querySelector('#selected-target-summary').dataset.kind), 'segment');
  });

  await gate('390px hold button is visible without overlap and pointer hold adds exactly one equivalent range', async () => {
    await page.setViewport({ width: 390, height: 844, mobile: true }); await choose(audio.id); await pause(); await seek(.05);
    await point('#range-hold');
    const layout = await page.eval(() => {
      const button = document.querySelector('#range-hold'), r = button.getBoundingClientRect();
      const covered = [document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2), document.elementFromPoint(r.x + 3, r.y + 3)];
      return { width: innerWidth, left: r.left, right: r.right, top: r.top, bottom: r.bottom, height: innerHeight, clear: covered.every(el => el === button || button.contains(el)) };
    });
    assert.equal(layout.width, 390); assert.ok(layout.left >= 0 && layout.right <= 390 && layout.top >= 0 && layout.bottom <= layout.height && layout.clear, 'Hold button must be fully visible and hit-testable at 390px.');
    await play(); const before = await snapshot(), at = await point('#range-hold');
    await page.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ ...at, id: 1 }] }); await growHold();
    await screenshot('audio-mobile390-pointer-held.png');
    await page.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }); await waitFor(() => !document.querySelector('#range-hold-preview'), 'pointer release commits'); await pause();
    const added = annotationsFor(await snapshot(), audio.id).filter(ann => !annotationsFor(before, audio.id).some(old => old.id === ann.id));
    assert.equal(added.length, 1); assert.equal(added[0].originText, 'Человек'); assert.equal(added[0].status, 'accepted');
    assert.equal(await page.eval(() => document.querySelector('#selected-target-summary').dataset.kind), 'segment');
    await page.setViewport({ width: 1440, height: 1000 });
    return { viewport_width: 390, hold_button_hit_test: true };
  });

  await gate('focus movement cancels an active hold; paused zero-length release creates nothing', async () => {
    await selectSavedRange();
    await click(`.annotation[data-annotation-id="${firstAnnotation.id}"] .annotation-actions button`, 'Изменить');
    await play(); const before = await snapshot(); assert.equal(before.editId, firstAnnotation.id);
    await beginHold(); await growHold(); await page.eval(() => document.querySelector('#search').focus()); await releaseHold();
    expectRestored(before, await snapshot()); await pause(); await click('#media-time');
    const paused = await snapshot(); await beginHold(); await sleep(180); await releaseHold();
    assert.deepEqual((await snapshot()).annotations, paused.annotations, 'Paused zero-length hold must not create a segment.');
    await play(); const beforeSuccess = await snapshot();
    await beginHold(); await growHold(); await releaseHold(); await pause();
    assert.equal((await snapshot()).editId, null, 'A successfully created range must close the previous card editor.');
    assert.equal(annotationsFor(await snapshot(), audio.id).length, annotationsFor(beforeSuccess, audio.id).length + 1);
    await click('#undo'); assert.deepEqual((await snapshot()).annotations, beforeSuccess.annotations);
  });

  if (await page.eval(() => !document.querySelector('#save').disabled)) await save();
  assert.deepEqual(page.consoleErrors, [], 'Browser should not report page errors.');
  assert.deepEqual(await servedHtml(), report.source_html, 'The UI source must remain unchanged throughout this workflow.');
  report.status = 'passed';
} catch (error) {
  report.status = 'failed'; report.error = sanitize(error.message || error);
  if (page) { try { await screenshot('failure.png'); } catch {} }
  process.exitCode = 1;
} finally {
  report.generated_at_utc = new Date().toISOString(); report.count = report.assertions.length;
  report.console_errors = (page?.consoleErrors || []).map(sanitize);
  if (browser) await browser.close();
  mkdirSync(dirname(reportPath), { recursive: true });
  writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  writeFileSync(resolve(output, 'results.json'), JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(JSON.stringify(report, null, 2));
}
