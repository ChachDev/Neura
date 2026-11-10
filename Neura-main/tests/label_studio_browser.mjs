#!/usr/bin/env node
// Opt-in E2E for a disposable LOCAL labeling project. Node 22+, installed Chrome/Edge.
// No npm dependencies. Supply the existing taste-skill CDP helper explicitly:
// node tests/label_studio_browser.mjs --url http://127.0.0.1:PORT/#token=TOKEN \
//   --helper /absolute/path/to/design-taste-frontend/scripts/lib/cdp.mjs --allow-mutate
// This adds QA annotations and saves them; never point it at a valuable project.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join, basename, dirname } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const args = process.argv.slice(2);
function option(name, fallback) {
  const index = args.indexOf(name);
  return index < 0 ? fallback : args[index + 1];
}
if (!args.includes('--allow-mutate')) {
  throw new Error('Use --allow-mutate only with a disposable local QA project.');
}
const target = new URL(option('--url', ''));
assert.equal(target.protocol, 'http:', 'Only local HTTP test servers are permitted.');
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname), 'Only localhost is permitted.');
assert.equal(target.pathname, '/', 'Expected the local Neura studio root.');
const token = new URLSearchParams(target.hash.slice(1)).get('token');
assert.ok(token, 'The QA server URL must contain #token=.');
const helper = option('--helper', process.env.NEURA_CDP_HELPER);
assert.ok(helper, 'Supply --helper with the existing CDP helper path; nothing is installed automatically.');
const { Browser, sleep } = await import(pathToFileURL(resolve(helper)).href);
const output = resolve(option('--out', 'target/label-browser-qa'));
mkdirSync(output, { recursive: true });
const reportPath = resolve(option('--report', join(output, 'results.json')));
const screenshotPrefix = option('--screenshot-prefix', '');
const evidence = { schema_version: 1, origin: target.origin, assertions: [], screenshots: [] };
const check = (name, details) => evidence.assertions.push({ name, status: 'passed', ...(details || {}) });

async function readServedHtml() {
  const response = await fetch(new URL('/', target), { redirect: 'error', cache: 'no-store' });
  assert.equal(response.status, 200, 'Studio HTML must be served successfully.');
  const bytes = Buffer.from(await response.arrayBuffer());
  return { sha256: createHash('sha256').update(bytes).digest('hex'), bytes: bytes.length };
}
async function readProject() {
  const response = await fetch(new URL('/api/project', target), {
    headers: { Authorization: `Bearer ${token}` }, redirect: 'error',
  });
  assert.equal(response.status, 200);
  const etag = response.headers.get('etag');
  assert.ok(etag);
  return { project: await response.json(), etag };
}
async function waitFor(page, predicate, description, timeout = 20000, argument) {
  const deadline = Date.now() + timeout;
  do {
    if (await page.eval(predicate, argument)) return;
    await sleep(100);
  } while (Date.now() < deadline);
  throw new Error(`Timed out: ${description}`);
}
async function point(page, selector, text, containingText) {
  return page.eval(({ selector, text, containingText }) => {
    let candidates = [...document.querySelectorAll(selector)];
    if (text !== undefined) candidates = candidates.filter(node => node.textContent.trim() === text);
    if (containingText !== undefined) candidates = candidates.filter(node => node.closest('article')?.textContent.includes(containingText));
    if (candidates.length !== 1) throw new Error(`Expected one ${selector}: ${text ?? ''}; found ${candidates.length}`);
    const element = candidates[0];
    if (element.disabled) throw new Error(`Disabled control: ${selector}`);
    element.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const rect = element.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) throw new Error(`Invisible control: ${selector}`);
    return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
  }, { selector, text, containingText });
}
async function mouseClick(page, position) {
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...position });
  await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', ...position, button: 'left', buttons: 1, clickCount: 1 });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...position, button: 'left', buttons: 0, clickCount: 1 });
}
async function drag(page, from, to) {
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...from });
  await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', ...from, button: 'left', buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 8; i++) await page.send('Input.dispatchMouseEvent', {
    type: 'mouseMoved', x: from.x + (to.x - from.x) * i / 8,
    y: from.y + (to.y - from.y) * i / 8, button: 'left', buttons: 1,
  });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...to, button: 'left', buttons: 0, clickCount: 1 });
}
async function boxDrag(page, selector) {
  const geometry = await page.eval(selector => {
    const stage = document.querySelector('#visual-viewport');
    stage.scrollIntoView({ block: 'center', inline: 'nearest' });
    const overlay = document.querySelector(selector), rect = overlay.getBoundingClientRect();
    const viewport = stage.getBoundingClientRect();
    const left = Math.max(rect.left, viewport.left, 0), top = Math.max(rect.top, viewport.top, 0);
    const right = Math.min(rect.right, viewport.right, innerWidth), bottom = Math.min(rect.bottom, viewport.bottom, innerHeight);
    if (right - left < 50 || bottom - top < 50) throw new Error('Box surface has too little visible area.');
    const existing = [...overlay.querySelectorAll('.box')].map(box => box.getBoundingClientRect());
    const anchors = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85], [0.5, 0.05], [0.05, 0.5], [0.95, 0.5], [0.5, 0.95]];
    for (let y = 0.05; y < 1; y += 0.1) for (let x = 0.05; x < 1; x += 0.1) anchors.push([x, y]);
    const anchor = anchors.find(([x, y]) => {
      const px = left + (right - left) * x, py = top + (bottom - top) * y;
      return !existing.some(box => px >= box.left - 3 && px <= box.right + 3 && py >= box.top - 3 && py <= box.bottom + 3);
    });
    if (!anchor) throw new Error('QA project has no uncovered drawing start; use a fresh disposable project.');
    const from = { x: left + (right - left) * anchor[0], y: top + (bottom - top) * anchor[1] };
    const to = { x: left + (right - left) * (anchor[0] < 0.5 ? 0.7 : 0.25), y: top + (bottom - top) * (anchor[1] < 0.5 ? 0.75 : 0.25) };
    return { from, to, expected: { x: (Math.min(from.x, to.x) - rect.x) / rect.width,
      y: (Math.min(from.y, to.y) - rect.y) / rect.height,
      width: Math.abs(to.x - from.x) / rect.width, height: Math.abs(to.y - from.y) / rect.height } };
  }, selector);
  await drag(page, geometry.from, geometry.to);
  return geometry.expected;
}
async function seekMedia(page, selector, duration, fraction) {
  const position = await page.eval(fraction => {
    const timeline = document.querySelector('#timeline');
    timeline.scrollIntoView({ block: 'center', inline: 'nearest' });
    const rect = timeline.getBoundingClientRect();
    return { x: rect.x + rect.width * fraction, y: rect.y + rect.height / 2 };
  }, fraction);
  await mouseClick(page, position);
  await waitFor(page, selector => {
    const media = document.querySelector(selector);
    return media && !media.seeking && media.readyState >= 2;
  }, 'media seek completes', 20000, selector);
  const time = await page.eval(selector => document.querySelector(selector).currentTime, selector);
  assert.ok(Math.abs(time - duration * fraction) < 0.3, 'Timeline click moves media playback time.');
}
async function customPlayback(page, selector) {
  assert.equal(await page.eval(selector => document.querySelector(selector).controls, selector), false, 'Native media controls must be absent.');
  const before = await page.eval(selector => document.querySelector(selector).currentTime, selector);
  await click(page, '#media-play');
  await waitFor(page, `!document.querySelector(${JSON.stringify(selector)}).paused && document.querySelector(${JSON.stringify(selector)}).currentTime > ${before + 0.08}`, 'custom play advances media');
  await click(page, '#media-play');
  assert.equal(await page.eval(selector => document.querySelector(selector).paused, selector), true);
  const paused = await page.eval(selector => document.querySelector(selector).currentTime, selector);
  await sleep(150);
  assert.ok(Math.abs(await page.eval(selector => document.querySelector(selector).currentTime, selector) - paused) < 0.03, 'Custom pause stops the playback clock.');
  const duration = await page.eval(selector => document.querySelector(selector).duration, selector);
  await click(page, '#media-seek');
  await waitFor(page, selector => !document.querySelector(selector).seeking && document.querySelector(selector).readyState >= 2,
    'custom seek slider completes', 20000, selector);
  assert.ok(Math.abs(await page.eval(selector => document.querySelector(selector).currentTime, selector) - duration / 2) < 0.15,
    'Custom seek slider changes the real media clock.');
  await click(page, '#media-time'); // Return shortcut focus from the native range input.
}
async function click(page, selector, text, containingText) {
  await mouseClick(page, await point(page, selector, text, containingText));
}
async function key(page, code, key, modifiers = 0) {
  await page.send('Input.dispatchKeyEvent', { type: 'keyDown', code, key, modifiers });
  await page.send('Input.dispatchKeyEvent', { type: 'keyUp', code, key, modifiers });
}
async function save(page) {
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), false, 'Expected an unsaved change.');
  await click(page, '#save');
  await waitFor(page, () => document.querySelector('#save-state').textContent === 'Все правки сохранены', 'save completes');
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), true);
}
async function choose(page, id) {
  await click(page, '.sample-row .sample-id', id);
  assert.equal(await page.eval(() => document.querySelector('#sample-title').textContent), id);
}
async function screenshot(page, name) {
  const path = join(output, screenshotPrefix + name);
  await page.screenshot({ path, format: 'png' });
  evidence.screenshots.push(path);
}
async function reload(page) {
  let timer, finish;
  const loaded = new Promise((resolve, reject) => {
    finish = resolve;
    timer = setTimeout(() => reject(new Error('Real page reload timed out.')), 20000);
  });
  const off = page.browser.on(page.sessionId, 'Page.loadEventFired', finish);
  try {
    await page.send('Page.reload', { ignoreCache: true });
    await loaded;
    await waitFor(page, () => document.querySelectorAll('.sample-row').length > 0, 'reloaded project is fetched');
  } finally { clearTimeout(timer); off(); }
}
const rowSelector = id => `.annotation[data-annotation-id="${id}"]`;
async function setAnnotationColor(page, id, color) {
  await page.eval(({ id, color }) => {
    const input = [...document.querySelectorAll('.annotation-color')].find(element => element.dataset.forId === id);
    if (!input) throw new Error('Per-mark color picker is missing.');
    input.value = color; input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, { id, color });
}
async function colorState(page, id, box = false) {
  return page.eval(({ id, box }) => {
    const row = [...document.querySelectorAll('.annotation')].find(element => element.dataset.annotationId === id);
    const overlay = [...document.querySelectorAll('.box')].find(element => element.dataset.annotationId === id);
    if (!row || box && !overlay) throw new Error('Linked annotation surfaces are missing.');
    return { row: getComputedStyle(row).getPropertyValue('--label-color').trim().toLowerCase(),
      input: row.querySelector('.annotation-color').value.toLowerCase(),
      ...(box ? { box: getComputedStyle(overlay).getPropertyValue('--label-color').trim().toLowerCase() } : {}) };
  }, { id, box });
}
async function visible(page, selector) {
  return page.eval(selector => {
    const element = document.querySelector(selector); if (!element) return false;
    const rect = element.getBoundingClientRect(), style = getComputedStyle(element);
    if (!rect.width || !rect.height || style.visibility === 'hidden' || Number(style.opacity) === 0) return false;
    let left = Math.max(rect.left, 0), right = Math.min(rect.right, innerWidth);
    let top = Math.max(rect.top, 0), bottom = Math.min(rect.bottom, innerHeight);
    for (let parent = element.parentElement; parent; parent = parent.parentElement) {
      const bounds = parent.getBoundingClientRect(), css = getComputedStyle(parent);
      if (/(auto|scroll|hidden|clip)/.test(css.overflowX)) { left = Math.max(left, bounds.left); right = Math.min(right, bounds.right); }
      if (/(auto|scroll|hidden|clip)/.test(css.overflowY)) { top = Math.max(top, bounds.top); bottom = Math.min(bottom, bounds.bottom); }
    }
    return Math.max(0, right - left) * Math.max(0, bottom - top) >= rect.width * rect.height * 0.95;
  }, selector);
}
async function openAdvanced(page) {
  if (!await page.eval(() => document.querySelector('#player-advanced').open)) await click(page, '#player-advanced > summary');
}

async function inputValue(page, selector, value) {
  await page.eval(({ selector, value }) => {
    const input = document.querySelector(selector);
    if (!input) throw new Error(`Missing public input: ${selector}`);
    input.value = String(value);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, { selector, value });
}
async function runImageCardEditing(page, imageSample, original, classes) {
  const row = rowSelector(original.id), form = `${row} .edit-form`;
  const coordinates = ['x', 'y', 'width', 'height'];
  assert.ok(coordinates.some(name => Math.abs(original.target[name] * 10000 - Math.round(original.target[name] * 10000)) > 1e-6),
    'The real mouse-drawn box must exercise coordinates outside the old four-decimal step grid.');
  const changedLabel = classes.find(label => label !== original.label);
  assert.ok(changedLabel);
  const readAnnotation = async () => (await readProject()).project.samples.find(sample => sample.id === imageSample.id)
    .annotations.find(annotation => annotation.id === original.id);
  await click(page, `${row} .annotation-actions button`, 'Изменить');
  assert.equal(await page.eval(selector => document.querySelector(`${selector} details`).open, form), false,
    'Editing the class must work with the default collapsed geometry details.');
  await inputValue(page, `${form} select`, changedLabel);
  const attempt = await page.eval(selector => {
    const form = document.querySelector(selector);
    form.dataset.qaInvalidCount = '0'; form.dataset.qaSubmitCount = '0';
    form.addEventListener('invalid', () => { form.dataset.qaInvalidCount = String(Number(form.dataset.qaInvalidCount) + 1); }, true);
    form.addEventListener('submit', () => { form.dataset.qaSubmitCount = String(Number(form.dataset.qaSubmitCount) + 1); }, true);
    return { details_open: form.querySelector('details').open, fields: [...form.querySelectorAll('input')].map(input => ({
      label: input.closest('label').textContent, value: input.value, step: input.step,
      valid: input.validity.valid, step_mismatch: input.validity.stepMismatch,
    })) };
  }, form);
  await click(page, `${form} button`, 'Применить и принять');
  attempt.after_click = await page.eval(selector => {
    const form = document.querySelector(selector);
    return { editor_closed: !form, ...(form ? { invalid_events: Number(form.dataset.qaInvalidCount),
      submit_events: Number(form.dataset.qaSubmitCount), details_open: form.querySelector('details').open } : {}) };
  }, form);
  evidence.card_edit_attempt = attempt;
  assert.equal(attempt.after_click.editor_closed, true,
    `Card Apply must submit a class edit for an unrounded mouse-drawn box: ${JSON.stringify(attempt)}`);
  await save(page); await reload(page); await choose(page, imageSample.id);
  const relabeled = await readAnnotation();
  assert.deepEqual(relabeled, { ...original, label: changedLabel },
    'Class editing preserves the exact original fractional box, id, color and other metadata after real save/reload.');
  await screenshot(page, 'image-card-class-edited.png');
  check('card Apply changes the class of a real fractional mouse-drawn box with geometry collapsed; exact coordinates survive save/reload',
    { id: original.id, before_label: original.label, after_label: relabeled.label, unchanged_target: relabeled.target });

  await click(page, `${row} .annotation-actions button`, 'Изменить');
  await click(page, `${form} details > summary`);
  const newWidth = original.target.width * 0.8123456789;
  const widthInput = `${form} .edit-grid label:nth-child(3) input`;
  await inputValue(page, widthInput, newWidth);
  await inputValue(page, `${form} select`, original.label);
  await click(page, `${form} button`, 'Применить и принять');
  assert.equal(await page.eval(selector => document.querySelector(selector) === null, form), true,
    'Card Apply must accept a valid precise fractional geometry correction.');
  await save(page); await reload(page); await choose(page, imageSample.id);
  const corrected = await readAnnotation();
  assert.deepEqual(corrected, { ...original, target: { ...original.target, width: newWidth } },
    'Class and target correction persist exact finite input precision with the same annotation id.');
  await waitFor(page, id => !!document.querySelector(`#boxes .box[data-annotation-id="${id}"]`), 'edited image overlay renders', 20000, original.id);
  const overlayWidth = await page.eval(id => {
    const box = document.querySelector(`#boxes .box[data-annotation-id="${id}"]`), plane = document.querySelector('#boxes');
    return box.getBoundingClientRect().width / plane.getBoundingClientRect().width;
  }, original.id);
  assert.ok(Math.abs(overlayWidth - newWidth) < 0.003, 'The reloaded overlay uses the corrected geometry.');
  await screenshot(page, 'image-card-target-edited.png');
  check('card Apply changes class and precise fractional geometry together; same id and corrected overlay survive real reload',
    { id: original.id, target: corrected.target, rendered_width: overlayWidth });

  await click(page, `${row} .annotation-actions button`, 'Изменить');
  await click(page, `${form} details > summary`);
  await inputValue(page, widthInput, 1);
  await click(page, `${form} button`, 'Применить и принять');
  assert.equal(await page.eval(selector => !!document.querySelector(selector), form), true,
    'An invalid box extending beyond the image must leave the editor open.');
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), true,
    'Rejected geometry must not dirty the persisted project.');
  assert.match(await page.eval(() => document.querySelector('#message').textContent), /Рамка.*изображении/);
  assert.equal(await page.eval(() => document.querySelector('#statusbar').classList.contains('error')), true);
  assert.deepEqual(await readAnnotation(), corrected, 'Invalid Apply must preserve the saved annotation.');
  await screenshot(page, 'image-card-invalid-error.png');
  await click(page, `${row} .annotation-actions button`, 'Изменить');
  check('invalid card geometry shows a visible error without closing the editor, dirtying or changing the saved annotation');
}
async function seekLive(page, milliseconds) {
  await inputValue(page, '#media-seek', milliseconds / 1000);
  await waitLiveReady(page);
}
async function waitLiveReady(page) {
  await waitFor(page, () => {
    const video = document.querySelector('#source-video'), overlay = document.querySelector('#live-video-overlay');
    const time = Number(overlay?.dataset.timeMs);
    return video?.readyState >= 2 && !video.seeking && overlay && Number.isFinite(time)
      && !overlay.hidden && Math.abs(time - video.currentTime * 1000) < 100;
  }, 'live video seek and overlay clock settle');
}
async function dragLive(page, from, to) {
  await drag(page, from, to);
  await waitLiveReady(page);
  await waitFor(page, () => !document.querySelector('#save').disabled, 'spatial gesture commits after the pause/frame clock settles');
}
function trackBoxAt(target, milliseconds) {
  if (milliseconds < target.start_ms || milliseconds >= target.end_ms) return null;
  const keys = target.keyframes;
  const box = key => Object.fromEntries(['x', 'y', 'width', 'height'].map(name => [name, key[name]]));
  if (milliseconds <= keys[0].time_ms) return box(keys[0]);
  if (milliseconds >= keys.at(-1).time_ms) return box(keys.at(-1));
  const right = keys.findIndex(key => key.time_ms >= milliseconds), left = right - 1;
  const fraction = (milliseconds - keys[left].time_ms) / (keys[right].time_ms - keys[left].time_ms);
  return Object.fromEntries(['x', 'y', 'width', 'height'].map(name =>
    [name, keys[left][name] + (keys[right][name] - keys[left][name]) * fraction]));
}
async function liveBoxState(page, id) {
  return page.eval(id => {
    const video = document.querySelector('#source-video'), overlay = document.querySelector('#live-video-overlay');
    if (!video || !overlay) throw new Error('Live video plane/overlay is missing.');
    const v = video.getBoundingClientRect(), r = overlay.getBoundingClientRect();
    const scale = Math.min(v.width / video.videoWidth, v.height / video.videoHeight);
    const width = video.videoWidth * scale, height = video.videoHeight * scale;
    const content = { x: v.x + (v.width - width) / 2, y: v.y + (v.height - height) / 2, width, height };
    const element = [...overlay.querySelectorAll('.live-track-box')].find(box => box.dataset.annotationId === id);
    const b = element?.getBoundingClientRect(), css = element && getComputedStyle(element);
    const visible = !!b?.width && !!b?.height && !element.hidden && css.visibility !== 'hidden' && css.display !== 'none';
    return { time_ms: Number(overlay.dataset.timeMs), clock: overlay.dataset.clock,
      seeking: video.seeking, video_time_ms: video.currentTime * 1000, visible,
      plane: { x: r.x, y: r.y, width: r.width, height: r.height }, content,
      letterbox: Math.max(v.width - width, v.height - height),
      ...(visible ? { geometry: { x: (b.x - content.x) / width, y: (b.y - content.y) / height,
        width: b.width / width, height: b.height / height },
        declared: Object.fromEntries(['x', 'y', 'width', 'height'].map(name => [name, Number(element.dataset[name])])) } : {}) };
  }, id);
}
function assertGeometry(actual, expected, message, tolerance = 0.004) {
  for (const name of ['x', 'y', 'width', 'height'])
    assert.ok(Math.abs(actual[name] - expected[name]) <= tolerance,
      `${message} ${name}: actual=${actual[name]}, expected=${expected[name]}`);
}
async function assertTrackProjection(page, annotation) {
  const state = await liveBoxState(page, annotation.id), expected = trackBoxAt(annotation.target, state.time_ms);
  assert.ok(Number.isFinite(state.time_ms) && ['presented', 'approximate'].includes(state.clock));
  assert.equal(state.seeking, false);
  assert.ok(Math.abs(state.time_ms - state.video_time_ms) < 100, 'Overlay clock must belong to the currently decoded playback position.');
  assert.equal(state.visible, !!expected, `Track visibility follows its own [start,end) period at ${state.time_ms}ms.`);
  for (const name of ['x', 'y', 'width', 'height'])
    assert.ok(Math.abs(state.plane[name] - state.content[name]) < 2, `Overlay ${name} follows actual letterboxed video pixels.`);
  if (expected) {
    assertGeometry(state.geometry, expected, 'Rendered live track');
    assertGeometry(state.declared, expected, 'Public geometry readout', 1e-6);
  }
  return state;
}

async function applyTrackPeriod(page, start, end) {
  await waitLiveReady(page);
  const opened = await page.eval(() => {
    const details = document.querySelector('#track-period-start')?.closest('details');
    return !!details && !details.open;
  });
  if (opened) await click(page, '.track-details > summary');
  await inputValue(page, '#track-period-start', start / 1000);
  await inputValue(page, '#track-period-end', end / 1000);
  await click(page, '#track-period-apply');
  if (opened) await click(page, '.track-details > summary');
}
async function videoAnnotations(id) {
  return (await readProject()).project.samples.find(sample => sample.id === id).annotations;
}
async function runVideoTracks(page, videoSample, imageSample, classes) {
  await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'track video decoder');
  await click(page, '#mode-video-track'); await click(page, '#track-new'); await seekLive(page, 1000);
  const initialIds = new Set((await videoAnnotations(videoSample.id)).map(annotation => annotation.id));
  const drawState = await liveBoxState(page, 'not-yet-created');
  const from = { x: drawState.plane.x + drawState.plane.width * 0.12, y: drawState.plane.y + drawState.plane.height * 0.18 };
  const to = { x: drawState.plane.x + drawState.plane.width * 0.34, y: drawState.plane.y + drawState.plane.height * 0.42 };
  await page.eval(() => document.querySelector('#live-video-overlay').addEventListener('pointerdown', () => {
    window.__qaTrackDrawTime = Number(document.querySelector('#live-video-overlay').dataset.timeMs);
  }, { once: true, capture: true }));
  await dragLive(page, from, to); await save(page);
  const drawTime = await page.eval(() => window.__qaTrackDrawTime);
  let annotations = await videoAnnotations(videoSample.id);
  let drawn = annotations.find(annotation => !initialIds.has(annotation.id) && annotation.target.kind === 'video_track');
  assert.ok(drawn, 'Drawing directly over live video creates a spatial track, not a single-frame box.');
  assert.equal(drawn.origin, 'human'); assert.equal(drawn.status, 'accepted');
  const createdState = await liveBoxState(page, drawn.id);
  assert.ok(Math.abs(drawn.target.start_ms - drawTime) < 100, 'Creation settles a frame near the observed pointer-down playback position.');
  assert.equal(drawn.target.start_ms, createdState.time_ms);
  assert.ok(drawn.target.end_ms > drawn.target.start_ms);
  assert.equal(drawn.target.keyframes.length, 1);
  assert.equal(drawn.target.keyframes[0].time_ms, createdState.time_ms);
  assertGeometry(drawn.target.keyframes[0], { x: 0.12, y: 0.18, width: 0.22, height: 0.24 }, 'User-drawn source geometry');
  await applyTrackPeriod(page, 500, 3500); await save(page); await reload(page); await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'drawn track reload decoder');
  await click(page, `${rowSelector(drawn.id)} .annotation-title button`); await seekLive(page, 1500);
  drawn = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === drawn.id);
  assert.equal(drawn.target.start_ms, 500); assert.equal(drawn.target.end_ms, 3500);
  await assertTrackProjection(page, drawn);
  assert.equal(await page.eval(id => document.querySelectorAll(`.object-timeline-row[data-for-id="${id}"]`).length, drawn.id), 1);
  await screenshot(page, 'video-track-created.png');
  check('real drag over live video creates one spatial object with an explicit period and source-normalized geometry that survives reload',
    { id: drawn.id, target: drawn.target });

  await click(page, '#track-keyframe-add');
  await waitLiveReady(page);
  let beforeMove = await liveBoxState(page, drawn.id);
  const body = await point(page, `.live-track-box[data-annotation-id="${drawn.id}"]`);
  const bodyTo = { x: body.x + beforeMove.plane.width * 0.045, y: body.y + beforeMove.plane.height * 0.035 };
  await dragLive(page, body, bodyTo);
  let moved = await liveBoxState(page, drawn.id);
  assertGeometry(moved.geometry, { ...beforeMove.geometry, x: beforeMove.geometry.x + 0.045, y: beforeMove.geometry.y + 0.035 }, 'Moved live object');
  const resize = await point(page, `[data-track-resize="se"][data-for-id="${drawn.id}"]`);
  const resizeTo = { x: resize.x + moved.plane.width * 0.035, y: resize.y + moved.plane.height * 0.025 };
  await dragLive(page, resize, resizeTo);
  const resized = await liveBoxState(page, drawn.id);
  assertGeometry(resized.geometry, { ...moved.geometry, width: moved.geometry.width + 0.035, height: moved.geometry.height + 0.025 }, 'Resized live object');
  await save(page); await reload(page); await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'edited track reload decoder');
  drawn = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === drawn.id);
  assert.equal((await videoAnnotations(videoSample.id)).length, initialIds.size + 1);
  assert.ok(drawn.target.keyframes.some(key => key.time_ms === resized.time_ms));
  assertGeometry(trackBoxAt(drawn.target, resized.time_ms), resized.geometry, 'Persisted keyframe correction');
  await seekLive(page, resized.time_ms); await assertTrackProjection(page, drawn);
  check('live object movement and corner resizing edit the same spatial id and persist an explicit keyframe at the displayed clock',
    { id: drawn.id, time_ms: resized.time_ms, keyframes: drawn.target.keyframes });

  const setup = await readProject(), stamp = Date.now();
  const first = { id: `manual-track-a-${stamp}`, label: classes[0], color: '#D14B56', status: 'proposed', origin: 'model',
    producer: 'manual-keyframe-fixture@1', confidence: 0.61, target: { kind: 'video_track', start_ms: 500, end_ms: 3500, keyframes: [
      { time_ms: 1000, x: 0.1, y: 0.15, width: 0.2, height: 0.2 },
      { time_ms: 3000, x: 0.5, y: 0.45, width: 0.25, height: 0.25 }] } };
  const second = { id: `manual-track-b-${stamp}`, label: classes[1], color: '#2B806C', status: 'proposed', origin: 'model',
    producer: 'separate-object-fixture@1', confidence: 0.42, target: { kind: 'video_track', start_ms: 2000, end_ms: 4500, keyframes: [
      { time_ms: 2500, x: 0.68, y: 0.12, width: 0.18, height: 0.25 }] } };
  setup.project.samples.find(sample => sample.id === videoSample.id).annotations.push(first, second);
  const imported = await fetch(new URL('/api/project', target), { method: 'POST', redirect: 'error',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': setup.etag }, body: JSON.stringify(setup.project) });
  assert.equal(imported.status, 200);
  await reload(page); await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'manual anchor fixture decoder');
  const probes = [];
  for (const requested of [200, 750, 1800, 2500, 3200, 4000, 4700]) {
    await seekLive(page, requested);
    const a = await assertTrackProjection(page, first), b = await assertTrackProjection(page, second);
    probes.push({ requested_ms: requested, time_ms: a.time_ms, first_visible: a.visible, second_visible: b.visible });
  }
  assert.equal(await page.eval(() => document.querySelectorAll('.object-timeline-row').length), 3,
    'Each video object gets a separate spatial period lane, independent of non-spatial segments.');
  check('separate object periods follow manual linear anchors with edge hold and hide before appearance/after disappearance on real seeks', { probes });

  await seekLive(page, 1200);
  const playStart = await assertTrackProjection(page, first);
  await click(page, '#media-play');
  await waitFor(page, () => !document.querySelector('#source-video').paused && document.querySelector('#source-video').currentTime > 1.5,
    'live playback advances through keyframe interpolation');
  await click(page, '#media-play');
  const playEnd = await assertTrackProjection(page, first);
  assert.ok(playEnd.time_ms > playStart.time_ms + 200 && playEnd.geometry.x > playStart.geometry.x + 0.02,
    'The rendered object actually moves as video frames play.');
  await screenshot(page, 'video-track-playing.png');
  check('real video playback moves the live object between manual anchors at the presented overlay clock',
    { start_ms: playStart.time_ms, end_ms: playEnd.time_ms, start_x: playStart.geometry.x, end_x: playEnd.geometry.x });

  const alignments = [];
  for (const viewport of [{ width: 1440, height: 760 }, { width: 1440, height: 900 },
    { width: 1100, height: 900 }, { width: 1440, height: 1000 }]) {
    await page.setViewport(viewport);
    await page.eval(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await seekLive(page, 2500);
    const aligned = await assertTrackProjection(page, first);
    await assertTrackProjection(page, second);
    alignments.push({ ...viewport, letterbox_px: aligned.letterbox, plane: aligned.plane, content: aligned.content });
  }
  assert.ok(alignments.some(alignment => alignment.letterbox_px > 10), 'QA must exercise real letterboxing, not only matching aspect ratios.');
  await screenshot(page, 'video-track-letterbox.png');
  check('live object geometry stays aligned to decoded video content through letterboxing and viewport resizing', { alignments });

  await click(page, `${rowSelector(first.id)} .annotation-title button`); await seekLive(page, 2000);
  const firstBefore = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id);
  const noOp = await point(page, `.live-track-box[data-annotation-id="${first.id}"]`);
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...noOp });
  await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', ...noOp, button: 'left', buttons: 1, clickCount: 1 });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: noOp.x + 30, y: noOp.y + 20, button: 'left', buttons: 1 });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...noOp, button: 'left', buttons: 1 });
  await releaseMouse(page, noOp);
  await waitLiveReady(page);
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), true, 'Out-and-back spatial drag must not add a redundant anchor or accept a model proposal.');
  assert.deepEqual((await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id), firstBefore);
  const correctionBefore = await liveBoxState(page, first.id), correction = await point(page, `.live-track-box[data-annotation-id="${first.id}"]`);
  await dragLive(page, correction, { x: correction.x + correctionBefore.plane.width * 0.04, y: correction.y + correctionBefore.plane.height * 0.02 });
  const correctionAfter = await liveBoxState(page, first.id);
  assertGeometry(correctionAfter.geometry, { ...correctionBefore.geometry, x: correctionBefore.geometry.x + 0.04, y: correctionBefore.geometry.y + 0.02 }, 'Model object correction');
  await save(page); await reload(page); await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'corrected model track decoder');
  annotations = await videoAnnotations(videoSample.id);
  let corrected = annotations.find(annotation => annotation.id === first.id);
  assert.equal(corrected.status, 'accepted'); assert.equal(corrected.origin, 'human');
  assert.equal(Object.hasOwn(corrected, 'producer'), false); assert.equal(Object.hasOwn(corrected, 'confidence'), false);
  assert.equal(corrected.color, first.color); assert.equal(corrected.label, first.label);
  assert.deepEqual(corrected.target.keyframes.filter(key => key.time_ms !== correctionAfter.time_ms), first.target.keyframes);
  assertGeometry(corrected.target.keyframes.find(key => key.time_ms === correctionAfter.time_ms), correctionAfter.geometry, 'Corrected explicit anchor');
  assert.deepEqual(annotations.find(annotation => annotation.id === second.id), second);
  check('no-op spatial drag preserves model metadata; real keyframe correction retains object id/color and records accepted human origin',
    { id: corrected.id, time_ms: correctionAfter.time_ms, keyframes: corrected.target.keyframes });

  await click(page, `${rowSelector(first.id)} .annotation-title button`);
  const beforeTrim = structuredClone(corrected.target);
  await applyTrackPeriod(page, 1200, 2700); await save(page);
  corrected = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id);
  assert.equal(corrected.target.start_ms, 1200); assert.equal(corrected.target.end_ms, 2700);
  assert.ok(corrected.target.keyframes.every(key => key.time_ms >= 1200 && key.time_ms <= 2700));
  assertGeometry(trackBoxAt(corrected.target, 1200), trackBoxAt(beforeTrim, 1200), 'Trimmed appearance geometry', 1e-6);
  assertGeometry(corrected.target.keyframes.at(-1), trackBoxAt(beforeTrim, 2700), 'Trimmed disappearance anchor', 1e-6);
  await seekLive(page, 2100);
  const boundaryTime = (await liveBoxState(page, first.id)).time_ms;
  await applyTrackPeriod(page, corrected.target.start_ms, boundaryTime); await save(page);
  corrected = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id);
  assert.equal(corrected.target.end_ms, boundaryTime);
  const atEnd = await assertTrackProjection(page, corrected);
  assert.equal(atEnd.time_ms, boundaryTime); assert.equal(atEnd.visible, false, 'The object is hidden at its exact exclusive end time.');
  await screenshot(page, 'video-track-exclusive-end.png');
  check('editing an object period clips anchors using boundary interpolation and hides the object at the exact exclusive end',
    { id: corrected.id, target: corrected.target, displayed_end_ms: boundaryTime });

  await click(page, `${rowSelector(first.id)} .annotation-title button`);
  await waitLiveReady(page);
  const priorKeys = structuredClone(corrected);
  const interior = corrected.target.keyframes.find(key => key.time_ms > corrected.target.start_ms && key.time_ms < corrected.target.end_ms);
  assert.ok(interior, 'Correction fixture retains an interior keyframe to test deletion.');
  if (!await page.eval(() => document.querySelector('.track-details').open)) await click(page, '.track-details > summary');
  await click(page, `.track-keyframe-delete[data-time-ms="${interior.time_ms}"]`); await save(page);
  const removedKey = (await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id);
  assert.equal(removedKey.target.keyframes.length, priorKeys.target.keyframes.length - 1);
  assert.equal(removedKey.id, priorKeys.id);
  await click(page, '#media-time'); await key(page, 'KeyZ', 'z', 2); await save(page);
  assert.deepEqual((await videoAnnotations(videoSample.id)).find(annotation => annotation.id === first.id), priorKeys);
  const beforeDelete = await videoAnnotations(videoSample.id);
  await click(page, `.annotation-delete[data-for-id="${second.id}"]`); await save(page);
  assert.deepEqual(await videoAnnotations(videoSample.id), beforeDelete.filter(annotation => annotation.id !== second.id));
  await click(page, '#media-time'); await key(page, 'KeyZ', 'z', 2); await save(page);
  assert.deepEqual(await videoAnnotations(videoSample.id), beforeDelete, 'Undo restores the full proposed track target/color/provenance and every other object.');
  await screenshot(page, 'video-track-undo.png');
  check('keyframe and whole-object deletion affect the selected identity only; Undo restores exact anchors, periods and model provenance');

  await seekLive(page, 4000); await assertTrackProjection(page, corrected); await assertTrackProjection(page, second);
  await choose(page, imageSample.id);
  assert.equal(await page.eval(() => document.querySelector('#live-video-overlay')), null, 'Navigation disposes the live video overlay.');
  await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'track navigation return decoder');
  await seekLive(page, 200);
  await assertTrackProjection(page, corrected); await assertTrackProjection(page, second);
  await seekLive(page, 2500); await assertTrackProjection(page, corrected); await assertTrackProjection(page, second);
  await reload(page); await choose(page, videoSample.id);
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'final spatial track reload decoder');
  assert.deepEqual(await videoAnnotations(videoSample.id), beforeDelete);
  await seekLive(page, 2500); await assertTrackProjection(page, corrected); await assertTrackProjection(page, second);
  await screenshot(page, 'video-track-reloaded.png');
  check('seeking and sample navigation never reuse stale object geometry; complete spatial tracks survive a real browser reload');
}

async function timelineGeometry(page) {
  return page.eval(() => {
    const timeline = document.querySelector('#timeline');
    timeline.scrollIntoView({ block: 'center', inline: 'nearest' });
    const rect = timeline.getBoundingClientRect();
    return { x: rect.x, y: rect.y, width: rect.width, height: rect.height,
      start: Number(timeline.dataset.startMs), end: Number(timeline.dataset.endMs),
      zoom: Number(timeline.dataset.zoom) };
  });
}
function timePoint(geometry, milliseconds, lane = 0.82) {
  return { x: geometry.x + (milliseconds - geometry.start) / (geometry.end - geometry.start) * geometry.width,
    y: geometry.y + geometry.height * lane };
}
function mappedTime(geometry, position) {
  return Math.round(geometry.start + (position.x - geometry.x) / geometry.width * (geometry.end - geometry.start));
}
async function holdMouse(page, from, to) {
  await page.eval(() => {
    document.querySelector('#timeline').addEventListener('pointerdown', event => {
      window.__qaTimelinePointerId = event.pointerId;
    }, { once: true, capture: true });
  });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...from });
  await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', ...from, button: 'left', buttons: 1, clickCount: 1 });
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...to, button: 'left', buttons: 1 });
}
async function releaseMouse(page, position) {
  await page.send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...position, button: 'left', buttons: 0, clickCount: 1 });
}
async function draftState(page) {
  return page.eval(() => {
    const summary = document.querySelector('#draft-target-summary');
    return { ...summary.dataset, count: document.querySelectorAll('.annotation').length,
      saveDisabled: document.querySelector('#save').disabled };
  });
}
function assertSegment(actual, expected, message) {
  assert.equal(actual.kind, 'segment', message);
  assert.ok(Math.abs(actual.start_ms - expected.start_ms) <= 1, `${message}: start ${actual.start_ms} vs ${expected.start_ms}`);
  assert.ok(Math.abs(actual.end_ms - expected.end_ms) <= 1, `${message}: end ${actual.end_ms} vs ${expected.end_ms}`);
}
async function runTimelineGestures(page, audioSample, samples, classes) {
  await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'gesture audio decoder');
  const before = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  const beforeIds = new Set(before.map(annotation => annotation.id));
  let geometry = await timelineGeometry(page);
  const from = timePoint(geometry, geometry.start + (geometry.end - geometry.start) * 0.73);
  const to = timePoint(geometry, geometry.start + (geometry.end - geometry.start) * 0.92);
  await drag(page, from, to);
  let state = await draftState(page);
  assert.equal(state.count, before.length + 1, 'Releasing a direct drag creates exactly one annotation without Add.');
  assert.equal(state.mode, 'selected'); assert.equal(state.saved, 'true');
  assert.equal(await page.eval(() => document.querySelector('#add-segment').disabled), true);
  await save(page);
  let annotations = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  let created = annotations.find(annotation => !beforeIds.has(annotation.id));
  assert.ok(created); assert.equal(created.status, 'accepted'); assert.equal(created.origin, 'human');
  assertSegment(created.target, { start_ms: mappedTime(geometry, from), end_ms: mappedTime(geometry, to) }, 'Direct drag source time');
  await reload(page); await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'created interval reload decoder');
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations.find(annotation => annotation.id === created.id), created);
  await click(page, `${rowSelector(created.id)} .annotation-title button`);
  assert.equal(await page.eval(() => document.querySelector('#add-segment').disabled), true,
    'Selecting a saved interval after reload disables Add until an explicit I/O draft.');
  await screenshot(page, 'timeline-direct-create.png');
  check('direct timeline drag creates exactly one accepted interval on release and persists without I/O/Add', { id: created.id, target: created.target });

  const fixedCount = annotations.length;
  geometry = await timelineGeometry(page);
  const startHandle = await point(page, `[data-segment-boundary="start"][data-for-id="${created.id}"]`);
  const startTo = { ...timePoint(geometry, created.target.start_ms - 180), y: startHandle.y };
  await drag(page, startHandle, startTo);
  state = await draftState(page); assert.equal(state.count, fixedCount); assert.equal(state.mode, 'selected');
  const afterStart = Number(state.startMs);
  assert.ok(Math.abs(afterStart - (created.target.start_ms + mappedTime(geometry, startTo) - mappedTime(geometry, startHandle))) <= 1,
    'Start resizing preserves the pointer grab offset.');
  const endHandle = await point(page, `[data-segment-boundary="end"][data-for-id="${created.id}"]`);
  const endTo = { ...timePoint(geometry, created.target.end_ms + 90), y: endHandle.y };
  await drag(page, endHandle, endTo);
  state = await draftState(page); assert.equal(state.count, fixedCount);
  const resized = { start_ms: afterStart, end_ms: Number(state.endMs) };
  assert.ok(Math.abs(resized.end_ms - (created.target.end_ms + mappedTime(geometry, endTo) - mappedTime(geometry, endHandle))) <= 1,
    'End resizing preserves the pointer grab offset.');
  const body = await point(page, `#timeline .timeline-segment[data-annotation-id="${created.id}"]`);
  const moved = { x: body.x - geometry.width * 0.075, y: body.y };
  const delta = mappedTime(geometry, moved) - mappedTime(geometry, body);
  await drag(page, body, moved);
  state = await draftState(page); assert.equal(state.count, fixedCount);
  await save(page); await reload(page); await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'edited audio reload decoder');
  annotations = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  const edited = annotations.find(annotation => annotation.id === created.id);
  assert.equal(annotations.length, fixedCount); assert.equal(edited.id, created.id);
  assertSegment(edited.target, { start_ms: resized.start_ms + delta, end_ms: resized.end_ms + delta }, 'Body translation uses same interval');
  assert.equal(edited.target.end_ms - edited.target.start_ms, resized.end_ms - resized.start_ms);
  await click(page, `${rowSelector(created.id)} .annotation-title button`);
  await screenshot(page, 'timeline-same-id-edit.png');
  check('selected start/end handles and body drag edit the same id without duplicates and retain duration on movement', { id: created.id, target: edited.target });

  const setup = await readProject(), modelId = `timeline-model-${Date.now()}`;
  const model = { id: modelId, label: classes[1], color: '#6A35A0', status: 'proposed', origin: 'model',
    confidence: 0.61, producer: 'timeline-qa@1', target: { kind: 'segment', start_ms: 600, end_ms: 1300 } };
  setup.project.samples.find(sample => sample.id === audioSample.id).annotations.push(model);
  const imported = await fetch(new URL('/api/project', target), { method: 'POST', redirect: 'error',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': setup.etag }, body: JSON.stringify(setup.project) });
  assert.equal(imported.status, 200);
  await reload(page); await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'model interval decoder');
  await click(page, `${rowSelector(modelId)} .annotation-title button`);
  geometry = await timelineGeometry(page);
  for (const boundary of ['start', 'end']) {
    const modelHandle = await point(page, `[data-segment-boundary="${boundary}"][data-for-id="${modelId}"]`);
    await holdMouse(page, modelHandle, { x: modelHandle.x + 30, y: modelHandle.y });
    assert.equal((await draftState(page)).mode, 'editing');
    await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...modelHandle, button: 'left', buttons: 1 });
    await releaseMouse(page, modelHandle);
    assert.equal((await draftState(page)).saveDisabled, true,
      `${boundary}: returning to the same pointer pixel must not dirty or accept the proposal.`);
    assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations.find(annotation => annotation.id === modelId), model);
  }
  check('both model boundary handles dragged 30px out and back to the same pointer pixel are exact no-ops preserving status/color/provenance');

  const cancelBaseline = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  let handle = await point(page, `[data-segment-boundary="end"][data-for-id="${modelId}"]`);
  let cancelTo = { x: handle.x + 60, y: handle.y };
  await holdMouse(page, handle, cancelTo); await key(page, 'Escape', 'Escape'); await releaseMouse(page, cancelTo);
  assert.equal((await draftState(page)).saveDisabled, true);
  geometry = await timelineGeometry(page);
  let cancelFrom = timePoint(geometry, 1550), cancelEnd = timePoint(geometry, 1850);
  await holdMouse(page, cancelFrom, cancelEnd);
  await page.eval(() => document.querySelector('#timeline').dispatchEvent(new PointerEvent('pointercancel',
    { pointerId: window.__qaTimelinePointerId, bubbles: true })));
  await releaseMouse(page, cancelEnd);
  assert.equal((await draftState(page)).saveDisabled, true);
  assert.equal((await draftState(page)).count, cancelBaseline.length);
  const audioIndex = samples.findIndex(sample => sample.id === audioSample.id);
  const navigationSample = samples[audioIndex > 0 ? audioIndex - 1 : audioIndex + 1];
  await holdMouse(page, cancelFrom, cancelEnd);
  await key(page, audioIndex > 0 ? 'KeyK' : 'KeyJ', audioIndex > 0 ? 'k' : 'j'); await releaseMouse(page, cancelEnd);
  assert.equal(await page.eval(() => document.querySelector('#sample-title').textContent), navigationSample.id, 'Keyboard navigation occurs during active capture.');
  await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'cancelled navigation audio reload');
  assert.equal((await draftState(page)).saveDisabled, true);
  assert.equal((await draftState(page)).count, cancelBaseline.length);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations, cancelBaseline);
  check('Escape, pointercancel and real keyboard navigation cancel active drags without phantom annotations or metadata changes');

  await click(page, `${rowSelector(modelId)} .annotation-title button`);
  geometry = await timelineGeometry(page);
  handle = await point(page, `[data-segment-boundary="end"][data-for-id="${modelId}"]`);
  const correctedEnd = { ...timePoint(geometry, 1450), y: handle.y };
  await drag(page, handle, correctedEnd); await save(page); await reload(page); await choose(page, audioSample.id);
  annotations = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  const corrected = annotations.find(annotation => annotation.id === modelId);
  assert.equal(annotations.length, cancelBaseline.length);
  assert.deepEqual(corrected, { id: model.id, label: model.label, color: model.color, status: 'accepted', origin: 'human',
    target: { kind: 'segment', start_ms: model.target.start_ms,
      end_ms: model.target.end_ms + mappedTime(geometry, correctedEnd) - mappedTime(geometry, handle) } });
  check('changing a model boundary corrects the same annotation to accepted human origin and clears confidence/producer', { id: modelId, target: corrected.target });

  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'zoom interval decoder');
  for (let index = 0; index < 4; index++) await click(page, '#timeline-zoom-in');
  await click(page, '#timeline-window');
  geometry = await timelineGeometry(page);
  assert.ok(geometry.zoom >= 16 && geometry.end - geometry.start < 250 && geometry.start > 0);
  const zoomBefore = new Set(annotations.map(annotation => annotation.id));
  const zoomFrom = timePoint(geometry, geometry.start + (geometry.end - geometry.start) * 0.82);
  const zoomTo = timePoint(geometry, geometry.start + (geometry.end - geometry.start) * 0.21);
  await drag(page, zoomFrom, zoomTo); await save(page);
  annotations = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  const zoomCreated = annotations.find(annotation => !zoomBefore.has(annotation.id));
  assert.ok(zoomCreated, 'Zoomed reverse drag creates an interval.');
  assertSegment(zoomCreated.target, { start_ms: mappedTime(geometry, zoomTo), end_ms: mappedTime(geometry, zoomFrom) }, 'Zoomed source time');
  assert.ok(zoomCreated.target.start_ms >= geometry.start && zoomCreated.target.end_ms <= geometry.end);
  await screenshot(page, 'timeline-zoom-precision.png');
  await reload(page); await choose(page, audioSample.id);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations.find(annotation => annotation.id === zoomCreated.id), zoomCreated);
  check('zoomed and panned reverse drag maps outer-rectangle coordinates to integer source milliseconds and persists',
    { zoom: geometry.zoom, visible_start_ms: geometry.start, visible_end_ms: geometry.end, target: zoomCreated.target });

  const deleteSetup = await readProject(), deleteId = `delete-model-${Date.now()}`;
  const deleteOthers = deleteSetup.project.samples.find(sample => sample.id === audioSample.id).annotations;
  const deleteOriginal = { id: deleteId, label: classes[0], color: '#C56E28', status: 'proposed', origin: 'model',
    confidence: 0.73, producer: 'delete-qa@1', target: { kind: 'segment', start_ms: 200, end_ms: 500 } };
  deleteOthers.push(deleteOriginal);
  const deleteImport = await fetch(new URL('/api/project', target), { method: 'POST', redirect: 'error',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': deleteSetup.etag }, body: JSON.stringify(deleteSetup.project) });
  assert.equal(deleteImport.status, 200);
  await reload(page); await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'delete interval decoder');
  await click(page, `${rowSelector(deleteId)} .annotation-title button`);
  await click(page, `.annotation-delete[data-for-id="${deleteId}"]`);
  assert.equal(await page.eval(id => document.querySelector(`.annotation[data-annotation-id="${id}"]`) === null
    && document.querySelector(`#timeline [data-annotation-id="${id}"]`) === null, deleteId), true);
  await save(page);
  let deleted = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  assert.deepEqual(deleted, deleteOthers.filter(annotation => annotation.id !== deleteId));
  await click(page, '#media-time'); await key(page, 'KeyZ', 'z', 2); await save(page);
  const restored = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  assert.deepEqual(restored, deleteOthers, 'Undo restores exact annotation metadata, order and every other annotation.');
  assert.deepEqual(restored.find(annotation => annotation.id === deleteId), deleteOriginal);
  await screenshot(page, 'timeline-delete-undo.png');
  check('card deletion removes the real interval and Undo restores exact proposed model metadata/color/order without touching other marks');

  await click(page, `${rowSelector(deleteId)} .annotation-title button`);
  await openAdvanced(page); await click(page, '#segment-start'); await key(page, 'Delete', 'Delete');
  assert.equal((await draftState(page)).count, deleteOthers.length, 'Delete within a focused numeric input edits that input only.');
  assert.equal((await draftState(page)).saveDisabled, true);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations, restored);
  await click(page, '#player-advanced > summary');
  await click(page, `${rowSelector(deleteId)} .annotation-title button`);
  await key(page, 'Delete', 'Delete'); await save(page); await reload(page); await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelector('#source-audio')?.readyState >= 2, 'deleted interval reload decoder');
  deleted = (await readProject()).project.samples.find(sample => sample.id === audioSample.id).annotations;
  assert.deepEqual(deleted, restored.filter(annotation => annotation.id !== deleteId));
  assert.equal(await page.eval(id => document.querySelector(`.annotation[data-annotation-id="${id}"]`) === null
    && document.querySelector(`#timeline [data-annotation-id="${id}"]`) === null, deleteId), true);
  assert.equal(await page.eval(() => document.querySelectorAll('#draft-region:not([hidden])').length), 0, 'Deleting the selected interval leaves no ghost draft.');
  await screenshot(page, 'timeline-deleted-reloaded.png');
  check('Delete respects input focus; selected interval deletion persists after real reload with no card, timeline marker or ghost draft');
}

let browser, page;
const networkErrors = [];
try {
  const html = await readServedHtml();
  evidence.served_html_sha256 = html.sha256;
  evidence.served_html_bytes = html.bytes;
  const initial = await readProject();
  const textSample = initial.project.samples.find(sample => sample.kind === 'text');
  const imageSample = initial.project.samples.find(sample => sample.kind === 'image');
  const videoSample = initial.project.samples.find(sample => sample.kind === 'video');
  const audioSample = initial.project.samples.find(sample => sample.kind === 'audio');
  assert.ok(textSample && imageSample && videoSample && audioSample, 'QA project needs text, image, decodable video, and audio.');
  assert.ok(initial.project.classes.length >= 2, 'QA project needs at least two classes.');
  const unicodeMatch = /[\u{10000}-\u{10ffff}]/u.exec(textSample.text);
  assert.ok(unicodeMatch, 'QA text must include a supplementary Unicode code point.');
  const expectedStart = Buffer.byteLength(textSample.text.slice(0, unicodeMatch.index), 'utf8');
  const expectedEnd = expectedStart + Buffer.byteLength(unicodeMatch[0], 'utf8');
  const proposalId = `browser-qa-${Date.now()}`;
  const producer = `${proposalId}@1`;
  textSample.annotations.push({
    id: proposalId, label: initial.project.classes[0], status: 'proposed', origin: 'model',
    confidence: 0.37, producer, target: { kind: 'class' },
  });
  const overlapFixtures = [
    { id: `overlap-a-${Date.now()}`, label: initial.project.classes[0], color: '#D14B56',
      target: { kind: 'box', x: 0.18, y: 0.18, width: 0.42, height: 0.45 } },
    { id: `overlap-b-${Date.now()}`, label: initial.project.classes[1], color: '#2B806C',
      target: { kind: 'box', x: 0.4, y: 0.35, width: 0.4, height: 0.45 } },
  ];
  imageSample.annotations.push(...overlapFixtures.map(annotation => ({ ...annotation, status: 'accepted', origin: 'human' })));
  const setup = await fetch(new URL('/api/project', target), {
    method: 'POST', redirect: 'error',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': initial.etag },
    body: JSON.stringify(initial.project),
  });
  assert.equal(setup.status, 200, `QA setup failed: ${await setup.text()}`);

  browser = await Browser.launch();
  page = await browser.newPage({ width: 1440, height: 1000 });
  browser.on(page.sessionId, 'Runtime.consoleAPICalled', event => {
    if (event.type === 'error') page.consoleErrors.push(event.args.map(argument => argument.value ?? argument.description ?? '').join(' '));
  });
  await page.send('Network.enable');
  browser.on(page.sessionId, 'Network.loadingFailed', event => {
    if (event.errorText !== 'net::ERR_ABORTED') networkErrors.push(event.errorText);
  });
  browser.on(page.sessionId, 'Network.responseReceived', event => {
    const url = new URL(event.response.url);
    if (url.origin === target.origin && /^\/(api|asset)\//.test(url.pathname) && event.response.status >= 400)
      networkErrors.push(`${event.response.status} ${url.pathname}`);
  });
  await page.goto(target.href);
  await waitFor(page, () => document.querySelectorAll('.sample-row').length > 0, 'project loads');
  const firstSample = initial.project.samples[0];
  assert.ok(['video', 'audio'].includes(firstSample.kind), 'QA fixture must start with video/audio to exercise initial mode selection.');
  await waitFor(page, selector => {
    const media = document.querySelector(selector); return media?.readyState >= 1 && Number.isFinite(media.duration);
  }, 'initial media-first sample decodes without navigation', 20000, `#source-${firstSample.kind}`);
  assert.equal(await page.eval(() => document.querySelector('#sample-title').textContent), firstSample.id);
  assert.equal(await page.eval(() => document.querySelector('.mode[aria-pressed="true"]').textContent),
    firstSample.kind === 'video' ? 'Объекты видео' : 'Отрезок');
  assert.equal(await page.eval(() => document.querySelector('.work').dataset.mode),
    firstSample.kind === 'video' ? 'video_track' : 'segment');
  assert.equal(await visible(page, '#draft-region'), false);
  assert.match(await page.eval(() => document.querySelector('#workflow-note').textContent),
    firstSample.kind === 'video' ? /объект|рамк|обвед/i : /протяните.*отрезок/i);
  await screenshot(page, 'startup-media-first.png');
  check('first media opens in its intended video-object/audio-interval mode with instructions and no phantom draft before any sample click', { kind: firstSample.kind, id: firstSample.id });
  await choose(page, textSample.id);
  const originalModel = (await readProject()).project.samples.find(sample => sample.id === textSample.id).annotations.find(annotation => annotation.id === proposalId);
  await click(page, `${rowSelector(proposalId)} .annotation-title button`);
  await setAnnotationColor(page, proposalId, '#B75C36');
  assert.deepEqual(await colorState(page, proposalId), { row: '#b75c36', input: '#b75c36' });
  await save(page);
  await reload(page); await choose(page, textSample.id);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === textSample.id).annotations.find(annotation => annotation.id === proposalId),
    { ...originalModel, color: '#b75c36' }, 'Proposed model color is display metadata only.');
  await click(page, '.annotation-actions button', 'Принять', producer);
  await save(page);
  let current = (await readProject()).project;
  let annotation = current.samples.find(sample => sample.id === textSample.id).annotations.find(value => value.id === proposalId);
  assert.equal(annotation.status, 'accepted');
  assert.equal(annotation.origin, 'model');
  assert.equal(annotation.confidence, 0.37);
  assert.equal(annotation.producer, producer);
  check('accept proposal, save, preserve model provenance');

  await reload(page);
  await waitFor(page, () => document.querySelector('#save-state').textContent === 'Все правки сохранены', 'reload completes');
  await choose(page, textSample.id);
  const proposalStatus = await page.eval(producer => [...document.querySelectorAll('.annotation')].find(node => node.textContent.includes(producer))?.querySelector('.status')?.textContent, producer);
  assert.equal(proposalStatus, 'Принято');
  check('accepted proposal survives browser reload');

  const acceptedModel = (await readProject()).project.samples.find(sample => sample.id === textSample.id).annotations.find(annotation => annotation.id === proposalId);
  await click(page, `${rowSelector(proposalId)} .annotation-title button`);
  await setAnnotationColor(page, proposalId, '#286DA8');
  await save(page); await reload(page); await choose(page, textSample.id);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === textSample.id).annotations.find(annotation => annotation.id === proposalId),
    { ...acceptedModel, color: '#286da8' }, 'Accepted model color edit preserves all provenance and review fields.');
  assert.deepEqual(await colorState(page, proposalId), { row: '#286da8', input: '#286da8' });
  check('per-mark color changes persist through real reload for proposed/accepted models without changing provenance/status');

  await click(page, '.annotation-actions button', 'Изменить', producer);
  await click(page, '.edit-form button', 'Применить и принять', producer);
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), true, 'A no-op edit must not rewrite model provenance.');
  assert.equal(await page.eval(() => document.querySelectorAll('.edit-form').length), 0, 'No-op edit closes its editor.');
  assert.ok(await page.eval(producer => [...document.querySelectorAll('.annotation')].some(node => node.textContent.includes(producer)), producer));
  check('unchanged edit preserves provenance and does not create a dirty revision');

  await click(page, '.annotation-actions button', 'Изменить', producer);
  await page.eval(({ producer, label }) => {
    const row = [...document.querySelectorAll('.annotation')].find(node => node.textContent.includes(producer));
    const select = row.querySelector('.edit-form select');
    select.value = label;
    select.dispatchEvent(new Event('change', { bubbles: true }));
  }, { producer, label: initial.project.classes[1] });
  await click(page, '.edit-form button', 'Применить и принять', producer);
  await save(page);
  annotation = (await readProject()).project.samples.find(sample => sample.id === textSample.id).annotations.find(value => value.id === proposalId);
  assert.equal(annotation.label, initial.project.classes[1]);
  assert.equal(annotation.status, 'accepted');
  assert.equal(annotation.origin, 'human');
  assert.equal(Object.hasOwn(annotation, 'confidence'), false);
  assert.equal(Object.hasOwn(annotation, 'producer'), false);
  check('actual label correction records human origin and clears model confidence/producer');

  await click(page, '.mode', 'Фрагмент');
  await page.eval(({ start, end }) => {
    const content = document.querySelector('#text-content');
    content.focus();
    const walker = document.createTreeWalker(content, NodeFilter.SHOW_TEXT);
    const nodes = []; let node;
    while ((node = walker.nextNode())) nodes.push(node);
    function locate(offset) {
      for (const node of nodes) {
        if (offset <= node.textContent.length) return [node, offset];
        offset -= node.textContent.length;
      }
      throw new Error('Text selection offset exceeds DOM text.');
    }
    const [a, offsetA] = locate(start), [b, offsetB] = locate(end);
    const range = document.createRange(); range.setStart(a, offsetA); range.setEnd(b, offsetB);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
  }, { start: unicodeMatch.index, end: unicodeMatch.index + unicodeMatch[0].length });
  await waitFor(page, () => !document.querySelector('#add-label').disabled, 'UTF-8 range selection');
  assert.ok((await page.eval(() => document.querySelector('#selection-note').textContent)).includes(`[${expectedStart}, ${expectedEnd})`));
  const beforeSpan = await page.eval(() => document.querySelectorAll('.annotation').length);
  await click(page, '#add-label');
  assert.equal(await page.eval(() => document.querySelectorAll('.annotation').length), beforeSpan + 1);
  await page.eval(() => document.querySelector('#text-content').focus());
  await key(page, 'KeyZ', 'z', 2);
  assert.equal(await page.eval(() => document.querySelectorAll('.annotation').length), beforeSpan);
  await key(page, 'KeyZ', 'Z', 10);
  assert.equal(await page.eval(() => document.querySelectorAll('.annotation').length), beforeSpan + 1);
  await screenshot(page, 'text-span.png');
  await save(page);
  current = (await readProject()).project;
  const textAnnotations = current.samples.find(sample => sample.id === textSample.id).annotations;
  annotation = textAnnotations.find(value => value.target.kind === 'text_span' && value.target.start === expectedStart && value.target.end === expectedEnd);
  assert.ok(annotation);
  assert.equal(annotation.origin, 'human');
  assert.equal(annotation.status, 'accepted');
  assert.equal(Buffer.from(textSample.text).subarray(annotation.target.start, annotation.target.end).toString('utf8'), unicodeMatch[0]);
  check('supplementary Unicode selection produces exact UTF-8 bytes; keyboard undo/redo; save', { start: expectedStart, end: expectedEnd });

  await choose(page, imageSample.id);
  await waitFor(page, () => document.querySelector('#source-image')?.naturalWidth > 0, 'image decodes');
  const initialImageWidth = await page.eval(() => document.querySelector('#visual-plane').getBoundingClientRect().width);
  for (let i = 0; i < 4; i++) {
    if (await page.eval(() => document.querySelector('#zoom-in').disabled)) break;
    await click(page, '#zoom-in');
  }
  assert.ok(await page.eval(() => document.querySelector('#visual-plane').getBoundingClientRect().width) > initialImageWidth * 1.2,
    'Image zoom changes actual rendered geometry.');
  await click(page, '#view-pan');
  assert.equal(await page.eval(() => document.querySelector('#view-pan').getAttribute('aria-pressed')), 'true');
  const beforePan = await page.eval(() => {
    const plane = document.querySelector('#visual-plane').getBoundingClientRect();
    const viewport = document.querySelector('#visual-viewport').getBoundingClientRect();
    return { x: plane.x, y: plane.y, center: { x: viewport.x + viewport.width / 2, y: viewport.y + viewport.height / 2 } };
  });
  const beforePanAnnotations = await page.eval(() => document.querySelectorAll('.annotation').length);
  await drag(page, beforePan.center, { x: beforePan.center.x + 60, y: beforePan.center.y + 35 });
  const afterPan = await page.eval(() => {
    const rect = document.querySelector('#visual-plane').getBoundingClientRect(); return { x: rect.x, y: rect.y };
  });
  assert.ok(Math.abs(afterPan.x - beforePan.x) + Math.abs(afterPan.y - beforePan.y) > 5, 'Pan moves the zoomed image.');
  assert.equal(await page.eval(() => document.querySelectorAll('.annotation').length), beforePanAnnotations, 'Pan must not create a box.');
  await click(page, '#view-pan');
  const imageAnnotationIds = new Set(current.samples.find(sample => sample.id === imageSample.id).annotations.map(value => value.id));
  const imageExpected = await boxDrag(page, '#boxes');
  assert.equal(await page.eval(() => document.querySelectorAll('#boxes .box').length > 0), true);
  await screenshot(page, 'image-box.png');
  await save(page);
  current = (await readProject()).project;
  annotation = current.samples.find(sample => sample.id === imageSample.id).annotations.find(value => !imageAnnotationIds.has(value.id) && value.target.kind === 'box');
  assert.ok(annotation, 'Mouse drag creates a persisted image box.');
  for (const [key, expected] of Object.entries(imageExpected)) {
    assert.ok(Math.abs(annotation.target[key] - expected) < 0.003, `${key} is normalized relative to the zoomed/panned image.`);
  }
  check('image zoom/pan and real mouse drag save normalized source geometry', { expected: imageExpected, target: annotation.target });
  assert.match(annotation.color, /^#[0-9a-fA-F]{6}$/, 'New marks receive an explicit default palette color.');
  await runImageCardEditing(page, imageSample, annotation, initial.project.classes);
  await click(page, '#zoom-fit');
  const linked = await page.eval(ids => ids.map(id => {
    const box = [...document.querySelectorAll('#boxes .box')].find(element => element.dataset.annotationId === id);
    const row = [...document.querySelectorAll('.annotation')].find(element => element.dataset.annotationId === id);
    if (!box || !row) throw new Error('Overlapping fixture has no linked box/row.');
    return { id, boxNumber: box.dataset.annotationNumber, rowNumber: row.dataset.annotationNumber,
      boxText: box.textContent, rowText: row.querySelector('.annotation-title').textContent };
  }), overlapFixtures.map(annotation => annotation.id));
  assert.notEqual(linked[0].boxNumber, linked[1].boxNumber);
  for (let index = 0; index < linked.length; index++) {
    const entry = linked[index], expected = overlapFixtures[index].color.toLowerCase();
    assert.match(entry.boxNumber, /^[1-9][0-9]*$/);
    assert.equal(entry.boxNumber, entry.rowNumber);
    assert.ok(entry.boxText.includes(`#${entry.boxNumber}`) && entry.rowText.includes(`#${entry.rowNumber}`));
    assert.deepEqual(await colorState(page, entry.id, true), { row: expected, input: expected, box: expected });
  }
  await click(page, `#boxes .box[data-annotation-id="${overlapFixtures[0].id}"] .box-label`);
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...await point(page, `#boxes .box[data-annotation-id="${overlapFixtures[0].id}"] .box-label`) });
  const hoveredBox = await page.eval(id => {
    const box = document.querySelector(`#boxes .box[data-annotation-id="${id}"]`), label = box.querySelector('.box-label');
    const canvas = document.createElement('canvas'); canvas.width = 1; canvas.height = 1;
    const context = canvas.getContext('2d');
    const rgba = color => { context.clearRect(0, 0, 1, 1); context.fillStyle = color; context.fillRect(0, 0, 1, 1); return [...context.getImageData(0, 0, 1, 1).data]; };
    const luminance = rgb => rgb.slice(0, 3).map(value => value / 255)
      .map(value => value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4)
      .reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
    const background = rgba(getComputedStyle(box).backgroundColor), css = getComputedStyle(label);
    const a = luminance(rgba(css.color)), b = luminance(rgba(css.backgroundColor));
    return { hovered: box.matches(':hover'), background_alpha: background[3],
      label_contrast: (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05) };
  }, overlapFixtures[0].id);
  assert.equal(hoveredBox.hovered, true);
  assert.ok(hoveredBox.background_alpha < 255, 'Hover/selection tint must keep source pixels visible.');
  assert.ok(hoveredBox.label_contrast >= 4.5, 'Chosen mark color keeps its label text readable.');
  assert.equal(await page.eval(id => document.querySelector(`.annotation[data-annotation-id="${id}"]`).getAttribute('aria-selected'), overlapFixtures[0].id), 'true');
  assert.ok(await visible(page, rowSelector(overlapFixtures[0].id)), 'Box selection scrolls its matching row into view.');
  await click(page, `${rowSelector(overlapFixtures[1].id)} .annotation-title button`);
  assert.equal(await page.eval(id => document.querySelector(`#boxes .box[data-annotation-id="${id}"]`).getAttribute('aria-selected'), overlapFixtures[1].id), 'true');
  assert.ok(await page.eval(id => document.querySelector(`#boxes .box[data-annotation-id="${id}"]`).classList.contains('selected'), overlapFixtures[1].id));
  await setAnnotationColor(page, overlapFixtures[1].id, '#2F65B8');
  assert.deepEqual(await colorState(page, overlapFixtures[1].id, true), { row: '#2f65b8', input: '#2f65b8', box: '#2f65b8' });
  await save(page); await reload(page); await choose(page, imageSample.id);
  const reloadedBox = (await readProject()).project.samples.find(sample => sample.id === imageSample.id).annotations.find(annotation => annotation.id === overlapFixtures[1].id);
  assert.equal(reloadedBox.color, '#2f65b8'); assert.deepEqual(reloadedBox.target, overlapFixtures[1].target);
  await waitFor(page, id => document.querySelector(`#boxes .box[data-annotation-id="${id}"]`),
    'reloaded image decodes and renders its persisted overlay', 20000, overlapFixtures[1].id);
  assert.deepEqual(await colorState(page, overlapFixtures[1].id, true), { row: '#2f65b8', input: '#2f65b8', box: '#2f65b8' });
  await click(page, `${rowSelector(overlapFixtures[1].id)} .annotation-title button`);
  await screenshot(page, 'image-linked-labels.png');
  check('overlapping boxes have matching visible numbers/colors; box-row crossselection focuses the match; color survives reload',
    { annotations: linked.map(({ id, boxNumber }) => ({ id, number: boxNumber })), changed_color: reloadedBox.color,
      hovered_box: hoveredBox });

  await choose(page, videoSample.id);
  await waitFor(page, () => {
    const video = document.querySelector('#source-video');
    return video?.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0;
  }, 'video metadata/decoder');
  const duration = await page.eval(() => document.querySelector('#source-video').duration);
  await click(page, '.mode', 'Отрезок');
  assert.equal(await visible(page, '#draft-region'), false, 'An untouched player must not expose legacy I/O draft handles.');
  const videoDirectBefore = (await readProject()).project.samples.find(sample => sample.id === videoSample.id).annotations;
  const videoDirectIds = new Set(videoDirectBefore.map(annotation => annotation.id));
  const videoDirectGeometry = await timelineGeometry(page);
  const videoDirectFrom = timePoint(videoDirectGeometry, Math.round(duration * 1000) * 0.2);
  const videoDirectTo = timePoint(videoDirectGeometry, Math.round(duration * 1000) * 0.65);
  await drag(page, videoDirectFrom, videoDirectTo);
  assert.equal((await draftState(page)).count, videoDirectBefore.length + 1);
  await save(page);
  const videoDirect = (await readProject()).project.samples.find(sample => sample.id === videoSample.id).annotations
    .find(annotation => !videoDirectIds.has(annotation.id));
  assert.ok(videoDirect);
  assertSegment(videoDirect.target, { start_ms: mappedTime(videoDirectGeometry, videoDirectFrom), end_ms: mappedTime(videoDirectGeometry, videoDirectTo) },
    'Video empty-lane drag must not be stolen by an unrequested I/O handle');
  await screenshot(page, 'video-direct-drag.png');
  await click(page, `.annotation-delete[data-for-id="${videoDirect.id}"]`); await save(page);
  assert.deepEqual((await readProject()).project.samples.find(sample => sample.id === videoSample.id).annotations, videoDirectBefore);
  check('untouched video has no phantom I/O draft; direct 20%-65% drag creates exact source interval', { target: videoDirect.target, duration_seconds: duration });
  await customPlayback(page, '#source-video');
  check('custom video play/pause/seek operate the real decoder; no native controls');
  const videoAnnotationIds = new Set(current.samples.find(sample => sample.id === videoSample.id).annotations.map(value => value.id));
  await seekMedia(page, '#source-video', duration, 0.2);
  await key(page, 'KeyI', 'i');
  await seekMedia(page, '#source-video', duration, 0.65);
  await key(page, 'KeyO', 'o');
  const marked = await page.eval(() => ({
    start: Number(document.querySelector('#segment-start').value),
    end: Number(document.querySelector('#segment-end').value),
  }));
  assert.ok(marked.end > marked.start && marked.start >= 0);
  await click(page, '#add-segment');
  assert.equal(await page.eval(() => document.querySelectorAll('#timeline .timeline-segment').length > 0), true);
  await screenshot(page, 'video-segment.png');
  await save(page);
  current = (await readProject()).project;
  annotation = current.samples.find(sample => sample.id === videoSample.id).annotations.find(value => !videoAnnotationIds.has(value.id) && value.target.kind === 'segment');
  assert.ok(annotation);
  assert.equal(annotation.target.start_ms, Math.round(marked.start * 1000));
  assert.equal(annotation.target.end_ms, Math.round(marked.end * 1000));
  assert.ok(annotation.target.end_ms <= Math.round(duration * 1000));
  check('real WebM decoder, timeline seek, I/O keyboard marks, integer-ms segment save', { duration_seconds: duration, target: annotation.target });
  const videoSegmentAnnotation = annotation;
  await click(page, `${rowSelector(videoSegmentAnnotation.id)} .annotation-title button`);
  let selectedSegment = await page.eval(() => {
    const element = document.querySelector('#selected-target-summary'); return { ...element.dataset, text: element.textContent };
  });
  assert.equal(selectedSegment.kind, 'segment');
  assert.equal(Number(selectedSegment.startMs), videoSegmentAnnotation.target.start_ms);
  assert.equal(Number(selectedSegment.endMs), videoSegmentAnnotation.target.end_ms);
  assert.equal(Number(selectedSegment.durationMs), videoSegmentAnnotation.target.end_ms - videoSegmentAnnotation.target.start_ms);
  for (const milliseconds of [videoSegmentAnnotation.target.start_ms, videoSegmentAnnotation.target.end_ms,
    videoSegmentAnnotation.target.end_ms - videoSegmentAnnotation.target.start_ms])
    assert.ok(selectedSegment.text.replaceAll(',', '.').includes((milliseconds / 1000).toFixed(3)), 'Visible selection summary includes start/end/duration.');
  assert.equal(await page.eval(() => document.querySelector('#player-advanced').open), false, 'Advanced controls begin collapsed.');
  await page.setViewport({ width: 1440, height: 760 });
  await page.wheel(600, { step: 240, pauseMs: 35 });
  await click(page, '#media-seek');
  await waitFor(page, () => !document.querySelector('#source-video').seeking, 'compact transport seek');
  for (const selector of ['#media-play', '#timeline', '#region-start-label', '#region-end-label', '#selected-target-summary'])
    assert.ok(await visible(page, selector), `${selector} stays visible after scroll/seek at reduced height.`);
  assert.ok((await page.eval(() => document.querySelector('#region-start-label').textContent)).includes((videoSegmentAnnotation.target.start_ms / 1000).toFixed(3)));
  assert.ok((await page.eval(() => document.querySelector('#region-end-label').textContent)).includes((videoSegmentAnnotation.target.end_ms / 1000).toFixed(3)));
  assert.equal(await page.eval(id => document.querySelector(`#timeline .timeline-segment[data-annotation-id="${id}"]`).getAttribute('aria-selected'), videoSegmentAnnotation.id), 'true');
  await screenshot(page, 'video-clear-boundaries.png');
  await page.setViewport({ width: 1440, height: 1000 });
  await click(page, '#media-time');
  check('selected segment shows exact start/end/duration and linked timeline; compact transport/bounds remain visible after scroll/seek',
    { start_ms: Number(selectedSegment.startMs), end_ms: Number(selectedSegment.endMs), duration_ms: Number(selectedSegment.durationMs) });

  await click(page, '.mode', 'Объект на кадре');
  await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'frame mode video is ready');
  await seekMedia(page, '#source-video', duration, 0.35);
  const beforeCapturePlay = await page.eval(() => document.querySelector('#source-video').currentTime);
  await click(page, '#media-play');
  await waitFor(page, `!document.querySelector('#source-video').paused && document.querySelector('#source-video').currentTime > ${beforeCapturePlay + 0.05}`,
    'video presents frames before capture');
  const requestedFrameMs = await page.eval(() => Math.round(document.querySelector('#source-video').currentTime * 1000));
  await click(page, '#capture-frame');
  await waitFor(page, () => {
    const canvas = document.querySelector('#frozen-frame');
    return canvas?.width > 0 && canvas.dataset.timeMs !== undefined && document.querySelector('#frame-boxes');
  }, 'video frame freezes');
  const snapshot = await page.eval(() => {
    const canvas = document.querySelector('#frozen-frame');
    return { time_ms: Number(canvas.dataset.timeMs), clock: canvas.dataset.clock,
      png: canvas.toDataURL('image/png'), width: canvas.width, height: canvas.height,
      caption: document.querySelector('#frozen-time').textContent };
  });
  assert.ok(Number.isInteger(snapshot.time_ms) && snapshot.time_ms >= 0 && snapshot.time_ms <= duration * 1000);
  assert.ok(Math.abs(snapshot.time_ms - requestedFrameMs) < 200, 'Captured frame is near the paused presentation clock.');
  assert.ok(['presented', 'approximate'].includes(snapshot.clock), 'Frame records its clock precision.');
  assert.equal(await page.eval(() => document.querySelector('#source-video').paused), true);
  await seekMedia(page, '#source-video', duration, 0.6);
  assert.equal(await page.eval(() => document.querySelector('#frozen-frame').toDataURL('image/png')), snapshot.png,
    'Seeking the live video must not change frozen pixels.');
  assert.equal(await page.eval(() => Number(document.querySelector('#frozen-frame').dataset.timeMs)), snapshot.time_ms);
  if (await page.eval(() => document.querySelector('#show-frozen') && !document.querySelector('#show-frozen').disabled))
    await click(page, '#show-frozen');
  const frameExpected = await boxDrag(page, '#frame-boxes');
  await screenshot(page, 'video-frame-box.png');
  await save(page);
  current = (await readProject()).project;
  const frameAnnotation = current.samples.find(sample => sample.id === videoSample.id).annotations.find(value => value.target.kind === 'frame_box' && !videoAnnotationIds.has(value.id));
  assert.ok(frameAnnotation, 'Frame box was persisted.');
  assert.equal(frameAnnotation.target.time_ms, snapshot.time_ms, 'Box uses the frozen frame clock, even after a live seek.');
  for (const [key, expected] of Object.entries(frameExpected))
    assert.ok(Math.abs(frameAnnotation.target[key] - expected) < 0.003, `Frozen-frame ${key} is normalized.`);
  check('frozen video pixels and exact frame timestamp survive live seek and FrameBox save',
    { target: frameAnnotation.target, clock: snapshot.clock, requested_ms: requestedFrameMs });
  const singleFrame = await page.eval(() => {
    const element = document.querySelector('#selected-target-summary'); return { ...element.dataset, text: element.textContent };
  });
  assert.equal(singleFrame.kind, 'frame_box'); assert.equal(Number(singleFrame.timeMs), snapshot.time_ms);
  assert.match(singleFrame.text, /только кадр/i);
  assert.ok(singleFrame.text.includes((snapshot.time_ms / 1000).toFixed(3)));
  assert.doesNotMatch(singleFrame.text, /\bfps\b|кадр\s*№/i);
  await screenshot(page, 'video-one-frame-summary.png');
  check('FrameBox is explicitly one timestamped frame with no invented FPS/frame index', { time_ms: snapshot.time_ms, text: singleFrame.text });

  const downloadDirectory = join(output, `png-download-${Date.now()}`);
  mkdirSync(downloadDirectory);
  await browser.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloadDirectory, eventsEnabled: true });
  const downloads = [], completed = new Set();
  const offBegin = browser.on('', 'Browser.downloadWillBegin', event => downloads.push(event));
  const offProgress = browser.on('', 'Browser.downloadProgress', event => {
    if (event.state === 'completed') completed.add(event.guid);
  });
  try {
    await click(page, '#download-frame');
    const deadline = Date.now() + 20000;
    while (Date.now() < deadline && !(downloads.length === 1 && completed.has(downloads[0].guid))) await sleep(100);
    assert.equal(downloads.length, 1, 'PNG snapshot starts one actual browser download.');
    assert.ok(completed.has(downloads[0].guid), 'PNG download completed.');
    assert.equal(basename(downloads[0].suggestedFilename), downloads[0].suggestedFilename);
    const downloadedPath = join(downloadDirectory, downloads[0].suggestedFilename);
    const png = readFileSync(downloadedPath);
    assert.deepEqual(png.subarray(0, 8), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
    assert.equal(png.readUInt32BE(16), snapshot.width);
    assert.equal(png.readUInt32BE(20), snapshot.height);
    const decoded = await page.eval(async encoded => {
      const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
      const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      const copy = document.createElement('canvas'); copy.width = image.width; copy.height = image.height;
      copy.getContext('2d').drawImage(image, 0, 0); image.close();
      const source = document.querySelector('#frozen-frame');
      const a = source.getContext('2d').getImageData(0, 0, source.width, source.height).data;
      const b = copy.getContext('2d').getImageData(0, 0, copy.width, copy.height).data;
      let differences = Math.abs(a.length - b.length);
      for (let index = 0; index < Math.min(a.length, b.length); index++) differences += a[index] !== b[index];
      return { differences, width: copy.width, height: copy.height };
    }, png.toString('base64'));
    assert.equal(decoded.differences, 0, 'Downloaded PNG contains frozen source pixels without overlay boxes.');
    check('actual PNG download matches frozen canvas pixels and natural dimensions',
      { path: downloadedPath, width: snapshot.width, height: snapshot.height,
        sha256: createHash('sha256').update(png).digest('hex') });
  } finally { offBegin(); offProgress(); }

  await choose(page, audioSample.id);
  await waitFor(page, () => {
    const audio = document.querySelector('#source-audio');
    return audio?.readyState >= 2 && Number.isFinite(audio.duration) && audio.duration > 0;
  }, 'audio metadata/decoder');
  const audioDuration = await page.eval(() => document.querySelector('#source-audio').duration);
  assert.ok(Math.abs(audioDuration - 3) < 0.01, 'Synthetic WAV decodes to three seconds.');
  await customPlayback(page, '#source-audio');
  await openAdvanced(page);
  const beforeInvalidAudio = await page.eval(() => document.querySelectorAll('.annotation').length);
  await page.eval(end => {
    const input = document.querySelector('#segment-end'); input.value = String(end);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }, audioDuration + 1);
  if (!await page.eval(() => document.querySelector('#add-segment').disabled)) await click(page, '#add-segment');
  assert.equal(await page.eval(() => document.querySelectorAll('.annotation').length), beforeInvalidAudio,
    'Segment beyond decoded audio duration is rejected.');
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), true,
    'Rejected out-of-duration segment does not dirty the project.');
  await waitFor(page, () => document.querySelector('#waveform-status').dataset.state === 'ready', 'small WAV waveform is decoded');
  assert.equal(await page.eval(() => document.querySelector('#waveform-load').disabled), true, 'Small audio waveform becomes ready automatically without a manual build click.');
  const waveform = await page.eval(() => {
    const canvas = document.querySelector('#waveform');
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    const colors = new Set();
    for (let i = 0; i < pixels.length; i += 4) colors.add(`${pixels[i]},${pixels[i+1]},${pixels[i+2]},${pixels[i+3]}`);
    return { width: canvas.width, height: canvas.height, colors: colors.size };
  });
  assert.ok(waveform.width > 100 && waveform.height > 20 && waveform.colors > 1, 'Waveform canvas contains decoded audio drawing.');
  check('custom audio playback and bounded small-WAV waveform use the real browser decoder', { duration_seconds: audioDuration, waveform });
  if (await page.eval(() => document.querySelector('#player-advanced').open)) await click(page, '#player-advanced > summary');
  const audioAnnotationIds = new Set(current.samples.find(sample => sample.id === audioSample.id).annotations.map(value => value.id));
  await seekMedia(page, '#source-audio', audioDuration, 0.15);
  await key(page, 'KeyI', 'i');
  await seekMedia(page, '#source-audio', audioDuration, 0.65);
  await key(page, 'KeyO', 'o');
  const audioMarked = await page.eval(() => ({
    start: Number(document.querySelector('#segment-start').value),
    end: Number(document.querySelector('#segment-end').value),
  }));
  assert.ok(audioMarked.end > audioMarked.start && audioMarked.start >= 0 && audioMarked.end <= audioDuration);
  await click(page, '#add-segment');
  await screenshot(page, 'audio-segment.png');
  await save(page);
  current = (await readProject()).project;
  const audioAnnotation = current.samples.find(sample => sample.id === audioSample.id).annotations.find(value => value.target.kind === 'segment' && !audioAnnotationIds.has(value.id));
  assert.ok(audioAnnotation);
  assert.deepEqual(audioAnnotation.target, { kind: 'segment', start_ms: Math.round(audioMarked.start * 1000), end_ms: Math.round(audioMarked.end * 1000) });
  check('audio timeline seek, keyboard marks and accepted integer-ms segment save', { target: audioAnnotation.target });

  // Imported timestamps can fall between presentation timestamps. A new box must
  // stay visible at the actual frozen timestamp as well as the imported anchor.
  const aliasAttempts = [];
  let aliasFrameMs, aliasAnchorMs, aliasProducer;
  for (const offset of [1, 2, 5, 10]) {
    const candidate = await readProject();
    aliasAnchorMs = snapshot.time_ms + offset;
    aliasProducer = `frame-alias-${Date.now()}-${offset}@1`;
    candidate.project.samples.find(sample => sample.id === videoSample.id).annotations.push({
      id: `alias-${Date.now()}-${offset}`, label: initial.project.classes[0], status: 'proposed',
      origin: 'model', producer: aliasProducer, confidence: 0.2,
      target: { kind: 'frame_box', time_ms: aliasAnchorMs, x: 0.02, y: 0.02, width: 0.08, height: 0.08 },
    });
    const imported = await fetch(new URL('/api/project', target), {
      method: 'POST', redirect: 'error',
      headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': candidate.etag },
      body: JSON.stringify(candidate.project),
    });
    assert.equal(imported.status, 200, 'Between-PTS model proposal is imported.');
    await reload(page);
    await waitFor(page, () => document.querySelectorAll('.sample-row').length > 0, 'alias project reloads');
    await choose(page, videoSample.id);
    await waitFor(page, () => document.querySelector('#source-video')?.readyState >= 2, 'alias video decodes');
    await click(page, '.annotation-title button', undefined, aliasProducer);
    await waitFor(page, () => !document.querySelector('#source-video').seeking && document.querySelector('#source-video').readyState >= 2,
      'imported frame seek settles');
    // A real play click during a pending paused capture requests a presented
    // frame, rather than relying on a browser's paused-frame callback ordering.
    if (await page.eval(() => document.querySelector('#capture-frame').disabled
        && document.querySelector('#source-video').paused && !document.querySelector('#media-play').disabled))
      await click(page, '#media-play');
    await waitFor(page, () => document.querySelector('#frozen-frame')?.dataset.timeMs !== undefined, 'imported frame is captured');
    aliasFrameMs = await page.eval(() => Number(document.querySelector('#frozen-frame').dataset.timeMs));
    aliasAttempts.push({ imported_time_ms: aliasAnchorMs, actual_time_ms: aliasFrameMs });
    if (aliasFrameMs !== aliasAnchorMs) break;
  }
  assert.notEqual(aliasFrameMs, aliasAnchorMs, 'Regression must exercise distinct imported and actual presentation times.');
  const beforeAliasIds = (await readProject()).project.samples.find(sample => sample.id === videoSample.id).annotations.map(annotation => annotation.id);
  const aliasExpected = await boxDrag(page, '#frame-boxes');
  const visibleAliasId = await page.eval(previous => [...document.querySelectorAll('#frame-boxes .box')]
    .map(element => ({ id: element.dataset.annotationId, rect: element.getBoundingClientRect() }))
    .find(element => element.id && !previous.includes(element.id) && element.rect.width > 0 && element.rect.height > 0)?.id, beforeAliasIds);
  assert.ok(visibleAliasId, 'A box created at actual PTS remains visible after opening an imported between-PTS frame box.');
  await screenshot(page, 'video-between-pts-box.png');
  await save(page);
  const aliasSavedAnnotation = (await readProject()).project.samples.find(sample => sample.id === videoSample.id)
    .annotations.find(annotation => annotation.id === visibleAliasId);
  assert.equal(aliasSavedAnnotation.target.time_ms, aliasFrameMs);
  for (const [key, expected] of Object.entries(aliasExpected))
    assert.ok(Math.abs(aliasSavedAnnotation.target[key] - expected) < 0.003, `Between-PTS ${key} is normalized.`);
  check('imported between-PTS frame anchor keeps new actual-PTS box visible and saves exact timestamp',
    { attempts: aliasAttempts, target: aliasSavedAnnotation.target });

  await reload(page);
  await waitFor(page, () => document.querySelector('#save-state').textContent === 'Все правки сохранены', 'final reload');
  await choose(page, videoSample.id);
  await click(page, '.mode', 'Отрезок');
  await waitFor(page, () => document.querySelectorAll('#timeline .timeline-segment').length > 0, 'saved video segment reappears');
  current = (await readProject()).project;
  assert.deepEqual(current.samples.find(sample => sample.id === videoSample.id).annotations.find(value => value.id === frameAnnotation.id).target, frameAnnotation.target);
  assert.deepEqual(current.samples.find(sample => sample.id === videoSample.id).annotations.find(value => value.id === aliasSavedAnnotation.id).target, aliasSavedAnnotation.target);
  await choose(page, audioSample.id);
  await waitFor(page, () => document.querySelectorAll('#timeline .timeline-segment').length > 0, 'saved audio segment reappears');
  assert.deepEqual(current.samples.find(sample => sample.id === audioSample.id).annotations.find(value => value.id === audioAnnotation.id).target, audioAnnotation.target);
  assert.deepEqual(page.consoleErrors, []);
  assert.deepEqual(networkErrors, []);
  check('video FrameBox and audio/video segments survive reload; no page/console/asset/API errors');
  await runTimelineGestures(page, audioSample, initial.project.samples, initial.project.classes);
  await runVideoTracks(page, videoSample, imageSample, initial.project.classes);
  assert.deepEqual(page.consoleErrors, []);
  assert.deepEqual(networkErrors, []);
  assert.deepEqual(await readServedHtml(), html, 'Served HTML changed during the browser workflow.');
  evidence.status = 'passed';
} catch (error) {
  evidence.status = 'failed';
  evidence.error = error.stack || String(error);
  if (page) {
    try { await screenshot(page, 'failure.png'); } catch {}
  }
  process.exitCode = 1;
} finally {
  evidence.generated_at_utc = new Date().toISOString();
  evidence.console_errors = page?.consoleErrors || [];
  evidence.network_errors = networkErrors;
  if (browser) await browser.close();
  const report = JSON.stringify(evidence, null, 2) + '\n';
  writeFileSync(join(output, 'results.json'), report);
  if (reportPath !== join(output, 'results.json')) {
    mkdirSync(dirname(reportPath), { recursive: true }); writeFileSync(reportPath, report);
  }
  console.log(JSON.stringify(evidence, null, 2));
}
