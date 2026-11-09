#!/usr/bin/env node
// Opt-in actual browser workflow for a disposable LOCAL four-modality project.
// Node22+, installed Chrome/Edge, existing CDP helper; no packages are installed.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const option = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
assert.ok(args.includes('--allow-mutate'), 'Use --allow-mutate only with a disposable QA project.');
const target = new URL(option('--url', ''));
assert.equal(target.protocol, 'http:');
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname));
assert.equal(target.pathname, '/');
const token = new URLSearchParams(target.hash.slice(1)).get('token');
assert.ok(token, 'The local URL must include its session token.');
const helper = option('--helper', process.env.NEURA_CDP_HELPER);
assert.ok(helper, 'Supply the existing CDP helper path; nothing is installed.');
const { Browser, sleep } = await import(pathToFileURL(resolve(helper)).href);
const repo = fileURLToPath(new URL('../', import.meta.url));
const output = resolve(option('--out', 'research/results'));
const reportPath = resolve(option('--report', 'research/results/labeling-configuration-browser.json'));
mkdirSync(output, { recursive: true });
const relativePath = path => relative(repo, path).replaceAll('\\', '/');
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const report = { schema_version: 1, status: 'running', origin: target.origin,
  method: 'Actual installed-browser keyboard/pointer input, public configuration form controls, UI save/reload/download/import, and read-only DOM/API assertions. Initial proposal fixtures are seeded through the ordinary annotation API.',
  test_file: { path: relativePath(fileURLToPath(import.meta.url)), sha256: sha256(readFileSync(fileURLToPath(import.meta.url))) },
  assertions: [], screenshots: [] };
let browser, page;
const networkErrors = [];
const newClass = 'новый класс QA', renamedClass = 'переименован QA';
const newColor = '#25956b', instructions = 'Отмечайте только видимые объекты. <b>Это обычный текст</b>';
const labelSelector = label => `.configuration-class-row[data-label=${JSON.stringify(label)}]`;
const annotationSelector = id => `.annotation[data-annotation-id=${JSON.stringify(id)}]`;

async function readProject() {
  const response = await fetch(new URL('/api/project', target), { headers: { Authorization: `Bearer ${token}` }, redirect: 'error' });
  assert.equal(response.status, 200);
  return { project: await response.json(), etag: response.headers.get('etag') };
}
async function readHtml() {
  const response = await fetch(new URL('/', target), { cache: 'no-store', redirect: 'error' });
  assert.equal(response.status, 200);
  const bytes = Buffer.from(await response.arrayBuffer());
  return { path: 'crates/neura-cli/assets/label-studio.html', sha256: sha256(bytes), bytes: bytes.length };
}
async function waitFor(predicate, description, argument, timeout = 15000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await page.eval(predicate, argument)) return;
    await sleep(50);
  }
  throw new Error(`Timed out: ${description}`);
}
async function point(selector, text) {
  return page.eval(({ selector, text }) => {
    const nodes = [...document.querySelectorAll(selector)].filter(node => text === undefined || node.textContent.trim() === text);
    if (nodes.length !== 1) throw new Error(`Expected one ${selector}: ${text ?? ''}; found ${nodes.length}`);
    const node = nodes[0];
    if (node.disabled) throw new Error(`Disabled control: ${selector}`);
    node.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const r = node.getBoundingClientRect();
    if (!r.width || !r.height) throw new Error(`Hidden control: ${selector}`);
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
async function key(code, value, modifiers = 0) {
  const virtualKey = /^Key[A-Z]$/.test(code) ? code.charCodeAt(3)
    : /^Digit[0-9]$/.test(code) ? code.charCodeAt(5)
      : ({ Delete: 46, Enter: 13, Escape: 27 })[code];
  const native = virtualKey === undefined ? {} : { windowsVirtualKeyCode: virtualKey };
  await page.send('Input.dispatchKeyEvent', { type: 'keyDown', code, key: value, modifiers, ...native });
  await page.send('Input.dispatchKeyEvent', { type: 'keyUp', code, key: value, modifiers, ...native });
}
async function fill(selector, value) {
  for (;;) {
    const summary = await page.eval(selector => {
      let element = document.querySelector(selector), closed = null;
      if (!element) throw new Error(`Missing public form control: ${selector}`);
      for (let parent = element.parentElement; parent; parent = parent.parentElement)
        if (parent.tagName === 'DETAILS' && !parent.open) closed = parent;
      if (!closed) return null;
      const summary = closed.querySelector(':scope > summary');
      summary.scrollIntoView({ block: 'nearest' });
      const r = summary.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    }, selector);
    if (!summary) break;
    await pointer('mouseMoved', summary); await pointer('mousePressed', summary, true); await pointer('mouseReleased', summary);
  }
  await click(selector); await key('KeyA', 'a', 2);
  assert.equal(await page.eval(selector => {
    const input = document.querySelector(selector);
    return document.activeElement === input && input.selectionStart === 0 && input.selectionEnd === input.value.length;
  }, selector), true, `Native Ctrl+A must select the entire editable field: ${selector}`);
  await page.send('Input.insertText', { text: value });
}
async function value(selector, value) {
  await page.eval(({ selector, value }) => {
    const element = document.querySelector(selector);
    if (!element) throw new Error(`Missing public form control: ${selector}`);
    element.value = value;
    element.dispatchEvent(new Event('input', { bubbles: true }));
    element.dispatchEvent(new Event('change', { bubbles: true }));
  }, { selector, value });
}
async function drag(from, to) {
  await pointer('mouseMoved', from); await pointer('mousePressed', from, true);
  for (let i = 1; i <= 8; i++) await pointer('mouseMoved', { x: from.x + (to.x - from.x) * i / 8, y: from.y + (to.y - from.y) * i / 8 }, true);
  await pointer('mouseReleased', to);
}
async function openSettings(tab = 'classes') {
  await click('#dataset-settings');
  await waitFor(() => document.querySelector('#dataset-config-dialog')?.open, 'settings dialog opens');
  await click(`[data-config-tab="${tab}"]`);
}
async function applySettings() {
  await click('#configuration-apply');
  await waitFor(() => !document.querySelector('#dataset-config-dialog').open, 'valid configuration applies locally');
}
async function cancelSettings() { await click('#configuration-cancel'); }
async function save() {
  assert.equal(await page.eval(() => document.querySelector('#save').disabled), false, 'Expected a dirty local transaction');
  await click('#save');
  await waitFor(() => document.querySelector('#save').disabled && document.querySelector('#save-state').textContent === 'Все правки сохранены', 'configuration and annotation transaction saves');
}
async function reload() {
  const loaded = new Promise((resolveLoaded, reject) => {
    const timer = setTimeout(() => reject(new Error('Real reload timed out')), 15000);
    const off = browser.on(page.sessionId, 'Page.loadEventFired', () => { clearTimeout(timer); off(); resolveLoaded(); });
  });
  await page.send('Page.reload', { ignoreCache: true }); await loaded;
  await waitFor(() => document.querySelectorAll('.sample-row').length > 0, 'saved project reloads');
}
async function choose(id) {
  await click('.sample-id', id);
  assert.equal(await page.eval(() => document.querySelector('#sample-title').textContent), id);
}
async function screenshot(name) {
  const path = resolve(output, `configuration-qa-${name}.png`);
  await page.screenshot({ path, format: 'png' });
  report.screenshots.push({ path: relativePath(path), sha256: sha256(readFileSync(path)) });
}
async function gate(name, action) {
  const details = await action();
  report.assertions.push({ name, status: 'passed', ...(details || {}) });
  console.log('PASS ' + name);
}
function annotations(project) { return project.samples.map(sample => ({ id: sample.id, annotations: sample.annotations })); }
async function renderedLabels() {
  return page.eval(() => [...document.querySelectorAll('#annotations .annotation')].map(row => ({ id: row.dataset.annotationId, label: row.querySelector('.annotation-title button').lastChild.textContent })));
}
async function setTool(kind, tool, checked) {
  const selector = `.configuration-profile[data-kind="${kind}"] input[data-tool="${tool}"]`;
  if (await page.eval(selector => document.querySelector(selector).checked, selector) !== checked) await click(selector);
}

try {
  report.source_html = await readHtml();
  const initial = await readProject();
  assert.ok(initial.project.classes.length >= 2);
  const samples = Object.fromEntries(initial.project.samples.map(sample => [sample.kind, sample]));
  assert.ok(samples.text && samples.image && samples.audio && samples.video);
  assert.ok(!initial.project.classes.includes(newClass) && !initial.project.classes.includes(renamedClass), 'Use a fresh disposable configuration fixture');
  const firstClass = initial.project.classes[0], secondClass = initial.project.classes[1];
  const stamp = Date.now();
  const fixtures = [
    { sample: samples.text, annotation: { id: `configuration-model-${stamp}`, label: firstClass, status: 'proposed', origin: 'model', producer: 'configuration-fixture@1', confidence: .61, color: '#aB12Cd', target: { kind: 'class' } } },
    { sample: samples.image, annotation: { id: `configuration-human-${stamp}`, label: firstClass, status: 'accepted', origin: 'human', color: '#b65c31', target: { kind: 'box', x: .6, y: .6, width: .2, height: .2 } } },
    { sample: samples.audio, annotation: { id: `configuration-rule-${stamp}`, label: firstClass, status: 'rejected', origin: 'rule', producer: 'configuration-rule@1', confidence: .2, target: { kind: 'segment', start_ms: 100, end_ms: 500 } } },
  ];
  for (const fixture of fixtures) fixture.sample.annotations.push(fixture.annotation);
  const setup = await fetch(new URL('/api/project', target), { method: 'POST', redirect: 'error', headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', 'If-Match': initial.etag }, body: JSON.stringify(initial.project) });
  assert.equal(setup.status, 200, 'Disposable provenance fixtures must be accepted before the UI workflow');
  browser = await Browser.launch(); page = await browser.newPage({ width: 1440, height: 1000 });
  browser.on(page.sessionId, 'Runtime.consoleAPICalled', event => {
    if (event.type === 'error') page.consoleErrors.push(event.args.map(argument => argument.value ?? argument.description ?? '').join(' '));
  });
  await page.send('Network.enable');
  browser.on(page.sessionId, 'Network.loadingFailed', event => { if (event.errorText !== 'net::ERR_ABORTED') networkErrors.push(event.errorText); });
  browser.on(page.sessionId, 'Network.responseReceived', event => {
    const url = new URL(event.response.url);
    if (url.origin === target.origin && /^\/(api|asset)\//.test(url.pathname) && event.response.status >= 400) networkErrors.push(`${event.response.status} ${url.pathname}`);
  });
  await page.goto(target.href);
  await waitFor(() => document.querySelectorAll('.sample-row').length > 0, 'legacy project opens');
  report.environment = { node: process.version, browser: (await browser.send('Browser.getVersion')).product };

  await gate('canceling configuration keeps an existing unsaved annotation and leaves server configuration untouched', async () => {
    await choose(samples.text.id);
    await value('#active-label', secondClass); await click('#add-label');
    const unsaved = await renderedLabels();
    assert.ok(unsaved.some(annotation => annotation.label === secondClass));
    const before = await readProject();
    await openSettings('instructions');
    await fill('#configuration-instructions', 'This draft must be canceled');
    await cancelSettings();
    assert.deepEqual(await renderedLabels(), unsaved);
    assert.equal(await page.eval(() => document.querySelector('#save').disabled), false);
    assert.deepEqual(await readProject(), before);
  });

  await gate('add Unicode class with default color/description and literal instructions; Apply stays local and global Save preserves annotation drafts', async () => {
    const before = await readProject();
    await click('#add-class');
    await waitFor(() => document.querySelector('#dataset-config-dialog').open, 'inline Add class opens settings');
    await fill('#configuration-class-name', newClass);
    await value('#configuration-class-color', newColor);
    await click('#configuration-class-add');
    await fill(`${labelSelector(newClass)} textarea[data-field="description"]`, 'Новый объект для проверки');
    await click('[data-config-tab="instructions"]'); await fill('#configuration-instructions', instructions);
    await applySettings();
    assert.deepEqual(await readProject(), before, 'Apply must not autosave or overwrite the server');
    await save(); await reload();
    const { project } = await readProject();
    assert.ok(project.classes.includes(newClass));
    assert.equal(project.labeling.instructions, instructions);
    const setting = project.labeling.class_settings.find(setting => setting.label === newClass);
    assert.equal(setting.color.toLowerCase(), newColor);
    assert.equal(setting.description, 'Новый объект для проверки');
    assert.ok(project.samples.find(sample => sample.id === samples.text.id).annotations.some(annotation => annotation.label === secondClass));
    const literal = await page.eval(() => { const element = document.querySelector('#dataset-instructions'); return { text: element.textContent, bold: element.querySelectorAll('b').length }; });
    assert.ok(literal.text.includes('<b>Это обычный текст</b>')); assert.equal(literal.bold, 0);
    await screenshot('class-added');
  });

  let drawn;
  await gate('new class labels an actual drawn image box using its persistent default color and survives save/reload', async () => {
    await choose(samples.image.id);
    await waitFor(() => document.querySelector('#source-image')?.naturalWidth > 0, 'image decodes');
    await value('#active-label', newClass);
    const beforeIds = new Set((await readProject()).project.samples.find(sample => sample.id === samples.image.id).annotations.map(annotation => annotation.id));
    const points = await page.eval(() => { const r = document.querySelector('#boxes').getBoundingClientRect(); return { from: { x: r.x + r.width * .15, y: r.y + r.height * .15 }, to: { x: r.x + r.width * .42, y: r.y + r.height * .42 } }; });
    await drag(points.from, points.to); await save(); await reload(); await choose(samples.image.id);
    drawn = (await readProject()).project.samples.find(sample => sample.id === samples.image.id).annotations.find(annotation => !beforeIds.has(annotation.id));
    assert.ok(drawn); assert.equal(drawn.label, newClass); assert.equal(drawn.target.kind, 'box'); assert.equal(drawn.color.toLowerCase(), newColor);
    assert.equal(drawn.status, 'accepted'); assert.equal(drawn.origin, 'human');
    await screenshot('new-class-labeled');
    return { id: drawn.id, label: drawn.label, color: drawn.color, target: drawn.target };
  });

  await gate('renaming a used class and atomic Undo preserve all statuses, ids, provenance, targets and explicit per-mark colors', async () => {
    const before = (await readProject()).project;
    await openSettings(); await fill(`${labelSelector(firstClass)} input[data-field="label"]`, renamedClass); await applySettings();
    await click('#undo');
    await choose(samples.text.id);
    assert.ok((await renderedLabels()).some(annotation => annotation.id === fixtures[0].annotation.id && annotation.label === firstClass));
    assert.equal(await page.eval(() => document.querySelector('#save').disabled), true, 'Undo must restore the entire pre-rename transaction');
    await click('#redo'); await save(); await reload();
    const after = (await readProject()).project;
    const expected = structuredClone(before);
    expected.classes = expected.classes.map(label => label === firstClass ? renamedClass : label);
    for (const setting of expected.labeling?.class_settings || []) if (setting.label === firstClass) setting.label = renamedClass;
    for (const sample of expected.samples) for (const annotation of sample.annotations) if (annotation.label === firstClass) annotation.label = renamedClass;
    assert.deepEqual(after, expected);
    await screenshot('used-class-renamed');
  });

  await gate('used-class deletion is blocked while a newly added unused class can be removed without changing marks', async () => {
    const before = (await readProject()).project;
    await openSettings();
    const used = await page.eval(selector => { const row = document.querySelector(selector); return { count: Number(row.dataset.usedCount), disabled: row.querySelector('[data-action="delete"]').disabled }; }, labelSelector(renamedClass));
    assert.ok(used.count >= 3); assert.equal(used.disabled, true);
    await fill('#configuration-class-name', 'unused QA'); await click('#configuration-class-add');
    await click(`${labelSelector('unused QA')} [data-action="delete"]`);
    assert.equal(await page.eval(selector => document.querySelector(selector) === null, labelSelector('unused QA')), true);
    await cancelSettings(); assert.deepEqual((await readProject()).project, before);
  });

  await gate('class reordering persists and physical digit shortcuts follow new visible order without relabeling old annotations', async () => {
    const before = (await readProject()).project;
    await openSettings();
    const index = before.classes.indexOf(newClass);
    for (let i = 0; i < index; i++) await click(`${labelSelector(newClass)} [data-action="up"]`);
    await applySettings(); await save(); await reload();
    const after = (await readProject()).project;
    assert.equal(after.classes[0], newClass); assert.deepEqual(annotations(after), annotations(before));
    await choose(samples.text.id); await key('Digit1', '1'); await save();
    const current = (await readProject()).project;
    assert.ok(current.samples.find(sample => sample.id === samples.text.id).annotations.some(annotation => annotation.label === newClass));
    return { order: current.classes };
  });

  await gate('class default color edits affect future marks while explicit annotation colors and model provenance remain unchanged', async () => {
    const before = (await readProject()).project;
    await openSettings(); await value(`${labelSelector(newClass)} input[data-field="color"]`, '#8055aa'); await applySettings(); await save(); await reload();
    const after = (await readProject()).project;
    assert.deepEqual(annotations(after), annotations(before));
    assert.equal(after.labeling.class_settings.find(setting => setting.label === newClass).color.toLowerCase(), '#8055aa');
    await choose(samples.audio.id); await value('#active-label', newClass);
    assert.equal(await page.eval(() => document.querySelector('#active-color').value.toLowerCase()), '#8055aa');
    assert.deepEqual(after.samples.find(sample => sample.id === samples.text.id).annotations.find(annotation => annotation.id === fixtures[0].annotation.id),
      { ...fixtures[0].annotation, label: renamedClass });
  });

  await gate('per-modality tool profiles restrict new creation and keyboard shortcuts while existing boxes remain visible and editable', async () => {
    const before = (await readProject()).project;
    await openSettings('tools');
    for (const tool of ['box']) await setTool('image', tool, false);
    await setTool('image', 'class', true);
    await value('.configuration-profile[data-kind="image"] select[data-role="default-tool"]', 'class');
    await setTool('audio', 'segment', false); await setTool('audio', 'class', true);
    await value('.configuration-profile[data-kind="audio"] select[data-role="default-tool"]', 'class');
    await applySettings(); await save(); await reload();
    const current = (await readProject()).project;
    assert.deepEqual(annotations(current), annotations(before));
    await choose(samples.image.id);
    assert.equal(await page.eval(() => document.querySelector('.work').dataset.mode), 'class');
    assert.equal(await page.eval(() => [...document.querySelectorAll('.mode')].some(button => button.textContent.trim() === 'Рамка' && !button.disabled)), false);
    await waitFor(id => !!document.querySelector(`#boxes .box[data-annotation-id="${id}"]`), 'old disabled-tool box stays visible', drawn.id);
    await click(`${annotationSelector(drawn.id)} .annotation-actions button`, 'Изменить');
    await click(`${annotationSelector(drawn.id)} .edit-form button`, 'Применить и принять');
    assert.equal(await page.eval(() => document.querySelector('#save').disabled), true, 'No-op existing box review must remain possible');
    await choose(samples.audio.id);
    await waitFor(() => document.querySelector('#source-audio')?.readyState >= 2, 'audio decodes');
    await click('#media-play');
    await waitFor(() => !document.querySelector('#source-audio').paused && document.querySelector('#source-audio').currentTime > .05, 'actual playback advances under the restricted profile');
    await click('#media-time');
    await page.send('Input.dispatchKeyEvent', { type: 'keyDown', code: 'KeyB', key: 'b' });
    await sleep(200);
    assert.equal(await page.eval(() => !!document.querySelector('#range-hold-preview')), false, 'Disabled B must not begin a preview even while real playback advances');
    await page.send('Input.dispatchKeyEvent', { type: 'keyUp', code: 'KeyB', key: 'b' });
    await key('KeyI', 'i'); await sleep(100); await key('KeyO', 'o');
    await click('#media-play');
    assert.equal(await page.eval(() => !!document.querySelector('#range-hold-preview')), false);
    assert.equal(await page.eval(() => { const region = document.querySelector('#draft-region'); return !!region && !region.hidden; }), false,
      'Disabled I/O must not leave a hidden creation path or ghost interval');
    const timelinePoints = await page.eval(() => { const r = document.querySelector('#timeline').getBoundingClientRect(); return { from: { x: r.x + r.width * .65, y: r.y + r.height / 2 }, to: { x: r.x + r.width * .85, y: r.y + r.height / 2 } }; });
    await drag(timelinePoints.from, timelinePoints.to);
    assert.equal(await page.eval(() => document.querySelector('#save').disabled), true);
    assert.deepEqual((await readProject()).project, current);
    await screenshot('restricted-tools-old-marks');
  });

  await gate('settings inputs absorb annotation shortcuts and Cancel restores the unchanged configuration', async () => {
    const before = await readProject();
    await openSettings('instructions'); await click('#configuration-instructions');
    await key('KeyB', 'b'); await key('Digit1', '1'); await key('Delete', 'Delete');
    await cancelSettings();
    assert.deepEqual(await readProject(), before);
    assert.equal(await page.eval(() => document.querySelector('#save').disabled), true);
    assert.equal(await page.eval(() => !!document.querySelector('#range-hold-preview')), false);
  });

  await gate('actual UI profile download contains configuration only; importing it stages reusable settings until Apply and Save', async () => {
    const downloadDirectory = resolve(output, `configuration-profile-download-${Date.now()}`);
    mkdirSync(downloadDirectory);
    await browser.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloadDirectory, eventsEnabled: true });
    const downloads = [], completed = new Set();
    const offBegin = browser.on('', 'Browser.downloadWillBegin', event => downloads.push(event));
    const offProgress = browser.on('', 'Browser.downloadProgress', event => { if (event.state === 'completed') completed.add(event.guid); });
    try {
      await openSettings(); await click('#configuration-export');
      const deadline = Date.now() + 15000;
      while (!(downloads.length && completed.has(downloads.at(-1).guid)) && Date.now() < deadline) await sleep(50);
      assert.ok(downloads.length && completed.has(downloads.at(-1).guid), 'Profile must be an actual completed browser download');
      const file = resolve(downloadDirectory, basename(downloads.at(-1).suggestedFilename));
      const portable = JSON.parse(readFileSync(file, 'utf8'));
      const before = (await readProject()).project;
      assert.deepEqual(Object.keys(portable).sort(), ['schema_version', 'name', 'classes', 'labeling'].sort());
      assert.equal(portable.schema_version, 1); assert.deepEqual(portable.classes, before.classes); assert.deepEqual(portable.labeling, before.labeling);
      portable.classes.push('imported profile QA'); portable.labeling.instructions = 'Imported settings, same source dataset';
      const importFile = resolve(output, 'configuration-import-fixture.json'); writeFileSync(importFile, JSON.stringify(portable));
      const { root } = await page.send('DOM.getDocument');
      const { nodeId } = await page.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#configuration-import-file' });
      await page.send('DOM.setFileInputFiles', { nodeId, files: [importFile] });
      await waitFor(selector => !!document.querySelector(selector), 'imported class appears in local settings draft', labelSelector('imported profile QA'));
      assert.deepEqual((await readProject()).project, before, 'Importing a profile must not autosave');
      await applySettings(); await save(); await reload();
      const after = (await readProject()).project;
      assert.ok(after.classes.includes('imported profile QA')); assert.equal(after.labeling.instructions, portable.labeling.instructions);
      assert.deepEqual(after.samples, before.samples, 'Profile import must never import or replace sources and marks');
      await screenshot('profile-imported');
      return { profile_download: { path: relativePath(file), sha256: sha256(readFileSync(file)) }, imported_class: 'imported profile QA' };
    } finally { offBegin(); offProgress(); }
  });

  assert.deepEqual(page.consoleErrors, []); assert.deepEqual(networkErrors, []);
  assert.deepEqual(await readHtml(), report.source_html, 'Served HTML changed during the browser workflow');
  report.status = 'passed';
} catch (error) {
  report.status = 'failed'; report.error = String(error.stack || error).replaceAll(token, '[redacted]');
  if (page) { try { await screenshot('failure'); } catch {} }
  process.exitCode = 1;
} finally {
  report.generated_at_utc = new Date().toISOString(); report.console_errors = page?.consoleErrors || []; report.network_errors = networkErrors;
  if (browser) await browser.close();
  mkdirSync(dirname(reportPath), { recursive: true }); writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify({ status: report.status, assertions: report.assertions.length, report: relativePath(reportPath), error: report.error }, null, 2));
}
