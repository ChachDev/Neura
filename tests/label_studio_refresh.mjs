// Exercise the actual async UI handler with a delayed response and concurrent
// edits. No server or browser is required to reproduce this data-loss race.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const html = readFileSync(new URL('../crates/neura-cli/assets/label-studio.html', import.meta.url), 'utf8');
const handler = html.slice(html.indexOf('async function refresh('), html.indexOf('\nasync function save('));
assert.ok(handler.startsWith('async function refresh('));

function fixture() {
  let resolve, reject, calls = 0;
  const elements = new Map();
  const project = { name: 'original', classes: ['a'], samples: [{ id: 's', kind: 'text', annotations: [] }] };
  const context = {
    project, etag: 'old', baseline: '', baselineConfig: '', configurationDraft: null,
    history: [], future: [], saving: false, refreshing: false,
    activeLabel: 'a', selectedId: 's', selectedAnnotation: null, editId: null, mode: 'class',
    newLabelColors: new Map(), document: { title: '' }, window: { confirm: () => true },
    clone: structuredClone, verifyProject: p => p,
    api: () => { calls++; return new Promise((yes, no) => { resolve = yes; reject = no; }); },
    $: id => { if (!elements.has(id)) elements.set(id, {}); return elements.get(id); },
    signature: () => JSON.stringify(context.project),
    configurationSignature: () => JSON.stringify(context.project.classes),
    dirty: () => false, controls: () => {}, renderCurrent: () => {}, renderQueue: () => {},
    sample: () => context.project.samples[0], canCreate: () => true, defaultMode: () => 'class',
    announce: text => { context.message = text; },
  };
  runInNewContext(`${handler}\nthis.refresh = refresh;`, context);
  return { context, resolve: () => resolve({ project: { ...structuredClone(project), name: 'server' }, etag: 'new' }), reject: () => reject(new Error('offline')), calls: () => calls };
}

for (const edit of [
  c => { c.project.samples[0].annotations.push({ id: 'draft' }); c.history.push('edit'); },
  c => { c.configurationDraft = { instructions: 'new draft' }; },
  c => { c.history = ['edit', 'undo']; },
]) {
  const f = fixture(), before = f.context.project;
  const pending = f.context.refresh();
  assert.equal(f.context.refreshing, true);
  await f.context.refresh();
  assert.equal(f.calls(), 1, 'Concurrent refresh must not start another request');
  edit(f.context);
  const history = f.context.history, draft = f.context.configurationDraft;
  f.resolve(); await pending;
  assert.equal(f.context.project, before, 'Response must not replace edited project');
  assert.equal(f.context.history, history);
  assert.equal(f.context.configurationDraft, draft);
  assert.equal(f.context.etag, 'old');
  assert.equal(f.context.refreshing, false);
  assert.match(f.context.message, /обновление отменено/);
}
{
  const f = fixture(), pending = f.context.refresh();
  f.resolve(); await pending;
  assert.equal(f.context.project.name, 'server');
  assert.equal(f.context.etag, 'new');
  assert.equal(f.context.refreshing, false);
}
{
  const f = fixture(), before = f.context.project, pending = f.context.refresh();
  f.reject(); await pending;
  assert.equal(f.context.project, before);
  assert.equal(f.context.refreshing, false);
  assert.equal(f.context.message, 'offline');
}
console.log('PASS: refresh preserves concurrent annotation/configuration/history edits, serializes requests and releases failures');
