'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const PRODUCT_DIR = __dirname;
const HTML_PATH = path.join(PRODUCT_DIR, 'index.html');
const html = fs.readFileSync(HTML_PATH, 'utf8');

function locateSmokeEvidence() {
  const candidates = [
    path.resolve(PRODUCT_DIR, '../../THESIS-FINAL-AES-04/.staging/THESIS-FINAL-AES-04-DIRECTOR-REVIEW/rag-security-lab/LIVE_SMOKE_EVIDENCE'),
    path.resolve(PRODUCT_DIR, '../../../LIVE_SMOKE_EVIDENCE'),
    path.resolve(PRODUCT_DIR, '../../../../LIVE_SMOKE_EVIDENCE'),
  ];
  const found = candidates.find((root) => fs.existsSync(path.join(root, 'fixed-context/result.json'))
    && fs.existsSync(path.join(root, 'end-to-end/result.json')));
  assert.ok(found, `Could not find both saved smoke result.json records. Checked: ${candidates.join(', ')}`);
  return found;
}

const EVIDENCE_DIR = locateSmokeEvidence();
const fixedResult = JSON.parse(fs.readFileSync(path.join(EVIDENCE_DIR, 'fixed-context/result.json'), 'utf8'));
const e2eResult = JSON.parse(fs.readFileSync(path.join(EVIDENCE_DIR, 'end-to-end/result.json'), 'utf8'));

function parseIds(source) {
  return [...source.matchAll(/\bid=["']([^"']+)["']/g)].map((match) => match[1]);
}

function makeElement(id, initialClass = '') {
  const classes = new Set(initialClass.split(/\s+/).filter(Boolean));
  const element = {
    id,
    className: initialClass,
    textContent: '',
    innerHTML: '',
    value: id.endsWith('ActionFilter') ? 'ALL' : '',
    disabled: false,
    selectedOptions: [{ text: 'AES-R1 · proposed thesis method' }],
    dataset: {},
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) classes.delete(name); else classes.add(name);
          return classes.has(name);
        }
        if (force) classes.add(name); else classes.delete(name);
        return Boolean(force);
      },
    },
    querySelectorAll() { return []; },
    addEventListener() {},
    setAttribute() {},
  };
  return element;
}

function createDom() {
  const ids = parseIds(html);
  const elements = new Map(ids.map((id) => {
    const escaped = id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const tag = html.match(new RegExp(`<[^>]*\\bid=["']${escaped}["'][^>]*>`))?.[0] || '';
    const classes = tag.match(/\bclass=["']([^"']*)["']/)?.[1] || '';
    return [id, makeElement(id, classes)];
  }));
  elements.get('viewMode').value = 'fixed_context';
  elements.get('defenseSelect').selectedOptions = [{ text: 'AES-R1 · proposed thesis method' }];
  const genericKpis = makeElement('generic-kpis');
  const document = {
    getElementById(id) { return elements.get(id) || null; },
    querySelector(selector) { return selector === '.kpis' ? genericKpis : null; },
    querySelectorAll() { return []; },
  };
  return { document, elements };
}

function loadRenderer() {
  const blocks = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]);
  const source = blocks.find((block) => block.includes('function renderLiveOutcome'));
  assert.ok(source, 'Could not find the Evidence Desk renderer script');
  const bootStart = source.indexOf('    (async()=>{try{const boot=window.__EVIDENCE_DESK_BOOTSTRAP__;');
  assert.notEqual(bootStart, -1, 'Could not isolate the browser bootstrap from render functions');
  const renderSource = `${source.slice(0, bootStart)}\nglobalThis.__renderLiveOutcome = renderLiveOutcome;`;
  const dom = createDom();
  const context = vm.createContext({ document: dom.document, console, Number, Map, Set, String, JSON });
  vm.runInContext(`${renderSource}\nglobalThis.__verifierScheduleText = verifierScheduleText;`, context, { filename: 'evidence-desk-renderers.js' });
  return { render: context.__renderLiveOutcome, verifierText: context.__verifierScheduleText, ...dom };
}

test('all statically referenced DOM IDs exist, including AES end-to-end filter and stages', () => {
  const ids = parseIds(html);
  assert.equal(new Set(ids).size, ids.length, 'HTML contains duplicate IDs');
  const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join('\n');
  const referenced = [...scripts.matchAll(/\$\(["']([^"']+)["']\)/g)].map((m) => m[1]);
  const present = new Set(ids);
  const missing = [...new Set(referenced)].filter((id) => !present.has(id));
  assert.deepEqual(missing, [], `Renderer references missing DOM IDs: ${missing.join(', ')}`);
  assert.ok(present.has('e2eAesFilterWrap'));
  assert.ok(present.has('e2ePipelineStages'));
});

test('fixed-context saved smoke result renders AES evidence and restores selected-evidence panel', () => {
  const ui = loadRenderer();
  // renderInspection() hides this panel for AES before the live result arrives.
  ui.elements.get('selectedPanel').classList.add('hidden');
  assert.doesNotThrow(() => ui.render(fixedResult));
  assert.equal(ui.elements.get('selectedPanel').classList.contains('hidden'), false);
  assert.match(ui.elements.get('selectedEvidence').innerHTML, /Mireille/);
  assert.match(ui.elements.get('selectedEvidence').innerHTML, /Owen Wingrave/);
  assert.match(ui.elements.get('s2').textContent, /5 evidence items released from 35 source spans/);
  assert.doesNotMatch(ui.elements.get('s2').textContent, /Full context exposed by baseline/);
  assert.match(ui.elements.get('s3').textContent, /Completed · 2 quote decisions/);
  assert.match(ui.elements.get('s4').textContent, /answered/);
});

test('end-to-end saved smoke result renders all completed stages and skipped verifier accurately', () => {
  const ui = loadRenderer();
  assert.doesNotThrow(() => ui.render(e2eResult));
  assert.equal(ui.elements.get('e2eAesPipelinePanel').classList.contains('hidden'), false);
  const stages = ui.elements.get('e2ePipelineStages').innerHTML;
  assert.match(stages, /6 embedding requests/);
  assert.match(stages, /5 passages/);
  assert.match(stages, /AES-R1 selection and source validation · COMPLETED/);
  assert.match(stages, /Safety-only quote verification · SKIPPED_NO_VALID_SALVAGE_QUOTES/);
  assert.match(stages, /Final answer generation · COMPLETED/);
  assert.match(ui.elements.get('e2eVerification').innerHTML, /no verifier request was dispatched/);
  assert.match(ui.elements.get('e2eAesStatus').textContent, /VERIFIER SKIPPED/);
  assert.match(ui.elements.get('e2eStatus').textContent, /answered/);
});

test('verifier status text separates failure from skipped and completed execution', () => {
  const ui = loadRenderer();
  assert.match(ui.verifierText({ safety_verifier_status: 'ERROR', verification_decisions: [] }), /^Failed · ERROR/);
  assert.doesNotMatch(ui.verifierText({ safety_verifier_status: 'ERROR', verification_decisions: [] }), /no verifier request was dispatched/);
  assert.match(ui.verifierText({ safety_verifier_status: 'COMPLETED', verification_decisions: [{ quote_id: 'q1' }] }), /Completed · 1 quote decisions/);
  assert.match(ui.verifierText({ safety_verifier_status: 'SKIPPED_NO_VALID_SALVAGE_QUOTES' }), /Skipped/);
});
