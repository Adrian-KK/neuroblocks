/* ============================================================
   NeuroBlocks — app.js  (frontend glue, UI only)

   Consumes four backend modules through the contract in the
   product spec, sections 5.1 to 5.4:
     ./engine.js   — createModel / train / predict / decisionGrid
     ./shapes.js   — inferShapes / validateBlocks
     ./datasets.js — DATASETS / getDataset / listDatasets
     ./diagnose.js — diagnose (fix actions setLr / insertDropout /
                     addActivation / stop)

   Everything here is presentation and interaction: palette,
   canvas, connectors, property panel, validation, training
   controls, flat charts, the flat two-colour decision boundary,
   the guided tutorial, the diagnoser, the A/B comparison, the
   dataset switcher, and hash routing between the playground and
   the Chinese walkthrough.
   ============================================================ */

import { createModel, train, predict, decisionGrid } from './engine.js';
import { inferShapes } from './shapes.js';
import { DATASETS, getDataset } from './datasets.js';
import { diagnose } from './diagnose.js';
import { t, setLang, currentLang } from './i18n.js';
import { validateTrainingOptions } from './training-options.js';
import { canAdvanceWizard, canSkipWizard, getRecommendations, getWizardState, notYetNudge } from './wizard.js';

/* ----------------------------- small helpers ----------------------------- */
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => clamp(v, 0, 1);
const finiteN = (v) => Number.isFinite(Number(v));
function argmax(arr) { let m = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[m]) m = i; return m; }
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
const num = (v) => (finiteN(v) ? Number(v).toFixed(4) : '—');
const pct = (v) => (finiteN(v) ? (Number(v) * 100).toFixed(1) + '%' : '—');

/* flat identity colours — ink, vermilion, teal, amber; faint rules */
const COL = {
  ink: '#1d2440', vermilion: '#b45a3a', teal: '#3d6f68', amber: '#96682e',
  muted: '#5b6178', rule: '#d8d2c2', paper: '#f7f4ec', panel: '#fffdf7',
};
/* per-class flat colours for the decision boundary: solid for points,
   a light tint for the background region (hard edge, no gradient wash) */
const CLASS_SOLID = [COL.teal, COL.vermilion, COL.amber, COL.ink, '#6f6494', '#557c8a'];
const CLASS_TINT = ['#d8e0de', '#eed9cb', '#ece2cc', '#d6d8e1', '#ddd8e4', '#d8e2e4'];
const classSolid = (i) => CLASS_SOLID[((i % CLASS_SOLID.length) + CLASS_SOLID.length) % CLASS_SOLID.length];
const classTint = (i) => CLASS_TINT[((i % CLASS_TINT.length) + CLASS_TINT.length) % CLASS_TINT.length];

const WARN = '⚠︎'; // warning sign, forced to text presentation
const ERR = '✕';        // multiplication x, used as an error mark

/* ----------------------------- palette definition ----------------------------- */
/* Names/descriptions come from the dictionary at render time via blockName()
   and blockDesc(); this table only fixes order and dots. */
const PALETTE = [
  { type: 'input',   dot: 'dot-input' },
  { type: 'linear',  dot: 'dot-linear' },
  { type: 'relu',    dot: 'dot-activation' },
  { type: 'sigmoid', dot: 'dot-activation' },
  { type: 'tanh',    dot: 'dot-activation' },
  { type: 'dropout', dot: 'dot-dropout' },
  { type: 'output',  dot: 'dot-output' },
];
const BLOCK_TYPES = ['input', 'linear', 'relu', 'sigmoid', 'tanh', 'dropout', 'output'];
function blockName(type) {
  return BLOCK_TYPES.includes(type) ? t('palette.' + type + '.name') : type;
}
function blockDesc(type) {
  return BLOCK_TYPES.includes(type) ? t('palette.' + type + '.desc') : '';
}

/* ----------------------------- application state ----------------------------- */
let blocks = [];          // ordered linear chain
let selectedId = null;
let datasetId = 'xor';
let dataset = getDataset('xor');
let inference = null;     // { shapes: Map, errors, warnings }

let model = null;
let history = [];         // [{epoch, trainLoss, trainAcc, valLoss, valAcc}]
let runState = 'idle';    // 'idle' | 'running' | 'paused'
let totalEpochsDone = 0;
let epochsTarget = 0;
let elapsedAccumMs = 0;
let segmentStart = 0;
let timerId = null;
let trainJob = null;
let stopFn = null;
let trainError = '';
let lastRunLr = null;
let lastDiverged = null;
let trainGen = 0;         // bumps on stop/pause to drop stale epoch callbacks

let nextId = 1;
let abSelected = 'shallow-vs-deep';
let abResult = null;
let abRunning = false;
let abDiverged = null;
let pendingBlock = null;
let tutorialIndex = -1;
let wizardProgress = null;
let wizardView = null;
let wizardNudge = null;
let dropoutSkipped = false;
let clearTimer = null;

/* ----------------------------- building wizard ----------------------------- */
const WIZARD_STEPS = [
  ['wizard.input.title', 'wizard.input.desc', ['input']],
  ['wizard.hidden.title', 'wizard.hidden.desc', ['linear']],
  ['wizard.activation.title', 'wizard.activation.desc', ['relu', 'sigmoid', 'tanh']],
  ['wizard.dropout.title', 'wizard.dropout.desc', ['dropout']],
  ['wizard.readout.title', 'wizard.readout.desc', ['linear']],
  ['wizard.output.title', 'wizard.output.desc', ['output']],
  ['wizard.done.title', 'wizard.done.desc', []],
];
const recommendations = () => getRecommendations(dataset.inputDim, dataset.numClasses);
const inferWizard = (chain = blocks, skipped = dropoutSkipped) =>
  getWizardState(chain, dataset.inputDim, dataset.numClasses, { dropoutSkipped: skipped });

function wizardReadout() {
  return blocks.find((block, index) => {
    if (block.type !== 'linear') return false;
    const prefix = blocks.slice(0, index + 1);
    const state = inferWizard(prefix, true);
    return state.readoutMismatch || state.stepId === 'output';
  });
}

function renderClearButton() {
  const button = $('#clear-all-btn');
  button.disabled = !blocks.length || runState === 'running' || abRunning;
  if (button.disabled && clearTimer !== null) {
    clearTimeout(clearTimer);
    clearTimer = null;
  }
  button.classList.toggle('armed', clearTimer !== null);
  button.textContent = clearTimer === null ? t('clear.label') : t('clear.confirm');
}

function clearAll() {
  if (!blocks.length || runState === 'running' || abRunning) return;
  if (clearTimer === null) {
    clearTimer = setTimeout(() => { clearTimer = null; renderClearButton(); }, 3000);
    renderClearButton();
    return;
  }
  clearTimeout(clearTimer);
  clearTimer = null;
  if (tutorialIndex >= 0) exitTutorial();
  blocks = [];
  selectedId = null;
  dropoutSkipped = false;
  abDiverged = null;
  trainError = '';
  resetResults();
  refreshFromModel();
  renderProps();
  $('#training-coach').replaceChildren();
}

function renderWizard() {
  const active = wizardView !== null;
  $('#wizard-card').hidden = !active;
  $('#wizard-btn').setAttribute('aria-expanded', String(active));
  $('#train-btn').classList.toggle('wizard-ready', active && wizardProgress.complete);
  const allowed = !active ? [] : wizardView === wizardProgress.stepIndex
    ? wizardProgress.allowedTypes : WIZARD_STEPS[wizardView][2];
  for (const { type } of PALETTE) {
    const tile = $('#palette-' + type);
    if (!tile) continue;
    tile.classList.toggle('wizard-target', active && allowed.includes(type));
    tile.classList.toggle('wizard-dim', active && !allowed.includes(type));
  }
  if (!active) return;
  const [title, description] = WIZARD_STEPS[wizardView];
  const repair = $('#wizard-repair');
  const needsReadout = wizardProgress.readoutMismatch && wizardView === wizardProgress.stepIndex;
  repair.replaceChildren();
  if (needsReadout) {
    const block = wizardReadout();
    const value = recommendations().readoutOut;
    repair.append(recommendationRow(t('rec.readout', { value }), () => {
      if (!block || runState === 'running' || abRunning) return;
      block.out = value;
      selectedId = block.id;
      applyBlockEdit();
    }));
    repair.querySelector('button').disabled = runState === 'running' || abRunning;
  }
  $('#wizard-step').textContent = t('wizard.step', { step: wizardView + 1, total: WIZARD_STEPS.length });
  $('#wizard-title').textContent = t(title);
  $('#wizard-description').textContent = t(description, { ...recommendations(), dim: dataset.inputDim });
  $('#wizard-nudge').textContent = wizardNudge ? wizardNudge()
    : $('#wizard-coach').childElementCount ? t('wizard.fix') : '';
  $('#wizard-prev').disabled = wizardView === 0;
  $('#wizard-next').disabled = !canAdvanceWizard(wizardView, wizardProgress.stepIndex);
  const showingDropout = WIZARD_STEPS[wizardView][2].includes('dropout');
  $('#wizard-skip').hidden = !showingDropout;
  $('#wizard-skip').disabled = !canSkipWizard(wizardView, runState === 'running', abRunning);
}

function setWizardView(view) {
  if (view !== wizardView) wizardNudge = null;
  wizardView = view;
}

function syncWizard() {
  wizardProgress = inferWizard();
  if (wizardView !== null) setWizardView(wizardProgress.stepIndex);
}

function exitWizard() {
  if (wizardView === null) return;
  setWizardView(null);
  renderValidation();
  renderWizard();
}

function openWizard() {
  if (wizardView !== null) return;
  exitTutorial();
  clearPendingBlock();
  renderCanvas();
  syncWizard();
  setWizardView(wizardProgress.stepIndex);
  renderValidation();
  renderWizard();
}

function addWizardBlock(type) {
  if (runState === 'running' || abRunning) return;
  if (!canAddWizardBlock(type)) return;
  const { hiddenLinearOut, readoutOut, dropoutRate } = recommendations();
  const { stepId } = wizardProgress;
  const overrides = type === 'linear' ? { out: stepId === 'readout' ? readoutOut : hiddenLinearOut }
    : type === 'dropout' ? { rate: dropoutRate } : undefined;
  if (type === 'input' || type === 'output' || stepId === 'readout') {
    addBlock(type, overrides);
    return;
  }
  // The first matching prefix puts a replacement before any later steps
  // that survived a deletion. Guided drops use this same chain position.
  const index = blocks.findIndex((_, i) => inferWizard(blocks.slice(0, i)).stepId === stepId);
  addBlockAt(type, index === -1 ? blocks.length : index, overrides);
}

function canAddWizardBlock(type) {
  const showNudge = (message) => {
    wizardNudge = message;
    $('#wizard-nudge').textContent = message();
  };
  if (wizardView !== wizardProgress.stepIndex) {
    showNudge(() => t('wizard.review', { step: wizardProgress.stepIndex + 1 }));
    return false;
  }
  if (wizardProgress.readoutMismatch) {
    const value = recommendations().readoutOut;
    showNudge(() => t('rec.readout', { value }));
    return false;
  }
  if (wizardProgress.stepId === 'output' && blocks.some((block) => block.type === 'output')) {
    showNudge(() => t('wizard.fix'));
    return false;
  }
  if (wizardProgress.allowedTypes.includes(type)) return true;
  if (wizardProgress.allowedTypes.length) {
    showNudge(() => notYetNudge(type, wizardProgress.allowedTypes, currentLang(), t, blockName));
  }
  return false;
}

/* ----------------------------- block model ----------------------------- */
function makeBlock(type) {
  const b = { id: 'blk_' + (nextId++), type };
  if (type === 'linear') { b.out = 8; b.bias = true; }
  else if (type === 'dropout') { b.rate = 0.5; }
  else if (type === 'output') { b.task = 'classification'; }
  return b;
}
function typeClass(type) {
  if (type === 'linear') return 'linear';
  if (type === 'relu' || type === 'sigmoid' || type === 'tanh') return 'activation';
  if (type === 'dropout') return 'dropout';
  return type;
}
const blockLabel = (b) => blockName(b.type);
function blockParamsText(b) {
  if (b.type === 'linear') return t('block.param.out', { out: b.out }) + (b.bias === false ? t('block.param.noBias') : '');
  if (b.type === 'dropout') return t('block.param.rate', { rate: b.rate });
  if (b.type === 'output') return b.task === 'regression' ? t('block.param.regression') : t('block.param.classification');
  return '';
}
function outputTask() {
  const o = blocks.find((b) => b.type === 'output');
  return o && o.task === 'regression' ? 'regression' : 'classification';
}
const outputOutDim = () => (outputTask() === 'regression' ? 1 : dataset.numClasses);
const lossFor = () => (outputTask() === 'regression' ? 'mse' : 'ce');

/* The chain's last Linear IS the logits layer and must be sized to the
   dataset (numClasses, or 1 for regression); Input and Output add no layer. */
function blocksToLayers() {
  const layers = [];
  for (const b of blocks) {
    if (b.type === 'input' || b.type === 'output') continue;
    if (b.type === 'linear') layers.push({ type: 'linear', out: b.out, bias: b.bias !== false });
    else if (b.type === 'dropout') layers.push({ type: 'dropout', rate: b.rate });
    else layers.push({ type: b.type });
  }
  return layers;
}

/* ----------------------------- chain editing ----------------------------- */
function addBlock(type, overrides) {
  const outIdx = blocks.findIndex((b) => b.type === 'output');
  const index = type === 'input' ? 0 : outIdx;
  return addBlockAt(type, index === -1 ? blocks.length : index, overrides);
}
function addBlockAt(type, index, overrides) {
  if (runState === 'running' || abRunning) return null;
  if (type === 'input' || type === 'output') {
    const existing = blocks.find((b) => b.type === type);
    if (existing) { selectBlock(existing.id); return null; }
    index = type === 'input' ? 0 : blocks.length;
  } else {
    const firstGap = blocks[0]?.type === 'input' ? 1 : 0;
    const lastGap = blocks.at(-1)?.type === 'output' ? blocks.length - 1 : blocks.length;
    index = clamp(index, firstGap, lastGap);
  }
  const b = Object.assign(makeBlock(type), overrides);
  blocks.splice(index, 0, b);
  wizardNudge = null;
  selectedId = b.id;
  refreshFromModel();
  renderProps();
  return b;
}
function clearPendingBlock() {
  if (pendingBlock) {
    const el = $('#palette-' + pendingBlock.type);
    if (el) el.setAttribute('aria-pressed', 'false');
    pendingBlock = null;
  }
}
function removeBlock(id) {
  if (runState === 'running' || abRunning) return;
  const i = blocks.findIndex((b) => b.id === id);
  if (i === -1) return;
  blocks.splice(i, 1);
  if (selectedId === id) selectedId = null;
  refreshFromModel();
  renderProps();
}
function selectBlock(id) { selectedId = id; renderCanvas(); renderProps(); }

/* ----------------------------- canvas ----------------------------- */
function makeConnector(index) {
  const el = document.createElement('button');
  el.type = 'button';
  el.className = 'connector';
  el.setAttribute('aria-label', t('canvas.connectorAria'));
  const blocked = !pendingBlock || tutorialIndex >= 0 || runState === 'running' || abRunning;
  el.disabled = blocked;
  el.addEventListener('click', () => {
    if (!pendingBlock || tutorialIndex >= 0 || runState === 'running' || abRunning) return;
    const from = blocks.indexOf(pendingBlock);
    if (from === -1) return;
    const block = pendingBlock;
    blocks.splice(from, 1);
    const inserted = addBlockAt(block.type, index - Number(from < index), block);
    if (inserted) { const node = $('#block-canvas [data-id="' + inserted.id + '"]'); if (node) node.focus(); }
  });
  const line = document.createElement('span');
  line.className = 'connector-line';
  el.append(line);
  return el;
}
function shapeFor(b) {
  const s = inference && inference.shapes ? inference.shapes.get(b.id) : undefined;
  if (s !== undefined && s !== null && s !== '') return s;
  if (b.type === 'input') return String(dataset.inputDim);
  if (b.type === 'output') return String(outputOutDim());
  return '?';
}
function makeBlockEl(b) {
  const el = document.createElement('div');
  el.className = 'block block-' + typeClass(b.type);
  el.dataset.id = b.id;
  el.dataset.blockType = b.type;
  el.tabIndex = 0;
  el.setAttribute('role', 'listitem');
  el.setAttribute('aria-label', [blockLabel(b), blockParamsText(b)].filter(Boolean).join(', '));
  if (b.id === selectedId) el.classList.add('selected');
  if (inference) {
    if (inference.errors.some((e) => e.nodeId === b.id)) el.classList.add('err');
    else if (inference.warnings.some((w) => w.nodeId === b.id)) el.classList.add('warn');
    // keep the coach highlight on the tile itself: renderCanvas() re-renders
    // the canvas after renderValidation(), which would wipe a highlight
    // added only there (e.g. right after a palette click).
    if ([...inference.errors, ...inference.warnings].some((m) => m.nodeId === b.id)) el.classList.add('highlight');
  }
  const t = document.createElement('div');
  t.className = 'block-type';
  t.textContent = blockLabel(b);
  el.append(t);
  const ptext = blockParamsText(b);
  if (ptext) {
    const p = document.createElement('div');
    p.className = 'block-params';
    p.textContent = ptext;
    el.append(p);
  }
  const shape = shapeFor(b);
  if (shape !== '?') {
    const s = document.createElement('div');
    s.className = 'block-shape';
    s.textContent = shape;
    el.append(s);
  }
  const activate = () => { selectBlock(b.id); const node = $('#block-canvas [data-id="' + b.id + '"]'); if (node) node.focus(); };
  el.addEventListener('click', activate);
  el.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    activate();
  });
  return el;
}
function renderCanvas() {
  const c = $('#block-canvas');
  c.innerHTML = '';
  if (blocks.length === 0) {
    const p = document.createElement('p');
    p.className = 'empty-hint';
    p.id = 'canvas-empty';
    p.textContent = t('canvas.empty');
    c.append(p);
    return;
  }
  blocks.forEach((b, i) => {
    if (i > 0) c.append(makeConnector(i));
    c.append(makeBlockEl(b));
  });
}

/* ----------------------------- shape validation ----------------------------- */
function runInference() {
  let res;
  try {
    res = inferShapes(blocks, dataset.inputDim, dataset.numClasses);
  } catch (e) {
    res = { shapes: new Map(), errors: [{ nodeId: null, msg: 'Shape validation failed: ' + (e && e.message ? e.message : e) }], warnings: [] };
  }
  inference = res;
  renderCanvas();
  renderValidation();
  updateShapeReadout();
  updateControls();
}
function renderValidation() {
  const box = $('#validation-msgs');
  const wizardCoach = $('#wizard-coach');
  const repairInWizard = wizardView !== null && blocks.some((block) => block.type === 'output');
  box.replaceChildren();
  wizardCoach.replaceChildren();
  if (inference) {
    const errors = repairInWizard ? wizardCoach : box;
    (inference.errors || []).forEach((e) => {
      if (repairInWizard && wizardProgress.readoutMismatch && e.code === 'final-width-mismatch') return;
      errors.append(coachCardEl(e, false));
    });
    (inference.warnings || []).forEach((w) => box.append(coachCardEl(w, true)));
  }
  highlightOffendingBlocks();
}

/* Show only the active language's message as a last resort when an error
   has no recognised coach code. */
function activeMsg(item) {
  return currentLang() === 'zh'
    ? (item.msgZh || item.msg || '')
    : (item.msg || item.msgZh || '');
}

/* Map a validation item to a stable coach code. Prefers the item's own
   `code` (the coded shapes.js), and falls back to matching the stable
   English message of the pre-code shapes.js so the coach still works
   against the local copy. */
function coachCodeFor(item) {
  if (item.code) return item.code;
  const m = item.msg || '';
  if (m.startsWith('An input block is required')) return 'missing-input';
  if (m.startsWith('An output block is required')) return 'missing-output';
  if (m.startsWith('At least one linear')) return 'missing-linear';
  if (m.startsWith('The chain has no activation')) return 'no-activation';
  if (m.startsWith('Duplicate block ID')) return 'duplicate-id';
  if (m === 'Input must be first.') return 'input-not-first';
  if (m.startsWith('Multidimensional input')) return 'multidim-input';
  if (m.startsWith('Input dimension must be')) return 'input-dim-invalid';
  if (m.startsWith('Input width')) return 'input-dim-mismatch';
  if (m.startsWith('Linear bias must be')) return 'linear-bias-invalid';
  if (m.startsWith('Consecutive linear')) return 'consecutive-linears';
  if (m.startsWith('Linear output must be')) return 'linear-out-range';
  if (m.startsWith('Dropout rate must be')) return 'dropout-rate-range';
  if (m.startsWith('Dropout rate is above')) return 'dropout-high';
  if (m === 'Output must be last.') return 'output-not-last';
  if (m.startsWith('Output task must be')) return 'output-task-invalid';
  if (m.startsWith('Output classes must match')) return 'output-classes-mismatch';
  if (m.startsWith('Unknown block type')) return 'unknown-block';
  if (m.startsWith('Each block must be an object')) return 'block-not-object';
  if (m.startsWith('Each block needs a nonempty')) return 'missing-id';
  return null;
}
function coachParams(item) {
  const p = {};
  if (Number.isInteger(item.requiredWidth)) p.requiredWidth = item.requiredWidth;
  if (Number.isInteger(item.lastOut)) p.lastOut = item.lastOut;
  return p;
}
/* The safe automatic fix for each code, as an applyFix action object.
   Codes with no safe fix (dropout-high, multidim-input, block-not-object)
   return null and render explanation + manual steps only. */
function coachFixApply(code, item) {
  const id = item.nodeId;
  switch (code) {
    case 'missing-input': return { action: 'addInput' };
    case 'missing-output': return { action: 'addOutput' };
    case 'missing-linear': return { action: 'addLinear' };
    case 'no-activation': return { action: 'addActivation' };
    case 'consecutive-linears': return { action: 'insertAfterBlock', nodeId: id, type: 'relu' };
    case 'duplicate-id': return { action: 'assignId', nodeId: id };
    case 'input-not-first': return { action: 'moveInputFirst' };
    case 'input-dim-mismatch': return { action: 'setInputDim', nodeId: id };
    case 'input-dim-invalid': return { action: 'setInputDim', nodeId: id };
    case 'linear-bias-invalid': return { action: 'setBias', nodeId: id };
    case 'linear-out-range': return { action: 'setLinearOut', nodeId: id };
    case 'dropout-rate-range': return { action: 'setDropoutRate', nodeId: id };
    case 'output-not-last': return { action: 'moveOutputLast' };
    case 'output-task-invalid': return { action: 'setTask', nodeId: id };
    case 'output-classes-mismatch': return { action: 'setOutputClasses', nodeId: id };
    case 'unknown-block': return { action: 'removeBlock', nodeId: id };
    case 'final-width-mismatch': return { action: 'insertReadout', value: item.requiredWidth };
    case 'missing-id': return { action: 'assignId', nodeId: id };
    case 'bad-lr': return { action: 'setLr', value: 0.1 };
    case 'bad-epochs': return { action: 'setEpochs', value: 60 };
    case 'bad-batch-size': return { action: 'setBatchSize', value: 16 };
    default: return null;
  }
}
/* A coach card: plain-language explanation, step-by-step fix guidance, and
   a one-click fix button where a safe automatic fix exists. Same visual
   language as the former .vmsg. */
function coachCardEl(item, isWarning) {
  const code = coachCodeFor(item);
  const params = coachParams(item);
  const card = document.createElement('div');
  card.className = 'vmsg coach-card ' + (isWarning ? 'vmsg-warn' : 'vmsg-err');

  const head = document.createElement('div');
  head.className = 'coach-head';
  const badge = document.createElement('span');
  badge.className = 'vmsg-badge';
  badge.setAttribute('aria-hidden', 'true');
  badge.textContent = isWarning ? WARN : ERR;
  const title = document.createElement('span');
  title.className = 'coach-title';
  title.textContent = code ? t('coach.' + code + '.title', params) : (activeMsg(item) || t('coach.generic.title'));
  head.append(badge, title);
  card.append(head);

  const explain = document.createElement('p');
  explain.className = 'coach-explain';
  explain.textContent = code ? t('coach.' + code + '.explain', params) : activeMsg(item);
  card.append(explain);

  const steps = document.createElement('p');
  steps.className = 'coach-steps';
  steps.textContent = code ? t('coach.' + code + '.steps', params) : t('coach.generic.steps');
  card.append(steps);

  const apply = code ? coachFixApply(code, item) : null;
  if (apply) {
    const btn = document.createElement('button');
    btn.className = 'btn btn-accent vmsg-fix';
    btn.textContent = t('coach.' + code + '.fix', params);
    btn.addEventListener('click', () => runFix(apply, card));
    card.append(btn);
  }
  return card;
}
/* Highlight every block that an error or warning points at, and clear the
   highlight when the message clears. Reuses the .block.highlight outline. */
function highlightOffendingBlocks() {
  $$('#block-canvas .block.highlight').forEach((el) => el.classList.remove('highlight'));
  if (!inference) return;
  const ids = new Set();
  (inference.errors || []).forEach((e) => { if (e.nodeId) ids.add(e.nodeId); });
  (inference.warnings || []).forEach((w) => { if (w.nodeId) ids.add(w.nodeId); });
  ids.forEach((id) => {
    const el = $('#block-canvas [data-id="' + id + '"]');
    if (el) el.classList.add('highlight');
  });
}
/* Validate the training controls live and render a coach card next to them. */
function updateTrainingCoach() {
  const box = $('#training-coach');
  if (!box) return;
  box.innerHTML = '';
  const invalid = validateTrainingOptions({
    lr: $('#lr-input').valueAsNumber,
    epochs: $('#epochs-input').valueAsNumber,
    batchSize: $('#batch-input').valueAsNumber,
    optimizer: $('#optimizer-select').value,
  });
  if (invalid) box.append(coachCardEl(invalid, false));
}
function updateShapeReadout() {
  const el = $('#shape-readout');
  if (!blocks.length) { el.textContent = '—'; return; }
  el.textContent = blocks.map((b) => shapeFor(b)).join(' → ');
}
function refreshFromModel() {
  clearPendingBlock();
  syncWizard();
  if (runState !== 'running' && (model || history.length)) resetResults();
  runInference();
}

/* ----------------------------- property panel ----------------------------- */
function field(label, control) {
  const wrap = document.createElement('label');
  wrap.className = 'field';
  const l = document.createElement('span');
  l.className = 'field-label';
  l.textContent = label;
  wrap.append(l, control);
  return wrap;
}
function numberInput(value, onChange, step) {
  const inp = document.createElement('input');
  inp.className = 'input';
  inp.type = 'number';
  inp.step = step || 1;
  inp.value = value;
  inp.addEventListener('input', () => {
    const v = parseFloat(inp.value);
    if (!Number.isFinite(v)) return;
    const out = onChange(v);
    if (typeof out === 'number') inp.value = out;
  });
  return inp;
}
function checkbox(labelText, value, onChange) {
  const row = document.createElement('div');
  row.className = 'check-row';
  const c = document.createElement('input');
  c.type = 'checkbox';
  c.checked = !!value;
  const l = document.createElement('span');
  l.textContent = labelText;
  const id = 'chk_' + Math.random().toString(36).slice(2, 8);
  c.id = id; l.id = id + '_l';
  c.setAttribute('aria-labelledby', l.id);
  c.addEventListener('change', () => onChange(c.checked));
  row.append(c, l);
  return row;
}
function selectField(labelText, options, value, onChange) {
  const sel = document.createElement('select');
  sel.className = 'input';
  options.forEach(([val, text]) => {
    const o = document.createElement('option');
    o.value = val; o.textContent = text;
    sel.append(o);
  });
  sel.value = value;
  sel.addEventListener('change', () => onChange(sel.value));
  return field(labelText, sel);
}
function hint(text) {
  const p = document.createElement('p');
  p.className = 'panel-hint';
  p.textContent = text;
  return p;
}
function recommendationRow(text, apply) {
  const row = document.createElement('div');
  row.className = 'wizard-rec';
  const label = document.createElement('span');
  label.textContent = text;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'btn';
  button.textContent = t('rec.adopt');
  button.setAttribute('aria-label', text + ' · ' + button.textContent);
  button.addEventListener('click', apply);
  row.append(label, button);
  return row;
}

function propertyRecommendation(input, value) {
  return recommendationRow(t('rec.value', { value }), () => {
    input.value = value;
    input.dispatchEvent(new Event('input'));
  });
}

function renderProps() {
  const content = $('#props-content');
  content.innerHTML = '';
  const b = blocks.find((x) => x.id === selectedId);
  $('#props-empty').style.display = b ? 'none' : '';
  $('#delete-block-btn').disabled = !b || runState === 'running' || abRunning;
  if (!b) return;
  if (runState === 'running' || abRunning) { content.append(hint(t('props.locked'))); return; }
  if (b.type === 'linear') {
    const readout = wizardReadout() || (blocks.some((block) => block.type === 'output')
      ? blocks.findLast((block) => block.type === 'linear') : null);
    const isReadout = b === readout;
    const { readoutOut, hiddenLinearOut } = recommendations();
    const value = isReadout ? readoutOut : hiddenLinearOut;
    const note = hint(t('rec.readout', { value }));
    note.classList.add('wizard-recommendation-note');
    note.hidden = !isReadout || b.out === value;
    const input = numberInput(b.out, (v) => {
      b.out = Math.max(1, Math.round(v));
      note.hidden = !isReadout || b.out === value;
      refreshFromModel();
      return b.out;
    }, 1);
    content.append(field(t('props.linear.out'), input), propertyRecommendation(input, value), note);
    content.append(checkbox(t('props.linear.bias'), b.bias, (v) => { b.bias = v; refreshFromModel(); }));
  } else if (b.type === 'dropout') {
    const input = document.createElement('input');
    input.className = 'input';
    input.type = 'number';
    input.step = 'any';
    input.value = b.rate;
    input.setAttribute('aria-describedby', 'dropout-error');
    const error = hint('');
    error.id = 'dropout-error';
    error.classList.add('input-error');
    error.setAttribute('role', 'status');
    const { dropoutRate } = recommendations();
    const note = hint(t('rec.dropoutHigh', { value: dropoutRate }));
    note.classList.add('wizard-recommendation-note');
    note.hidden = b.rate <= 0.7;
    input.addEventListener('input', () => {
      const rate = input.valueAsNumber;
      const valid = Number.isFinite(rate) && rate >= 0 && rate <= 0.9;
      input.setAttribute('aria-invalid', String(!valid));
      error.textContent = valid ? '' : t('props.dropout.error');
      if (valid && rate !== b.rate) { b.rate = rate; refreshFromModel(); }
      note.hidden = !valid || rate <= 0.7;
    });
    content.append(field(t('props.dropout.rate'), input), propertyRecommendation(input, dropoutRate), error, note);
  } else if (b.type === 'output') {
    content.append(selectField(t('props.output.task'), [
      ['classification', t('props.output.classification')],
      ['regression', t('props.output.regression')],
    ], b.task, (v) => { b.task = v; refreshFromModel(); }));
  } else {
    content.append(hint(t('props.noParams', { name: blockLabel(b) })));
  }
}

/* ----------------------------- controls ----------------------------- */
function renderTrainingRecommendations() {
  const { lr, epochs, batchSize } = recommendations();
  const controls = [
    ['#lr-input', t('field.lr'), lr],
    ['#epochs-input', t('field.epochs'), epochs],
    ['#batch-input', t('field.batch'), batchSize],
  ];
  $('#wizard-rec-train').replaceChildren(...controls.map(([selector, label, value]) =>
    recommendationRow(t('rec.train', { label, value }), () => {
      const input = $(selector);
      input.value = value;
      input.dispatchEvent(new Event('input'));
    })));
}

function updateControls() {
  const errors = inference ? inference.errors : [];
  const hasErrors = errors.length > 0;
  const running = runState === 'running';
  const empty = blocks.length === 0;
  $('#train-btn').disabled = hasErrors || running || abRunning || empty;
  $('#start-btn').disabled = hasErrors || running || abRunning || empty;
  $('#pause-btn').disabled = !running;
  $('#stop-btn').disabled = runState === 'idle' && !abRunning;
  $('#ab-run').disabled = running || abRunning;
  $('#start-btn').textContent = runState === 'paused' ? t('btn.resume') : t('btn.start');
  const reason = $('#train-reason');
  reason.style.color = trainError ? 'var(--danger)' : '';
  if (trainError) reason.textContent = t('reason.error', { msg: trainError });
  else if (abRunning) reason.textContent = t('reason.abRunning');
  else if (hasErrors) {
    const first = errors[0];
    const code = coachCodeFor(first);
    const shortMsg = code ? t('coach.' + code + '.title', coachParams(first)) : (activeMsg(first) || t('reason.disabledGeneric'));
    reason.textContent = t('reason.disabled', { msg: shortMsg });
  } else if (running) reason.textContent = t('reason.training');
  else reason.textContent = '';
  updateTrainingCoach();
  renderClearButton();
  renderWizard();
  $$('#wizard-rec-train button').forEach((button) => { button.disabled = running || abRunning; });
}

/* ----------------------------- dataset switcher ----------------------------- */
function renderDatasetSwitcher() {
  const wrap = $('#dataset-switcher');
  wrap.innerHTML = '';
  Object.keys(DATASETS).forEach((id) => {
    const ds = DATASETS[id];
    const btn = document.createElement('button');
    btn.className = 'seg-btn';
    btn.dataset.id = id;
    btn.setAttribute('role', 'tab');
    btn.setAttribute('aria-selected', 'false');
    btn.textContent = datasetName(id);
    btn.addEventListener('click', () => selectDataset(id));
    wrap.append(btn);
  });
}
const KNOWN_DATASETS = ['xor', 'moons', 'tabular'];
function datasetName(id) {
  return KNOWN_DATASETS.includes(id) ? t('dataset.' + id) : (DATASETS[id]?.name || id);
}
function updateDatasetMeta() {
  $('#dataset-meta').textContent =
    t('dataset.meta', { dim: dataset.inputDim, classes: dataset.numClasses }) + (dataset.plot2d ? t('dataset.meta2d') : '');
  $$('#dataset-switcher .seg-btn').forEach((b) => {
    const on = b.dataset.id === datasetId;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', String(on));
  });
}
function setDataset(id) {
  datasetId = id;
  dataset = getDataset(id);
  if (!abRunning) clearABResult();
  hardResetTraining();
  updateDatasetMeta();
  renderDecisionLegend();
}
function selectDataset(id) {
  exitWizard();
  dropoutSkipped = false;
  setDataset(id);
  renderTrainingRecommendations();
  refreshFromModel();
  renderProps();
  drawDecision();
}

/* ----------------------------- training lifecycle ----------------------------- */
function currentElapsedMs() {
  let ms = elapsedAccumMs;
  if (runState === 'running') ms += performance.now() - segmentStart;
  return ms;
}
function updateEpochDisplay() {
  $('#epoch-display').textContent = t('meta.epochLabel') + ' ' + totalEpochsDone + (epochsTarget ? ' / ' + epochsTarget : '');
}
function updateTimeDisplay() {
  $('#time-display').textContent = (currentElapsedMs() / 1000).toFixed(1) + 's';
}
function startTimer() { stopTimer(); timerId = setInterval(() => { if (runState === 'running') updateTimeDisplay(); }, 100); }
function stopTimer() { if (timerId) { clearInterval(timerId); timerId = null; } }

function invokeTrain(modelObj, data, opts, onEpoch) {
  let result;
  try { result = train(modelObj, data, opts, onEpoch); }
  catch (e) { return { job: Promise.reject(e), stop: null }; }
  const job = result && typeof result.then === 'function' ? result
    : result && result.promise && typeof result.promise.then === 'function' ? result.promise
    : null;
  let stop = null;
  if (result && typeof result.stop === 'function') stop = () => result.stop();
  else if (job && typeof job.stop === 'function') stop = () => job.stop();
  return { job: job || Promise.resolve(), stop };
}
function showError(msg) { trainError = msg; updateControls(); }

/* validate training settings via the pure validator — no silent coercion;
   reports the first error (translated) and renders the training coach card */
function readTrainingOptions(reportError) {
  const lr = $('#lr-input').valueAsNumber;
  const epochs = $('#epochs-input').valueAsNumber;
  const batchSize = $('#batch-input').valueAsNumber;
  const optimizer = $('#optimizer-select').value;
  const invalid = validateTrainingOptions({ lr, epochs, batchSize, optimizer });
  if (invalid) { reportError(trainingOptionMsg(invalid)); return null; }
  return { lr, epochs, batchSize, optimizer, loss: lossFor() };
}
function trainingOptionMsg(invalid) {
  return invalid.code ? t('coach.' + invalid.code + '.title') : activeMsg(invalid);
}

async function startOrResume() {
  if (abRunning) { showError(t('err.stopAbFirst')); return; }
  if (runState === 'running' || inference?.errors.length || !blocks.length) return;
  const opts = readTrainingOptions(showError);
  if (!opts) return;
  const layers = blocksToLayers();
  if (!layers.length) return;

  if (runState === 'idle') {
    resetResults();
    try { model = createModel(layers, dataset.inputDim); }
    catch (e) { showError(t('err.createModel', { msg: e.message })); return; }
  }

  epochsTarget = opts.epochs;
  opts.epochs -= totalEpochsDone;
  if (opts.epochs <= 0) { showError(t('err.resumeEpochs')); return; }

  const previousJob = trainJob;
  const gen = ++trainGen;
  runState = 'running';
  const startedAt = performance.now();
  segmentStart = startedAt;
  trainError = '';
  lastDiverged = null;
  abDiverged = null;
  $('#diagnose-results').replaceChildren();
  clearPendingBlock();
  renderCanvas();
  renderProps();
  startTimer();
  updateControls();
  updateEpochDisplay();

  let failed = false;
  try {
    if (previousJob) await previousJob.catch(() => {});
    if (gen !== trainGen) return;
    const { job, stop } = invokeTrain(model, dataset, opts, (info) => onEpoch(info, gen));
    trainJob = job;
    stopFn = stop;
    lastRunLr = opts.lr;
    const result = await job;
    if (gen === trainGen && result?.diverged) {
      lastDiverged = divergenceFinding('Training diverged', result.reason, opts.lr);
      showError(lastDiverged.title + ' — ' + lastDiverged.detail);
    }
  } catch (e) {
    if (gen === trainGen) { failed = true; showError(t('err.trainErrored', { msg: e.message })); }
  } finally {
    if (gen === trainGen && runState === 'running') {
      stopTimer();
      runState = 'idle';
      stopFn = null;
      trainJob = null;
      elapsedAccumMs += performance.now() - startedAt;
      updateControls();
      updateTimeDisplay();
      drawDecision();
      renderProps();
      if (!failed) afterTrainingFinished();
    }
  }
}
function onEpoch(info, gen) {
  if (gen !== trainGen) return;
  totalEpochsDone++;
  history.push({ epoch: totalEpochsDone, trainLoss: info.trainLoss, trainAcc: info.trainAcc, valLoss: info.valLoss, valAcc: info.valAcc });
  updateEpochDisplay();
  updateTimeDisplay();
  drawCharts();
  renderResultsExplainer($('#results-explainer-panel'), history, dataset);
  if (totalEpochsDone % 5 === 0 || totalEpochsDone >= epochsTarget) drawDecision();
}
function pause() {
  if (runState !== 'running') return;
  runState = 'paused';
  trainGen++;
  elapsedAccumMs += performance.now() - segmentStart;
  stopTimer();
  if (stopFn) { try { stopFn(); } catch { /* noop */ } }
  updateControls();
  updateTimeDisplay();
  renderProps();
}
function stop() { hardResetTraining(); }
function hardResetTraining() {
  trainGen++;
  stopTimer();
  if (stopFn) { try { stopFn(); } catch { /* noop */ } }
  stopFn = null;
  trainJob = null;
  if (abRunning) { abRunning = false; clearABResult(); setAbStatus('Comparison stopped.'); }
  trainError = '';
  resetResults();
  renderProps();
}
function resetResults() {
  runState = 'idle';
  model = null;
  history = [];
  lastRunLr = null;
  lastDiverged = null;
  totalEpochsDone = 0;
  epochsTarget = 0;
  elapsedAccumMs = 0;
  updateControls();
  updateEpochDisplay();
  updateTimeDisplay();
  drawCharts();
  drawDecision();
  renderResultsExplainer($('#results-explainer-panel'), history, dataset);
  $('#diagnose-results').replaceChildren();
}
function afterTrainingFinished() { drawCharts(); runDiagnose(); }

/* ----------------------------- flat line charts ----------------------------- */
function fmtTick(v) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 100) return String(Math.round(v));
  if (a >= 1) return v.toFixed(1);
  return v.toFixed(2);
}
function drawChart(canvas, series, opts) {
  if (!canvas) return;
  opts = opts || {};
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || canvas.parentElement.clientWidth || 320;
  const cssH = canvas.clientHeight || 190;
  if (cssW < 10) return;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const padL = 46, padR = 14, padT = 18, padB = 22;
  const W = cssW - padL - padR;
  const H = cssH - padT - padB;

  const pts = [];
  series.forEach((s) => (s.points || []).forEach((p) => { if (finiteN(p.x) && finiteN(p.y)) pts.push({ x: +p.x, y: +p.y }); }));

  let xmax = 1;
  pts.forEach((p) => { if (p.x > xmax) xmax = p.x; });

  let ymin = opts.ymin, ymax = opts.ymax;
  if (ymin === undefined || ymax === undefined) {
    let lo = Infinity, hi = -Infinity;
    pts.forEach((p) => { if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; });
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) hi = lo + 1;
    const padY = (hi - lo) * 0.08;
    if (ymin === undefined) ymin = lo - padY;
    if (ymax === undefined) ymax = hi + padY;
    if (opts.ymin === undefined && lo >= 0) ymin = 0;
  }
  const sx = (x) => padL + (x / Math.max(xmax, 1)) * W;
  const sy = (y) => padT + (1 - (y - ymin) / (ymax - ymin)) * H;

  ctx.font = '10px ui-monospace, Menlo, Consolas, monospace';

  // horizontal hairline rules + y ticks
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const yv = ymin + (ymax - ymin) * (i / ticks);
    const yy = sy(yv);
    ctx.strokeStyle = COL.rule;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + W, yy); ctx.stroke();
    ctx.fillStyle = COL.muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtTick(yv), padL - 6, yy);
  }
  // axis frame in ink
  ctx.strokeStyle = COL.ink;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(padL, padT, W, H);

  // x ticks
  const xTicks = Math.min(6, Math.max(1, Math.floor(xmax)));
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xStep = Math.max(1, Math.ceil(xmax / xTicks));
  for (let xv = xStep; xv <= xmax + 0.5; xv += xStep) {
    ctx.fillStyle = COL.muted;
    ctx.fillText(String(Math.round(xv)), sx(xv), padT + H + 6);
  }

  // series + legend
  let lx = padL + 8;
  const legendY = 6;
  ctx.textBaseline = 'middle';
  series.forEach((s) => {
    const spts = (s.points || []).filter((p) => finiteN(p.x) && finiteN(p.y));
    if (spts.length === 0) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(s.dashed ? [5, 4] : []);
    ctx.beginPath();
    spts.forEach((p, i) => { const X = sx(+p.x), Y = sy(+p.y); if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y); });
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.6;
    ctx.setLineDash(s.dashed ? [5, 4] : []);
    ctx.beginPath(); ctx.moveTo(lx, legendY + 5); ctx.lineTo(lx + 14, legendY + 5); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = COL.muted;
    ctx.textAlign = 'left';
    ctx.fillText(s.name, lx + 18, legendY + 5);
    lx += 18 + 14 + ctx.measureText(s.name).width + 16;
  });
}
function drawCharts() {
  const loss = $('#loss-chart');
  const acc = $('#acc-chart');
  const last = history.at(-1);
  const epochTxt = last ? t('chart.aria.atEpoch', { epoch: last.epoch }) : t('chart.aria.noEpochs');
  loss.setAttribute('aria-label', t('chart.aria.loss') + epochTxt + (last ? t('chart.aria.trainVal', { train: num(last.trainLoss), val: num(last.valLoss) }) : ''));
  acc.setAttribute('aria-label', t('chart.aria.accuracy') + epochTxt + (last ? t('chart.aria.trainVal', { train: pct(last.trainAcc), val: pct(last.valAcc) }) : ''));

  const body = $('#training-data');
  if (body.rows.length > history.length) body.replaceChildren();
  for (const h of history.slice(body.rows.length)) {
    const row = body.insertRow();
    [h.epoch, num(h.trainLoss), num(h.valLoss), pct(h.trainAcc), pct(h.valAcc)].forEach((v) => { row.insertCell().textContent = v; });
  }

  drawChart(loss, [
    { name: 'train', color: COL.ink, points: history.map((h) => ({ x: h.epoch, y: h.trainLoss })) },
    { name: 'val', color: COL.vermilion, dashed: true, points: history.map((h) => ({ x: h.epoch, y: h.valLoss })) },
  ], { ymin: 0 });
  drawChart(acc, [
    { name: 'train', color: COL.ink, points: history.map((h) => ({ x: h.epoch, y: h.trainAcc })) },
    { name: 'val', color: COL.vermilion, dashed: true, points: history.map((h) => ({ x: h.epoch, y: h.valAcc })) },
  ], { ymin: 0, ymax: 1 });
}

/* ----------------------------- decision boundary (flat, per class) ----------------------------- */
function computeBounds() {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  [dataset.train.X, dataset.val ? dataset.val.X : []].forEach((X) => (X || []).forEach((row) => {
    xmin = Math.min(xmin, row[0]); xmax = Math.max(xmax, row[0]);
    ymin = Math.min(ymin, row[1]); ymax = Math.max(ymax, row[1]);
  }));
  if (!isFinite(xmin)) { xmin = -1; xmax = 1; ymin = -1; ymax = 1; }
  const px = (xmax - xmin) * 0.15 || 0.5;
  const py = (ymax - ymin) * 0.15 || 0.5;
  return { xMin: xmin - px, xMax: xmax + px, yMin: ymin - py, yMax: ymax + py };
}
function cellClass(cell) {
  if (cell == null) return 0;
  if (Array.isArray(cell) || (typeof cell === 'object' && typeof cell.length === 'number')) {
    const arr = Array.from(cell);
    return arr.length ? argmax(arr) : 0;
  }
  const n = Number(cell);
  return Number.isFinite(n) ? Math.round(n) : 0;
}
function trueClass(yi) { return Array.isArray(yi) ? argmax(yi) : Math.round(Number(yi)); }
function clearCanvas(canvas) {
  const ctx = canvas.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}
/* decisionGrid convention: grid[0] is the TOP row (largest y), column 0 is
   the LEFT (smallest x). Each cell is a predicted class index. */
function renderDecision(canvas, grid, bounds, n) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 320;
  const cssH = canvas.clientHeight || 300;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const cw = cssW / n, ch = cssH / n;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const cls = cellClass(grid[r] ? grid[r][c] : null);
      ctx.fillStyle = classTint(cls);
      ctx.fillRect(c * cw, r * ch, cw + 0.6, ch + 0.6);
    }
  }
  // training points, solid class colour with a hard ink edge
  const X = dataset.train.X, y = dataset.train.y;
  const { xMin, xMax, yMin, yMax } = bounds;
  const px = (x) => ((x - xMin) / (xMax - xMin)) * cssW;
  const py = (v) => (1 - (v - yMin) / (yMax - yMin)) * cssH;
  for (let i = 0; i < X.length; i++) {
    ctx.beginPath();
    ctx.arc(px(X[i][0]), py(X[i][1]), 4, 0, Math.PI * 2);
    ctx.fillStyle = classSolid(trueClass(y[i]));
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = COL.ink;
    ctx.stroke();
  }
}
function renderDecisionLegend() {
  const box = $('#decision-legend');
  if (!box) return;
  box.innerHTML = '';
  if (!dataset.plot2d) return;
  for (let c = 0; c < dataset.numClasses; c++) {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const sw = document.createElement('span');
    sw.className = 'legend-swatch';
    sw.style.background = classSolid(c);
    const lab = document.createElement('span');
    lab.textContent = t('legend.class', { n: c });
    item.append(sw, lab);
    box.append(item);
  }
}
function drawDecision() {
  const canvas = $('#decision-canvas');
  const note = $('#decision-note');
  const describe = (m) => { note.textContent = m; canvas.setAttribute('aria-label', t('decision.aria', { name: datasetName(datasetId), msg: m })); };
  if (!dataset.plot2d) { describe(t('decision.only2d')); clearCanvas(canvas); return; }
  if (!model) { describe(t('decision.train')); clearCanvas(canvas); return; }
  if (lastDiverged) { describe(t('decision.diverged')); clearCanvas(canvas); return; }
  const bounds = computeBounds();
  const n = 40;
  let grid;
  try { grid = decisionGrid(model, bounds, n); }
  catch (e) { describe(t('decision.gridError', { msg: e.message })); clearCanvas(canvas); return; }
  describe(t('decision.model', { epochs: totalEpochsDone }));
  renderDecision(canvas, grid, bounds, n);
}

/* ----------------------------- results explainer ----------------------------- */
function resultsExplainerVerdict(valAcc) {
  if (valAcc >= 0.99) return { tone: 'success', label: t('resultsExplainer.learned'), thumbsUp: true };
  if (valAcc >= 0.90) return { tone: 'success', label: t('resultsExplainer.good') };
  if (valAcc >= 0.70) return { tone: 'amber', label: t('resultsExplainer.partial') };
  return { tone: 'danger', label: t('resultsExplainer.low') };
}

function renderResultsExplainer(panel, records, data) {
  const latest = records.at(-1);
  panel.hidden = !latest;
  if (!latest) return;

  panel.querySelector('#results-explainer-title').textContent = t('resultsExplainer.title');
  panel.querySelector('#results-explainer-metrics').textContent = t('resultsExplainer.metrics');
  panel.querySelector('#results-explainer-latest').textContent = t('resultsExplainer.latest', {
    epoch: latest.epoch,
    trainLoss: num(latest.trainLoss), valLoss: num(latest.valLoss),
    trainAcc: pct(latest.trainAcc), valAcc: pct(latest.valAcc),
  });
  const doc = panel.ownerDocument;
  const conclusion = panel.querySelector('#results-explainer-conclusion');
  const { tone, label, thumbsUp } = resultsExplainerVerdict(latest.valAcc);
  const badge = doc.createElement('span');
  badge.className = 'results-verdict-badge';
  badge.dataset.tone = tone;
  badge.textContent = label;
  if (thumbsUp) {
    badge.insertAdjacentHTML('afterbegin', `
      <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor"
           stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M7 10v10H3V10h4Zm0 0 5-7a2 2 0 0 1 2 2l-1 5h6a2 2 0 0 1 2 2.4l-1.4 6a2 2 0 0 1-2 1.6H7"/>
      </svg>`);
  }
  conclusion.replaceChildren(badge);
  if (tone !== 'success') {
    const hint = doc.createElement('span');
    hint.className = 'results-verdict-hint';
    hint.textContent = t('resultsExplainer.verdictHint', { diagnoser: t('panel.diag.title') });
    conclusion.append(' ', hint);
  }
  panel.querySelector('#results-explainer-boundary').textContent = data.plot2d
    ? t('resultsExplainer.boundary')
    : t('resultsExplainer.noBoundary', { inputs: data.inputDim });

  const classes = panel.querySelector('#results-explainer-classes');
  const reading = panel.querySelector('#results-explainer-reading');
  classes.replaceChildren();
  classes.hidden = !data.plot2d;
  reading.hidden = !data.plot2d;
  if (!data.plot2d) return;

  reading.textContent = t('resultsExplainer.reading');
  for (let c = 0; c < data.numClasses; c++) {
    const item = doc.createElement('span');
    item.className = 'legend-item';
    const swatch = doc.createElement('span');
    swatch.className = 'legend-swatch';
    swatch.style.background = classSolid(c);
    swatch.setAttribute('aria-hidden', 'true');
    item.append(swatch, t('resultsExplainer.class', { n: c }));
    classes.append(item);
  }
}

/* ----------------------------- presets ----------------------------- */
const PRESETS = [
  {
    id: 'xor-small', nameKey: 'preset.xorSmall.name', descKey: 'preset.xorSmall.desc', dataset: 'xor',
    build: () => [
      makeBlock('input'),
      Object.assign(makeBlock('linear'), { out: 8, bias: true }),
      makeBlock('relu'),
      Object.assign(makeBlock('linear'), { out: 2, bias: true }),
      Object.assign(makeBlock('output'), { task: 'classification' }),
    ],
  },
  {
    id: 'deeper', nameKey: 'preset.deeper.name', descKey: 'preset.deeper.desc', dataset: 'moons',
    build: () => [
      makeBlock('input'),
      Object.assign(makeBlock('linear'), { out: 16, bias: true }),
      makeBlock('relu'),
      Object.assign(makeBlock('linear'), { out: 8, bias: true }),
      makeBlock('relu'),
      Object.assign(makeBlock('linear'), { out: 2, bias: true }),
      Object.assign(makeBlock('output'), { task: 'classification' }),
    ],
  },
  {
    id: 'no-activation', nameKey: 'preset.noActivation.name', descKey: 'preset.noActivation.desc', dataset: 'xor',
    build: () => [
      makeBlock('input'),
      Object.assign(makeBlock('linear'), { out: 8, bias: true }),
      Object.assign(makeBlock('linear'), { out: 4, bias: true }),
      Object.assign(makeBlock('linear'), { out: 2, bias: true }),
      Object.assign(makeBlock('output'), { task: 'classification' }),
    ],
  },
];
function buildPresets() {
  const list = $('#preset-list');
  list.innerHTML = '';
  PRESETS.forEach((p) => {
    const el = document.createElement('button');
    el.className = 'preset-item';
    const name = document.createElement('div');
    name.className = 'preset-name';
    name.textContent = t(p.nameKey);
    const desc = document.createElement('div');
    desc.className = 'preset-desc';
    desc.textContent = t(p.descKey);
    el.append(name, desc);
    el.addEventListener('click', () => loadPreset(p));
    list.append(el);
  });
}
function loadPreset(p) {
  exitWizard();
  dropoutSkipped = false;
  exitTutorial();
  setDataset(p.dataset);
  blocks = p.build();
  selectedId = null;
  refreshFromModel();
  renderProps();
  drawDecision();
}

/* ----------------------------- diagnoser ----------------------------- */
const DIAG_CODES = new Set(['diverged', 'no-nonlinearity', 'stuck-majority', 'flat-loss', 'overfit', 'plateau', 'oscillating']);
function divergenceFinding(title, reason, lr) {
  return {
    code: 'diverged', title,
    detail: reason || t('diverged.detailFallback'),
    fix: { label: 'Lower learning rate ×0.1', apply: { action: 'setLr', value: lr * 0.1 } },
  };
}
function runDiagnose() {
  const box = $('#diagnose-results');
  box.innerHTML = '';
  if (abDiverged) box.append(makeFindingEl(abDiverged));
  if (lastDiverged) box.append(makeFindingEl(lastDiverged));
  if (abDiverged || lastDiverged) return;
  if (!model || history.length === 0 || lastRunLr === null) {
    const p = document.createElement('p');
    p.className = 'panel-hint';
    p.textContent = t('diag.needTrain');
    box.append(p);
    return;
  }
  let findings;
  try { findings = diagnose(history, model, dataset, { lr: lastRunLr, loss: lossFor() }) || []; }
  catch (e) { findings = [{ code: 'diag-error', title: t('diag.unavailableTitle'), detail: (e && e.message) || String(e), fix: null }]; }
  if (findings.length === 0) {
    const p = document.createElement('p');
    p.className = 'panel-hint';
    p.style.color = 'var(--success)';
    p.textContent = t('diag.healthy');
    box.append(p);
    return;
  }
  findings.forEach((f) => box.append(makeFindingEl(f)));
}
/* Translate a diagnoser finding by its stable code; fall back to whatever
   the finding itself carries for codes outside the known set. */
function findingTitle(f) {
  return DIAG_CODES.has(f.code) ? t('diag.code.' + f.code + '.title') : (f.title || f.code || '');
}
function findingDetail(f) {
  return DIAG_CODES.has(f.code) ? t('diag.code.' + f.code + '.detail') : (f.detail || '');
}
function fixLabel(fix) {
  const a = (fix && fix.apply) || {};
  if (a.action === 'addActivation') return t('fix.addRelu');
  if (a.action === 'insertDropout') return t('fix.insertDropout', { rate: a.rate ?? 0.3 });
  if (a.action === 'stop') return t('fix.stopTraining');
  if (a.action === 'setLr') return (fix.label || '').includes('Raise') ? t('fix.raiseLr') : t('fix.lowerLr');
  return fix.label || a.action || '';
}
function makeFindingEl(f) {
  const div = document.createElement('div');
  div.className = 'finding';
  const titleEl = document.createElement('div');
  titleEl.className = 'finding-title';
  titleEl.textContent = findingTitle(f);
  const detailEl = document.createElement('div');
  detailEl.className = 'finding-detail';
  detailEl.textContent = findingDetail(f);
  div.append(titleEl, detailEl);
  if (f.fix && f.fix.apply) {
    const btn = document.createElement('button');
    btn.className = 'btn btn-accent finding-fix';
    btn.textContent = t('diag.fixPrefix', { label: fixLabel(f.fix) });
    btn.addEventListener('click', () => runFix(f.fix.apply, div));
    div.append(btn);
  }
  return div;
}
function insertBeforeLastLinear(type, overrides) {
  const index = blocks.findLastIndex((b) => b.type === 'linear');
  return index === -1 ? addBlock(type, overrides) : addBlockAt(type, index, overrides);
}
function insertAfterFirstLinear(type, overrides) {
  const index = blocks.findIndex((b) => b.type === 'linear');
  return index === -1 ? addBlock(type, overrides) : addBlockAt(type, index + 1, overrides);
}
/* ----------------------------- the one fix engine ----------------------------- */
const findBlockById = (id) => blocks.find((b) => b.id === id) || null;
function clearTrainError() { trainError = ''; updateControls(); updateTrainingCoach(); }
function applyBlockEdit() { refreshFromModel(); renderProps(); }
function normalizeRate(rate) {
  const r = Number(rate);
  if (!Number.isFinite(r)) return 0.5;
  if (r < 0) return 0;
  if (r >= 1) return 0.5;
  return r;
}
function moveBlock(type, toEnd) {
  const i = blocks.findIndex((b) => b.type === type);
  if (i === -1 || runState === 'running' || abRunning) return false;
  const [b] = blocks.splice(i, 1);
  if (toEnd) blocks.push(b); else blocks.unshift(b);
  applyBlockEdit();
  return true;
}
function assignFreshId(nodeId) {
  if (runState === 'running' || abRunning) return false;
  let target = null;
  if (nodeId) {
    const matches = blocks.filter((b) => b.id === nodeId);
    target = matches.length > 1 ? matches[matches.length - 1] : matches[0];
  }
  if (!target) target = blocks.find((b) => typeof b.id !== 'string' || !b.id.trim());
  if (!target) return false;
  target.id = 'blk_' + (nextId++);
  applyBlockEdit();
  return true;
}

/* Every coach / diagnoser fix flows through here; the applyFix action set is
   the frozen fix-action contract and mirrors the backend fix-simulations. */
function runFix(a, hostEl) {
  if (!a) return;
  let msg = '';
  switch (a.action) {
    case 'setLr':
      $('#lr-input').value = a.value; clearTrainError(); msg = t('fix.msg.setLr', { value: a.value }); break;
    case 'setEpochs':
      $('#epochs-input').value = a.value; clearTrainError(); msg = t('fix.msg.setEpochs', { value: a.value }); break;
    case 'setBatchSize':
      $('#batch-input').value = a.value; clearTrainError(); msg = t('fix.msg.setBatchSize', { value: a.value }); break;
    case 'insertDropout': {
      const b = insertBeforeLastLinear('dropout', { rate: typeof a.rate === 'number' ? a.rate : 0.5 });
      msg = b ? t('fix.msg.insertDropout', { rate: b.rate }) : t('fix.msg.insertDropoutFail'); break;
    }
    case 'addActivation': {
      const b = insertAfterFirstLinear('relu');
      msg = b ? t('fix.msg.addActivation') : t('fix.msg.addActivationFail'); break;
    }
    case 'stop': stop(); msg = t('fix.msg.stopped'); break;
    case 'addInput': { const b = addBlock('input'); msg = b ? t('fix.msg.addInput') : t('fix.msg.fail'); break; }
    case 'addOutput': { const b = addBlock('output'); msg = b ? t('fix.msg.addOutput') : t('fix.msg.fail'); break; }
    case 'addLinear': {
      const outIdx = blocks.findIndex((x) => x.type === 'output');
      const b = addBlockAt('linear', outIdx === -1 ? blocks.length : outIdx, { out: outputOutDim(), bias: true });
      msg = b ? t('fix.msg.addLinear') : t('fix.msg.fail'); break;
    }
    case 'insertReadout': {
      const outIdx = blocks.findIndex((x) => x.type === 'output');
      const width = Number.isInteger(a.value) ? a.value : outputOutDim();
      const b = addBlockAt('linear', outIdx === -1 ? blocks.length : outIdx, { out: width, bias: true });
      msg = b ? t('fix.msg.insertReadout') : t('fix.msg.fail'); break;
    }
    case 'insertAfterBlock': {
      const idx = blocks.findIndex((x) => x.id === a.nodeId);
      const b = idx === -1 ? addBlock(a.type || 'relu') : addBlockAt(a.type || 'relu', idx + 1);
      msg = b ? t('fix.msg.insertRelu') : t('fix.msg.fail'); break;
    }
    case 'moveInputFirst': msg = moveBlock('input', false) ? t('fix.msg.moveInputFirst') : t('fix.msg.fail'); break;
    case 'moveOutputLast': msg = moveBlock('output', true) ? t('fix.msg.moveOutputLast') : t('fix.msg.fail'); break;
    case 'setInputDim': {
      const b = findBlockById(a.nodeId) || blocks.find((x) => x.type === 'input');
      if (b && runState !== 'running' && !abRunning) { b.inputDim = dataset.inputDim; applyBlockEdit(); msg = t('fix.msg.setInputDim'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'setBias': {
      const b = findBlockById(a.nodeId);
      if (b && b.type === 'linear' && runState !== 'running' && !abRunning) { b.bias = true; applyBlockEdit(); msg = t('fix.msg.setBias'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'setLinearOut': {
      const b = findBlockById(a.nodeId);
      if (b && b.type === 'linear' && runState !== 'running' && !abRunning) {
        const current = Math.round(Number(b.out)); b.out = clamp(Number.isFinite(current) ? current : 1, 1, 512);
        applyBlockEdit(); msg = t('fix.msg.setLinearOut');
      } else msg = t('fix.msg.fail');
      break;
    }
    case 'setDropoutRate': {
      const b = findBlockById(a.nodeId);
      if (b && b.type === 'dropout' && runState !== 'running' && !abRunning) { b.rate = normalizeRate(b.rate); applyBlockEdit(); msg = t('fix.msg.setDropoutRate'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'setOutputClasses': {
      const b = findBlockById(a.nodeId) || blocks.find((x) => x.type === 'output');
      if (b && runState !== 'running' && !abRunning) { b.numClasses = dataset.numClasses; applyBlockEdit(); msg = t('fix.msg.setOutputClasses'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'setTask': {
      const b = findBlockById(a.nodeId) || blocks.find((x) => x.type === 'output');
      if (b && runState !== 'running' && !abRunning) { b.task = 'classification'; applyBlockEdit(); msg = t('fix.msg.setTask'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'removeBlock': {
      if (a.nodeId && findBlockById(a.nodeId) && runState !== 'running' && !abRunning) { removeBlock(a.nodeId); msg = t('fix.msg.removeBlock'); }
      else msg = t('fix.msg.fail');
      break;
    }
    case 'assignId': msg = assignFreshId(a.nodeId) ? t('fix.msg.assignId') : t('fix.msg.fail'); break;
    default: return;
  }
  const rep = document.createElement('div');
  rep.className = 'fix-report';
  rep.textContent = '✓ ' + msg;
  (hostEl && hostEl.isConnected ? hostEl : $('#diagnose-results')).append(rep);
}

/* ----------------------------- A/B comparison ----------------------------- */
const AB_PRESETS = {
  'shallow-vs-deep': {
    nameKey: 'ab.name.shallowVsDeep',
    a: { labelKey: 'ab.label.shallow', hidden: [{ type: 'linear', out: 4, bias: true }, { type: 'relu' }] },
    b: { labelKey: 'ab.label.deep', hidden: [{ type: 'linear', out: 8, bias: true }, { type: 'relu' }, { type: 'linear', out: 8, bias: true }, { type: 'relu' }] },
  },
  'relu-vs-none': {
    nameKey: 'ab.name.reluVsNone',
    a: { labelKey: 'ab.label.withRelu', hidden: [{ type: 'linear', out: 8, bias: true }, { type: 'relu' }, { type: 'linear', out: 8, bias: true }, { type: 'relu' }] },
    b: { labelKey: 'ab.label.noActivation', hidden: [{ type: 'linear', out: 8, bias: true }, { type: 'linear', out: 8, bias: true }] },
  },
};
function setAbStatus(text) { $('#ab-status').textContent = text; }
function drawABChart(series) {
  const canvas = $('#ab-chart');
  const latest = series.map(({ name, points }) => {
    const p = points.at(-1);
    return p ? t('chart.aria.abSeries', { name, epoch: p.x, loss: num(p.y) }) : t('chart.aria.abSeriesEmpty', { name });
  });
  canvas.setAttribute('aria-label', t('chart.aria.abPrefix') + latest.join('. '));
  drawChart(canvas, series, { ymin: 0 });
}
function clearABResult() {
  abResult = null;
  if (abDiverged) $('#diagnose-results').replaceChildren();
  abDiverged = null;
  $('#ab-final').textContent = '';
  $('#ab-table').replaceChildren();
  clearCanvas($('#ab-chart'));
  $('#ab-chart').setAttribute('aria-label', t('chart.aria.abNoEpochs'));
  $('#ab-result-panel').hidden = true;
  setAbStatus('');
}
async function runAB(key) {
  const preset = AB_PRESETS[key];
  if (!preset) return;
  if (abRunning) { setAbStatus(t('ab.status.alreadyRunning')); return; }
  if (runState === 'running') { setAbStatus(t('ab.status.stopCurrent')); return; }

  const opts = readTrainingOptions((error) => setAbStatus(error));
  if (!opts) return;

  // capture dataset / inputDim / output width at start
  const abDataset = dataset;
  const abDatasetId = datasetId;
  const inputDim = abDataset.inputDim;
  const out = outputOutDim();
  const gen = ++trainGen;

  if (abDiverged) $('#diagnose-results').replaceChildren();
  abDiverged = null;
  abRunning = true;
  clearPendingBlock();
  renderCanvas();
  renderProps();
  updateControls();

  $('#ab-result-panel').hidden = false;
  $('#ab-result-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  const series = [
    { name: t(preset.a.labelKey), color: COL.ink, points: [] },
    { name: t(preset.b.labelKey), color: COL.vermilion, points: [] },
  ];
  const runs = [{ labelKey: preset.a.labelKey, hist: [] }, { labelKey: preset.b.labelKey, hist: [] }];

  const runOne = (variant, i) => {
    const layers = variant.hidden.concat([{ type: 'linear', out, bias: true }]);
    const m = createModel(layers, inputDim);
    const { job, stop } = invokeTrain(m, abDataset, opts, (info) => {
      if (gen !== trainGen) return;
      runs[i].hist.push(info);
      series[i].points.push({ x: info.epoch, y: info.trainLoss });
      drawABChart(series);
      setAbStatus(t('ab.status.trainingEpoch', { label: t(variant.labelKey), epoch: info.epoch }));
    });
    stopFn = stop;
    return job;
  };

  try {
    for (const [i, variant] of [preset.a, preset.b].entries()) {
      setAbStatus(t('ab.status.training', { label: t(variant.labelKey) }));
      const result = await runOne(variant, i);
      if (gen !== trainGen) return; // dataset switch or stop invalidated this run
      if (result?.diverged) {
        clearABResult();
        abDiverged = divergenceFinding(t('ab.diverged.title', { label: t(variant.labelKey) }), result.reason, opts.lr);
        setAbStatus(abDiverged.title + ' — ' + abDiverged.detail);
        runDiagnose();
        return;
      }
    }
    abResult = { preset, runs, series, datasetId: abDatasetId };
    renderABResult();
    setAbStatus(t('ab.status.complete'));
  } catch (e) {
    if (gen === trainGen) setAbStatus(t('ab.status.failed', { msg: e.message }));
  } finally {
    if (gen === trainGen) {
      abRunning = false;
      stopFn = null;
      updateControls();
      renderProps();
    }
  }
}
function renderABResult() {
  if (!abResult) return;
  // keep series legends in the active language across a toggle
  if (abResult.series[0]) abResult.series[0].name = t(abResult.runs[0].labelKey);
  if (abResult.series[1]) abResult.series[1].name = t(abResult.runs[1].labelKey);
  drawABChart(abResult.series);
  const [A, B] = abResult.runs;
  const la = A.hist.at(-1);
  const lb = B.hist.at(-1);
  const tie = la && lb && la.valAcc === lb.valAcc;
  $('#ab-final').textContent = la && lb
    ? t('ab.final', { aLabel: t(A.labelKey), aAcc: pct(la.valAcc), bLabel: t(B.labelKey), bAcc: pct(lb.valAcc), tie: tie ? t('ab.tie') : '' })
    : t('ab.dash');

  const table = $('#ab-table');
  table.innerHTML = '';
  const tbl = document.createElement('table');
  tbl.innerHTML = '<thead><tr><th scope="col">' + escapeHtml(t('ab.th.network')) + '</th><th scope="col">' + escapeHtml(t('ab.th.trainAcc')) + '</th><th scope="col">' + escapeHtml(t('ab.th.valAcc')) + '</th><th scope="col">' + escapeHtml(t('ab.th.finalLoss')) + '</th></tr></thead>';
  const tbody = document.createElement('tbody');
  const winner = !la || !lb || tie ? null : (la.valAcc > lb.valAcc ? A : B);
  [A, B].forEach((r) => {
    const last = r.hist.at(-1);
    const isWin = winner === r;
    const tr = document.createElement('tr');
    tr.innerHTML =
      '<td' + (isWin ? ' class="win"' : '') + '>' + escapeHtml(t(r.labelKey)) + (isWin ? ' ★' : '') + '</td>' +
      '<td>' + (last ? pct(last.trainAcc) : '—') + '</td>' +
      '<td' + (isWin ? ' class="win"' : '') + '>' + (last ? pct(last.valAcc) : '—') + '</td>' +
      '<td>' + (last ? num(last.trainLoss) : '—') + '</td>';
    tbody.append(tr);
  });
  tbl.append(tbody);
  table.append(tbl);
}

/* ----------------------------- guided tutorial ----------------------------- */
const TUTORIAL = [
  { target: '#palette-input',  sentenceKey: 'tutorial.s0', run: () => addBlock('input') },
  { target: '#palette-linear', sentenceKey: 'tutorial.s1', run: () => addBlock('linear') },
  { target: '#palette-relu',   sentenceKey: 'tutorial.s2', run: () => addBlock('relu') },
  { target: '#palette-linear', sentenceKey: 'tutorial.s3', run: () => addBlock('linear', { out: 2 }) },
  { target: '#palette-output', sentenceKey: 'tutorial.s4', run: () => addBlock('output') },
  { target: '#train-btn',      sentenceKey: 'tutorial.s5', run: null },
];
function clearHighlights() { $$('.palette-item.highlight, .block.highlight, .btn.highlight').forEach((el) => el.classList.remove('highlight')); }
function startTutorial() {
  exitWizard();
  dropoutSkipped = false;
  exitTutorial();
  setDataset('xor');
  blocks = [];
  selectedId = null;
  refreshFromModel();
  renderProps();
  tutorialIndex = 0;
  $('#tutorial-banner').hidden = false;
  renderTutorialStep();
}
function renderTutorialStep() {
  const step = TUTORIAL[tutorialIndex];
  $('#tutorial-step').textContent = t('tutorial.step', { n: tutorialIndex + 1, total: TUTORIAL.length });
  $('#tutorial-text').textContent = t(step.sentenceKey);
  clearHighlights();
  const target = document.querySelector(step.target);
  if (target) {
    target.classList.add('highlight');
    if (target.classList.contains('palette-item')) target.scrollIntoView({ inline: 'center', block: 'nearest' });
  }
  const isLast = tutorialIndex === TUTORIAL.length - 1;
  $('#tutorial-next').textContent = isLast ? t('btn.trainNow') : t('btn.next');
  // Steps add their block exactly once; guarded palette clicks cannot duplicate.
  if (step.run) step.run();
}
function nextTutorial() {
  if (tutorialIndex < 0) return;
  if (abRunning || runState === 'running') { $('#tutorial-text').textContent = t('tutorial.stopFirst'); return; }
  if (tutorialIndex >= TUTORIAL.length - 1) {
    const errors = inference.errors;
    if (errors.length) {
      const code = coachCodeFor(errors[0]);
      const shortMsg = code ? t('coach.' + code + '.title', coachParams(errors[0])) : activeMsg(errors[0]);
      $('#tutorial-text').textContent = t('tutorial.fixFirst', { msg: shortMsg });
      return;
    }
    if (!readTrainingOptions((error) => { showError(error); $('#tutorial-text').textContent = error; })) return;
    exitTutorial();
    startOrResume();
    return;
  }
  tutorialIndex++;
  renderTutorialStep();
}
function exitTutorial() { tutorialIndex = -1; $('#tutorial-banner').hidden = true; clearHighlights(); }

/* ----------------------------- routing ----------------------------- */
function route() {
  const hash = location.hash || '#/playground';
  const isTour = hash.indexOf('#/tour') === 0;
  $('#view-playground').hidden = isTour;
  $('#view-tour').hidden = !isTour;
  $$('.nav-link').forEach((a) => {
    const href = a.getAttribute('href');
    a.classList.toggle('active', (isTour && href === '#/tour') || (!isTour && href === '#/playground'));
  });
  if (!isTour) requestAnimationFrame(() => { drawCharts(); drawDecision(); });
}

/* ----------------------------- language ----------------------------- */
/* Apply the dictionary to every static string in index.html. Elements
   carry data-i18n="key" (text) or data-i18n-aria="key" (aria-label). */
function applyStaticI18n() {
  $$('[data-i18n]').forEach((el) => { el.textContent = t(el.getAttribute('data-i18n')); });
  $$('[data-i18n-aria]').forEach((el) => { el.setAttribute('aria-label', t(el.getAttribute('data-i18n-aria'))); });
}
/* Fill every panel-help tooltip (and its button label) from the dictionary. */
function fillHelpTips() {
  $$('.help').forEach((wrap) => {
    const tip = wrap.querySelector('.help-tip');
    const btn = wrap.querySelector('.help-btn');
    if (tip) tip.textContent = t('help.' + wrap.dataset.help);
    if (btn) {
      const panelTitle = wrap.closest('.panel')?.querySelector('.panel-title');
      btn.setAttribute('aria-label', t('help.aria', { panel: panelTitle ? panelTitle.textContent : wrap.dataset.help }));
    }
  });
}
function closeAllHelp() {
  $$('.help').forEach((wrap) => {
    const tip = wrap.querySelector('.help-tip');
    const btn = wrap.querySelector('.help-btn');
    if (tip) tip.hidden = true;
    if (btn) btn.setAttribute('aria-expanded', 'false');
    delete wrap.dataset.pinned;
  });
}
/* Keep a tooltip inside the viewport: flip it left when the button sits in
   the right half of the window, and open it upward when the button sits
   near the bottom (the mobile palette strip). */
function flipHelpTip(wrap) {
  const tip = wrap.querySelector('.help-tip');
  const btn = wrap.querySelector('.help-btn');
  if (!tip || !btn) return;
  const rect = btn.getBoundingClientRect();
  tip.classList.toggle('flip', rect.left > window.innerWidth / 2);
  tip.classList.toggle('up', rect.bottom > window.innerHeight - 220);
}
function initHelp() {
  fillHelpTips();
  $$('.help').forEach((wrap) => {
    const btn = wrap.querySelector('.help-btn');
    const tip = wrap.querySelector('.help-tip');
    if (!btn || !tip) return;
    btn.addEventListener('mouseenter', () => {
      closeAllHelp();
      tip.hidden = false;
      btn.setAttribute('aria-expanded', 'true');
      flipHelpTip(wrap);
    });
    wrap.addEventListener('mouseleave', () => {
      if (wrap.dataset.pinned === 'true') return;
      tip.hidden = true;
      btn.setAttribute('aria-expanded', 'false');
    });
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const open = tip.hidden;
      closeAllHelp();
      if (open) {
        wrap.dataset.pinned = 'true';
        tip.hidden = false;
        btn.setAttribute('aria-expanded', 'true');
        flipHelpTip(wrap);
      }
    });
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.help')) closeAllHelp();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeAllHelp();
  });
}
/* Switch language and re-render every text in the app. */
function applyLanguage(lang) {
  setLang(lang);
  document.documentElement.lang = lang;
  document.title = t('doc.title');
  applyStaticI18n();
  fillHelpTips();
  const tourZh = $('#tour-zh');
  const tourEn = $('#tour-en');
  if (tourZh) tourZh.hidden = lang !== 'zh';
  if (tourEn) tourEn.hidden = lang !== 'en';
  buildPalette();
  if (pendingBlock) {
    const pressed = $('#palette-' + pendingBlock.type);
    if (pressed) pressed.setAttribute('aria-pressed', 'true');
  }
  buildPresets();
  renderDatasetSwitcher();
  updateDatasetMeta();
  renderTrainingRecommendations();
  runInference();
  renderProps();
  renderDecisionLegend();
  updateTrainingCoach();
  drawCharts();
  drawDecision();
  renderResultsExplainer($('#results-explainer-panel'), history, dataset);
  if (abResult) renderABResult();
  if (tutorialIndex >= 0) renderTutorialStep();
}

/* ----------------------------- wiring ----------------------------- */
function buildPalette() {
  const list = $('#palette-list');
  list.innerHTML = '';
  PALETTE.forEach((p) => {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = 'palette-item';
    el.setAttribute('aria-pressed', 'false');
    el.id = 'palette-' + p.type;
    el.draggable = true;
    const dot = document.createElement('span');
    dot.className = 'palette-dot ' + p.dot;
    const name = document.createElement('span');
    name.className = 'palette-name';
    name.textContent = blockName(p.type);
    const desc = document.createElement('span');
    desc.className = 'palette-desc';
    desc.textContent = blockDesc(p.type);
    el.append(dot, name, desc);
    el.addEventListener('click', () => {
      if (tutorialIndex >= 0 || runState === 'running' || abRunning) return;
      if (wizardView !== null) { addWizardBlock(p.type); return; }
      clearPendingBlock();
      const block = addBlock(p.type);
      if (block && p.type !== 'input' && p.type !== 'output') {
        pendingBlock = block;
        el.setAttribute('aria-pressed', 'true');
      }
      renderCanvas();
    });
    el.addEventListener('dragstart', (e) => {
      if (wizardView !== null && (runState === 'running' || abRunning || !canAddWizardBlock(p.type))) {
        e.preventDefault();
        return;
      }
      e.dataTransfer.setData('text/plain', p.type);
      e.dataTransfer.effectAllowed = 'copy';
    });
    list.append(el);
  });
}
function bindControls() {
  const dropZone = $('#canvas-scroll');
  dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('drop-zone-active'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drop-zone-active'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drop-zone-active');
    const type = e.dataTransfer.getData('text/plain');
    if (tutorialIndex >= 0 || !PALETTE.some((p) => p.type === type)) return;
    if (wizardView !== null) { addWizardBlock(type); return; }
    // position-aware drop: insert before the first block whose centre is right of the cursor
    const index = $$('#block-canvas .block').findIndex((block) => {
      const rect = block.getBoundingClientRect();
      return e.clientX < rect.left + rect.width / 2;
    });
    addBlockAt(type, index === -1 ? blocks.length : index);
  });

  const start = () => {
    if (tutorialIndex === TUTORIAL.length - 1) nextTutorial();
    else if (tutorialIndex < 0) startOrResume();
  };
  $('#clear-all-btn').addEventListener('click', clearAll);
  $('#wizard-btn').addEventListener('click', openWizard);
  $('#wizard-exit').addEventListener('click', () => { exitWizard(); $('#wizard-btn').focus(); });
  $('#wizard-prev').addEventListener('click', () => { setWizardView(wizardView - 1); renderWizard(); });
  const advanceWizard = () => {
    if (wizardView === wizardProgress.stepIndex && wizardProgress.skippable) {
      dropoutSkipped = true;
      syncWizard();
      renderValidation();
    } else {
      setWizardView(wizardView + 1);
    }
    renderWizard();
  };
  $('#wizard-next').addEventListener('click', advanceWizard);
  $('#wizard-skip').addEventListener('click', advanceWizard);
  $('#train-btn').addEventListener('click', start);
  $('#start-btn').addEventListener('click', start);
  ['#lr-input', '#epochs-input', '#batch-input', '#optimizer-select'].forEach((sel) => {
    $(sel).addEventListener('input', () => { trainError = ''; updateControls(); });
  });
  $('#pause-btn').addEventListener('click', () => pause());
  $('#stop-btn').addEventListener('click', () => stop());
  $('#delete-block-btn').addEventListener('click', () => { if (selectedId) removeBlock(selectedId); });
  $('#diagnose-btn').addEventListener('click', () => runDiagnose());
  $('#guide-btn').addEventListener('click', () => startTutorial());
  $('#tutorial-next').addEventListener('click', () => nextTutorial());
  $('#tutorial-exit').addEventListener('click', () => exitTutorial());

  $('#ab-toggle').addEventListener('click', () => {
    const p = $('#ab-panel');
    p.hidden = !p.hidden;
    $('#ab-toggle').setAttribute('aria-expanded', String(!p.hidden));
  });
  $$('.ab-preset').forEach((b) => {
    b.addEventListener('click', () => {
      abSelected = b.dataset.ab;
      $$('.ab-preset').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    });
  });
  $('#ab-run').addEventListener('click', () => runAB(abSelected));

  const toggleLang = () => applyLanguage(currentLang() === 'zh' ? 'en' : 'zh');
  const langToggle = $('#lang-toggle');
  if (langToggle) langToggle.addEventListener('click', toggleLang);
  const langToggleTour = $('#lang-toggle-tour');
  if (langToggleTour) langToggleTour.addEventListener('click', toggleLang);

  document.addEventListener('keydown', (e) => {
    if ((e.key === 'Delete' || e.key === 'Backspace') && selectedId) {
      const tag = (document.activeElement && document.activeElement.tagName) || '';
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      e.preventDefault();
      removeBlock(selectedId);
    }
  });

  window.addEventListener('hashchange', route);
  window.addEventListener('resize', () => { drawCharts(); drawDecision(); });
}

function init() {
  const firstAb = $$('.ab-preset')[0];
  if (firstAb) { firstAb.setAttribute('aria-pressed', 'true'); abSelected = firstAb.dataset.ab; }
  bindControls();
  initHelp();
  selectDataset('xor');
  applyLanguage(currentLang());
  route();
}

export { classSolid, PRESETS, renderResultsExplainer };

if (typeof document !== 'undefined' && $('#view-playground')) init();
