import { currentLang, setLang, t } from '../assets/js/i18n.js';
import { createModel, train, predict, decisionGrid } from '../assets/js/engine.js';
import { DATASETS, getDataset, listDatasets } from '../assets/js/datasets.js';
import { inferShapes, validateBlocks } from '../assets/js/shapes.js';
import { validateTrainingOptions } from '../assets/js/training-options.js';
import { diagnose } from '../assets/js/diagnose.js';
import { canAdvanceWizard, canSkipWizard, clearCanvasState, getRecommendations, getWizardState, notYetNudge } from '../assets/js/wizard.js';
import { classSolid, PRESETS, renderResultsExplainer } from '../assets/js/app.js';

const scenarioSizes = { xor: 250, moons: 250, tabular: 150 };

function assert(ok, detail = 'Assertion failed.') {
  if (!ok) throw new Error(detail);
}

function equal(a, b) {
  if (Object.is(a, b)) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a) !== Array.isArray(b) || a.length !== b.length) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length
    && keys.every((key) => Object.hasOwn(b, key) && equal(a[key], b[key]));
}

function close(value, target, tolerance = 1e-12) {
  assert(Math.abs(value - target) <= tolerance, `Expected ${target}, got ${value}.`);
}

async function rejects(action, pattern) {
  try {
    await action();
  } catch (error) {
    assert(pattern.test(error.message), `Unexpected error: ${error.message}`);
    return;
  }
  throw new Error(`Expected an error matching ${pattern}.`);
}

function predictionIsValid({ class: index, probs }, width) {
  assert(probs.length === width && probs.every((p) => Number.isFinite(p) && p >= 0),
    `Invalid probabilities: ${probs}`);
  close(probs.reduce((sum, value) => sum + value, 0), 1);
  assert(Number.isInteger(index) && probs[index] === Math.max(...probs), 'Class must maximize probability.');
}

function finiteRecord(entry) {
  return ['trainLoss', 'trainAcc', 'valLoss', 'valAcc'].every((key) => Number.isFinite(entry[key]));
}

function matchMessages(entries, substrings) {
  const messages = entries.map(({ msg }) => msg.toLowerCase());
  const expected = substrings.map((text) => text.toLowerCase());
  return expected.every((needle) => messages.some((message) => message.includes(needle)))
    && messages.every((message) => expected.some((needle) => message.includes(needle)));
}

function isDeepFrozen(value) {
  return !value || typeof value !== 'object'
    || (Object.isFrozen(value) && Object.values(value).every(isDeepFrozen));
}

async function verifyScenario(id, readFixture, check) {
  let expected;
  let snapshot;
  await check(`${id} fixtures load`, async () => {
    [snapshot, expected] = await Promise.all([
      readFixture(`${id}/dataset.json`), readFixture(`${id}/expected.json`),
    ]);
    assert(expected.dataset === id && expected.shapeCases.length === 21, 'Scenario metadata is invalid.');
  });
  if (!expected) return;

  const dataset = getDataset(id);
  await check(`${id} full dataset matches its fixture`, () => {
    assert(equal(dataset, snapshot), 'Dataset metadata, features, or labels differ.');
  });
  await check(`${id} split sizes and sample dimensions`, () => {
    const count = scenarioSizes[id];
    for (const [split, size] of [[dataset.train, count * 0.8], [dataset.val, count * 0.2]]) {
      assert(split.X.length === size && split.y.length === size, `Expected ${size} samples.`);
      assert(split.X.every((row) => row.length === dataset.inputDim && row.every(Number.isFinite)));
      assert(split.y.every((label) => Number.isInteger(label) && label >= 0 && label < dataset.numClasses));
    }
  });
  await check(`${id} splits have disjoint feature rows`, () => {
    const training = new Set(dataset.train.X.map((row) => JSON.stringify(row)));
    assert(dataset.val.X.every((row) => !training.has(JSON.stringify(row))));
  });
  await check(`${id} dataset copies are writable and independent`, () => {
    const copy = getDataset(id);
    copy.name = 'Edited';
    for (const split of [copy.train, copy.val]) {
      split.X[0][0] = 999;
      split.X.pop();
      split.y[0] = 999;
    }
    assert(copy.train.X[0][0] === 999 && copy.val.y[0] === 999);
    assert(equal(dataset, snapshot) && equal(getDataset(id), snapshot));
  });
  await check(`${id} stored rows and labels are deeply frozen`, () => {
    const stored = DATASETS[id];
    assert(Object.isFrozen(DATASETS) && isDeepFrozen(stored));
    assert(!Reflect.set(stored.val.X[0], 0, 999) && !Reflect.set(stored.train.y, 0, 999));
  });

  for (const { name, blocks, expectErrorSubstrings, expectWarningSubstrings } of expected.shapeCases) {
    await check(`${id} shapes — ${name}`, () => {
      const { shapes, errors, warnings } = inferShapes(blocks, expected.inputDim, expected.numClasses);
      const validation = validateBlocks(blocks, expected.inputDim, expected.numClasses);
      assert(validation.valid === (expectErrorSubstrings.length === 0), 'Unexpected validity.');
      assert(equal(validation.errors, errors) && equal(validation.warnings, warnings));
      assert(matchMessages(errors, expectErrorSubstrings), `Errors: ${JSON.stringify(errors)}`);
      assert(matchMessages(warnings, expectWarningSubstrings), `Warnings: ${JSON.stringify(warnings)}`);
      if (name === 'valid chain') {
        const [hidden] = expected.architecture;
        assert(equal([...shapes.values()], [expected.inputDim, hidden.out, hidden.out,
          expected.numClasses, expected.numClasses].map(String)));
      }
    });
  }

  let model;
  let run;
  const reports = [];
  await check(`${id} real training reaches the expected validation accuracy`, async () => {
    model = createModel(expected.architecture, expected.inputDim, { seed: expected.training.seed });
    run = await train(model, dataset, expected.training, (entry) => reports.push(entry));
    assert(run.stopped === false, run.reason ?? `Training stopped: ${run.stopped}`);
    const { expectedValAccMin: minimum, expectedValAccMax: maximum } = expected;
    assert(run.finalValAcc >= minimum && run.finalValAcc <= maximum,
      `Validation accuracy ${run.finalValAcc} outside [${minimum}, ${maximum}].`);
  });
  await check(`${id} epoch reports match finite history and loss falls`, () => {
    assert(run?.epochsRun === expected.training.epochs, 'Training did not finish every epoch.');
    assert(run.history.every((entry, i) => entry.epoch === i + 1 && finiteRecord(entry)));
    const final = run.history.at(-1);
    assert(final.trainLoss < run.history[0].trainLoss, 'Training loss did not fall.');
    assert(final.trainAcc === run.finalTrainAcc && final.valAcc === run.finalValAcc);
    assert(equal(reports, run.history), 'Callback entries differ from history.');
  });
  await check(`${id} predict returns probabilities and an argmax class`, () => {
    for (const row of dataset.val.X.slice(0, 6)) predictionIsValid(predict(model, row), dataset.numClasses);
  });
  await check(`${id} decision grid respects dataset dimensionality`, async () => {
    const bounds = { xMin: -1, xMax: 2, yMin: -1, yMax: 2 };
    if (!dataset.plot2d) {
      await rejects(() => decisionGrid(model, bounds), /2D/);
      return;
    }
    const grid = decisionGrid(model, bounds);
    assert(grid.length === 24 && grid.every((row) => row.length === 24
      && row.every((index) => Number.isInteger(index) && index >= 0 && index < dataset.numClasses)));
    assert(grid[0][0] === predict(model, [bounds.xMin, bounds.yMax]).class);
  });
  return { architecture: expected.architecture, records: run?.history };
}

async function verifyShapesAndData(check) {
  await check('Dataset listing contains only metadata for the three built-in datasets', () => {
    const metadata = listDatasets();
    assert(equal(metadata.map(({ id }) => id), Object.keys(scenarioSizes)));
    for (const entry of metadata) {
      const { train, val, ...expected } = getDataset(entry.id);
      assert(equal(entry, expected));
    }
  });
  await check('Dataset lookup rejects inherited and unknown keys', async () => {
    for (const id of ['toString', '__proto__', 'unknown']) {
      await rejects(() => getDataset(id), /Unknown dataset/);
    }
  });
  await check('Dataset equality detects changed labels and omitted metadata', () => {
    const baseline = getDataset('xor');
    const changed = getDataset('xor');
    changed.val.y[0] ^= 1;
    const { plot2d, ...incomplete } = getDataset('xor');
    assert(!equal(baseline, changed) && !equal(baseline, incomplete));
  });

  const input = { id: 'input', type: 'input', inputDim: 2 };
  const linear = { id: 'linear', type: 'linear', out: 2, bias: true };
  const relu = { id: 'relu', type: 'relu' };
  const output = { id: 'output', type: 'output', task: 'classification', numClasses: 2 };
  const chain = [input, linear, relu, output];
  const cases = [
    ['null block', [input, null, linear, relu, output], 'must be an object'],
    ['missing ID', [input, { type: 'linear', out: 2 }, relu, output], 'nonempty string ID'],
    ['numeric ID', [input, { ...linear, id: 5 }, relu, output], 'nonempty string ID'],
    ['blank ID', [input, { ...linear, id: '  ' }, relu, output], 'nonempty string ID'],
    ['duplicate ID', [input, { ...linear, id: input.id }, relu, output], 'Duplicate block ID'],
    ['misplaced input', [linear, input, relu, output], 'Input must be first'],
    ['misplaced output', [input, output, linear, relu], 'Output must be last'],
    ['missing output', [input, linear, relu], 'output block is required'],
    ['missing linear', [input, relu, output], 'linear layer is required'],
    ['wrong input width', [{ ...input, inputDim: 3 }, linear, relu, output], 'dataset input dimension'],
    ['multidimensional input', [{ ...input, inputDim: [2, 2] }, linear, relu, output], 'flattening'],
    ['invalid width', [input, { ...linear, out: 512.5 }, relu, output], 'integer from 1 to 512'],
    ['wrong final width', [input, { ...linear, out: 3 }, relu, output], 'Final layer outputs 3'],
    ['invalid bias', [input, { ...linear, bias: 'true' }, relu, output], 'bias must be boolean'],
    ['invalid task', [input, linear, relu, { ...output, task: 'ce' }], 'classification or regression'],
    ['invalid dropout', [input, linear, { id: 'dropout', type: 'dropout', rate: 1 }, relu, output], 'in [0, 1)'],
  ];
  for (const [label, blocks, message] of cases) {
    await check(`Shapes reject ${label} with a bilingual error`, () => {
      const result = validateBlocks(blocks, 2, 2);
      assert(!result.valid && result.errors.some(({ msg, msgZh }) => msg.includes(message) && /\p{Script=Han}/u.test(msgZh)));
    });
  }
  await check('Shape inference is pure and supports implicit input dimensions', () => {
    const implicit = [Object.freeze({ id: input.id, type: 'input' }), ...chain.slice(1).map(Object.freeze)];
    const guess = inferShapes(Object.freeze(implicit), 2, 2);
    assert(guess.errors.length === 0 && guess.warnings.length === 0);
    assert(equal([...guess.shapes], implicit.map(({ id }) => [id, '2'])));
  });
  await check('A high dropout rate warns while preserving validity and width', () => {
    const result = inferShapes([input, linear, { id: 'drop', type: 'dropout', rate: 0.55 }, relu, output], 2, 2);
    assert(result.errors.length === 0 && result.shapes.get('drop') === '2');
    assert(matchMessages(result.warnings, ['dropout rate is above 0.5']));
  });
  await check('Regression requires a one-feature final Linear', () => {
    const regression = { ...output, task: 'regression' };
    const correct = validateBlocks([input, { ...linear, out: 1 }, relu, regression], 2, 2);
    const wrong = validateBlocks([input, linear, relu, regression], 2, 2);
    assert(correct.valid && !wrong.valid && wrong.errors[0].msg.includes('needs 1'));
  });
  await check('A warning-only fixture fails when the chain has a width error', () => {
    const result = validateBlocks([input, { ...linear, out: 3 }, output], 2, 2);
    assert(!result.valid && matchMessages(result.warnings, ['no activation'])
      && !matchMessages(result.errors, []));
  });
}

function freshBlockId(blocks, type) {
  const ids = new Set(blocks.map((block) => block?.id));
  let id = type;
  for (let suffix = 1; ids.has(id); suffix++) id = `${type}-${suffix}`;
  return id;
}

function insertReadout(blocks, requiredWidth) {
  return addLinear(blocks, requiredWidth);
}

function addInput(blocks, inputDim) {
  const next = structuredClone(blocks);
  next.unshift({ id: freshBlockId(next, 'input'), type: 'input', inputDim });
  return next;
}

function addOutput(blocks, numClasses) {
  const next = structuredClone(blocks);
  next.push({ id: freshBlockId(next, 'output'), type: 'output', task: 'classification', numClasses });
  return next;
}

function addLinear(blocks, out) {
  const next = structuredClone(blocks);
  const outputIndex = next.findIndex((block) => block?.type === 'output');
  next.splice(outputIndex < 0 ? next.length : outputIndex, 0,
    { id: freshBlockId(next, 'linear'), type: 'linear', out, bias: true });
  return next;
}

function addActivation(blocks, afterId) {
  const next = structuredClone(blocks);
  const index = afterId === undefined
    ? next.findIndex((block) => block?.type === 'linear')
    : next.findIndex((block) => block?.id === afterId);
  if (index >= 0) next.splice(index + 1, 0, { id: freshBlockId(next, 'relu'), type: 'relu' });
  return next;
}

function moveInputFirst(blocks) {
  const next = structuredClone(blocks);
  const index = next.findIndex((block) => block?.type === 'input');
  if (index >= 0) next.unshift(next.splice(index, 1)[0]);
  return next;
}

function moveOutputLast(blocks) {
  const next = structuredClone(blocks);
  const index = next.findIndex((block) => block?.type === 'output');
  if (index >= 0) next.push(next.splice(index, 1)[0]);
  return next;
}

function setInputDim(blocks, inputDim) {
  const next = structuredClone(blocks);
  const input = next.find((block) => block?.type === 'input');
  if (input) input.inputDim = inputDim;
  return next;
}

function setBias(blocks, id) {
  const next = structuredClone(blocks);
  const linear = next.find((block) => block?.type === 'linear' && block.id === id);
  if (linear) linear.bias = true;
  return next;
}

// Round finite widths with Math.round and clamp to [1, 512]. Use 8 for non-finite widths.
function setLinearOut(blocks, id) {
  const next = structuredClone(blocks);
  const linear = next.find((block) => block?.type === 'linear' && block.id === id);
  if (linear) {
    const value = linear.out;
    linear.out = Number.isFinite(value) ? Math.min(512, Math.max(1, Math.round(value))) : 8;
  }
  return next;
}

// Use a numeric target as given. Otherwise clamp finite rates to [0, 0.9] and use 0.3 for non-finite rates.
function setDropoutRate(blocks, id, target) {
  const next = structuredClone(blocks);
  const dropout = next.find((block) => block?.type === 'dropout' && block.id === id);
  if (dropout) {
    const { rate } = dropout;
    dropout.rate = typeof target === 'number' ? target
      : Number.isFinite(rate) ? Math.min(0.9, Math.max(0, rate)) : 0.3;
  }
  return next;
}

function setOutputClasses(blocks, numClasses) {
  const next = structuredClone(blocks);
  const output = next.find((block) => block?.type === 'output');
  if (output) output.numClasses = numClasses;
  return next;
}

function setTask(blocks) {
  const next = structuredClone(blocks);
  const output = next.find((block) => block?.type === 'output');
  if (output) output.task = 'classification';
  return next;
}

function removeBlock(blocks, idOrIndex) {
  const next = structuredClone(blocks);
  let index = idOrIndex;
  if (typeof idOrIndex === 'string') {
    const first = next.findIndex((block) => block?.id === idOrIndex);
    const second = next.findIndex((block, position) => position > first && block?.id === idOrIndex);
    index = second < 0 ? first : second;
  }
  if (Number.isInteger(index) && index >= 0) next.splice(index, 1);
  return next;
}

function assignId(blocks, index) {
  const next = structuredClone(blocks);
  next[index].id = freshBlockId(next, 'block');
  return next;
}

async function verifyCoachFixes(check) {
  const inputDim = 2;
  const numClasses = 2;
  const input = { id: 'input', type: 'input', inputDim };
  const hidden = { id: 'hidden', type: 'linear', out: 8, bias: true };
  const linear4 = { id: 'middle', type: 'linear', out: 4, bias: true };
  const readout = { id: 'readout', type: 'linear', out: numClasses, bias: true };
  const relu = { id: 'relu', type: 'relu' };
  const sigmoid = { id: 'sigmoid', type: 'sigmoid' };
  const dropout = { id: 'dropout', type: 'dropout', rate: 0.55 };
  const output = { id: 'output', type: 'output', task: 'classification', numClasses };
  const conv = { id: 'conv', type: 'conv' };
  const warningCodes = new Set(['no-activation', 'consecutive-linears', 'dropout-high']);
  const cases = [
    ['missing-input', [hidden, relu, readout, output], (blocks) => addInput(blocks, inputDim)],
    ['missing-output', [input, hidden, relu, readout], (blocks) => addOutput(blocks, numClasses)],
    ['missing-linear', [input, relu, output], (blocks) => addLinear(blocks, numClasses)],
    ['no-activation', [input, hidden, readout, output], (blocks) => addActivation(blocks)],
    ['consecutive-linears', [input, hidden, linear4, relu, readout, output],
      (blocks, issue) => addActivation(blocks, issue.previousId)],
    ['dropout-high', [input, hidden, dropout, relu, readout, output],
      (blocks, issue) => setDropoutRate(blocks, issue.nodeId, 0.5),
      (fixed) => assert(fixed[2].rate === 0.5, 'Dropout should use the requested rate.')],
    ['duplicate-id', [input, hidden, { ...relu, id: hidden.id }, readout, output],
      (blocks, issue) => removeBlock(blocks, issue.duplicateId),
      (fixed) => assert(equal(fixed, [input, hidden, readout, output]), 'The second occurrence should be removed.')],
    ['input-not-first', [readout, input, relu, output], moveInputFirst],
    ['input-dim-mismatch', [{ ...input, inputDim: 3 }, readout, relu, output],
      (blocks, issue) => setInputDim(blocks, issue.expected)],
    ['input-dim-invalid', [{ ...input, inputDim: 0 }, readout, relu, output],
      (blocks) => setInputDim(blocks, inputDim)],
    ['linear-bias-invalid', [input, { ...readout, bias: 'yes' }, relu, output],
      (blocks, issue) => setBias(blocks, issue.nodeId)],
    // Use the hidden linear so the single fix suffices. Clamping a readout linear to 512
    // would still leave a final-width-mismatch, which the coach would address with a second fix.
    ['linear-out-range', [input, { ...hidden, out: 600 }, relu, readout, output],
      (blocks, issue) => setLinearOut(blocks, issue.nodeId),
      (fixed) => assert(fixed[1].out === 512, 'Hidden width should be clamped to 512.')],
    ['dropout-rate-range', [input, readout, { ...dropout, rate: 1.5 }, relu, output],
      (blocks, issue) => setDropoutRate(blocks, issue.nodeId),
      (fixed) => assert(fixed[2].rate === 0.9, 'Dropout should be clamped to 0.9.')],
    ['output-not-last', [input, output, readout, relu], moveOutputLast],
    ['output-task-invalid', [input, readout, relu, { ...output, task: 'ce' }], setTask],
    ['output-classes-mismatch', [input, readout, relu, { ...output, numClasses: 3 }],
      (blocks, issue) => setOutputClasses(blocks, issue.expected)],
    ['unknown-block', [input, readout, conv, relu, output], (blocks, issue) => removeBlock(blocks, issue.nodeId)],
    ['final-width-mismatch', [input, { ...hidden, id: 'linear' }, sigmoid, output],
      (blocks, issue) => insertReadout(blocks, issue.requiredWidth)],
    ['block-not-object', [input, null, readout, relu, output], (blocks, issue) => removeBlock(blocks, issue.index)],
    ['missing-id', [input, { type: 'linear', out: numClasses, bias: true }, relu, output],
      (blocks, issue) => assignId(blocks, issue.index)],
  ];

  for (const [code, blocks, applyFix, verifyFixed] of cases) {
    await check(`Coach fix clears ${code}`, () => {
      const before = validateBlocks(blocks, inputDim, numClasses);
      const isWarning = warningCodes.has(code);
      const issue = (isWarning ? before.warnings : before.errors).find((entry) => entry.code === code);
      assert(issue, `Expected ${code} before the fix.`);

      const saved = structuredClone(blocks);
      const fixed = applyFix(blocks, issue);
      assert(equal(blocks, saved), 'The fix mutated the input chain.');
      const after = validateBlocks(fixed, inputDim, numClasses);
      assert(after.valid && after.errors.length === 0, `The fix left errors ${JSON.stringify(after.errors)}.`);
      if (isWarning) assert(after.warnings.length === 0, `The fix left warnings ${JSON.stringify(after.warnings)}.`);
      verifyFixed?.(fixed);
    });
  }

  await check('Coach has no auto-fix for multidim-input', () => {
    const blocks = [{ ...input, inputDim: [2, 2] }, readout, relu, output];
    const { errors } = validateBlocks(blocks, inputDim, numClasses);
    assert(errors.some(({ code }) => code === 'multidim-input'));
  });
}

async function verifyTrainingOptions(check) {
  const validOptions = { lr: 0.05, epochs: 60, batchSize: 32, optimizer: 'adam' };
  const cases = [
    ['lr', [0, -1, 11, NaN, Infinity], 'bad-lr', 0.1],
    ['epochs', [0, 1.5, NaN], 'bad-epochs', 60],
    ['batchSize', [0, 2.5], 'bad-batch-size', 16],
  ];
  for (const [field, invalidValues, code, fixValue] of cases) {
    for (const value of invalidValues) {
      await check(`Training options reject ${field} ${value}`, () => {
        const result = validateTrainingOptions({ ...validOptions, [field]: value });
        assert(result?.code === code, `Expected ${code}, got ${result?.code}.`);
        assert(equal(result.fix, { field, value: fixValue }), 'Unexpected training fix.');
        assert([result.msg, result.msgZh].every((message) => typeof message === 'string' && message.trim().length > 0),
          'Expected nonempty messages in English and Chinese.');
      });
    }
  }
  await check('Training options accept valid values', () => {
    assert(validateTrainingOptions(validOptions) === null);
  });
  await check('Training options report bad-lr first when all fields fail', () => {
    assert(validateTrainingOptions({ lr: NaN, epochs: 0, batchSize: 0 })?.code === 'bad-lr');
  });
  await check('Training options ignore the optimizer', () => {
    assert(validateTrainingOptions({ ...validOptions, optimizer: 'bogus' }) === null);
  });
}

const binary = { numClasses: 2 };
const nonlinearModel = { layers: [{ type: 'linear' }, { type: 'tanh' }, { type: 'linear' }] };
const linearModel = { layers: [{ type: 'linear' }, { type: 'linear' }] };
const constant = (count, value) => Array(count).fill(value);

function history(losses, trainAccuracy = 0.55, validationAccuracy = trainAccuracy) {
  return losses.map((loss, i) => ({
    epoch: i + 1, trainLoss: loss, valLoss: loss,
    trainAcc: Array.isArray(trainAccuracy) ? trainAccuracy[i] : trainAccuracy,
    valAcc: Array.isArray(validationAccuracy) ? validationAccuracy[i] : validationAccuracy,
  }));
}

async function verifyDiagnoser(check) {
  const stall = history(constant(10, 0.69), 0.55);
  const oscillating = history(Array.from({ length: 10 }, (_, i) => i % 2 === 0 ? 0.4 : 1.2));
  const cases = [
    ['early NaN', history([NaN]), 'diverged', true],
    ['recovery after a spike', history([0.5, 150, 1, 0.12], 0.96, 0.94), 'diverged', false],
    ['tiny absolute loss after a jump', history([1e-6, 1e-4, 1e-5, 0.001], 0.98), 'diverged', false],
    ['runaway loss', history([0.5, 2, 20, 200], 0.49), 'diverged', true],
    ['two-epoch runaway', history([0.5, 200], 0.49), 'diverged', true],
    ['rising loss', history(Array.from({ length: 10 }, (_, i) => 0.52 + i * 0.002)), 'flat-loss', false],
    ['stall after early progress', history([2.4, 1.9, 0.9, ...constant(10, 0.4)]), 'flat-loss', true],
    ['early stall followed by improvement', history([...constant(18, 0.4), 0.36, 0.31, 0.25,
      0.2, 0.15, 0.11, 0.09, 0.04, 0.03, 0.02]), 'flat-loss', false],
    ['loss improving toward 0.69', history([1.2, 1.1, 1, 0.95, 0.87, 0.84, 0.81, 0.78, 0.73, 0.69]), 'stuck-majority', false],
    ['loss steadily improving within the near-0.69 band', history(Array.from({ length: 10 }, (_, i) => (
      0.7 - i * 0.0005
    ))), 'stuck-majority', false],
    ['accuracy improving near 0.69', history(constant(10, 0.69),
      [...constant(5, 0.49), ...constant(5, 0.59)]), 'stuck-majority', false],
    ['sustained binary CE stall', stall, 'stuck-majority', true],
    ['binary MSE stall', stall, 'stuck-majority', false, { loss: 'mse' }],
    ['three-class CE stall', stall, 'stuck-majority', false, {}, { numClasses: 3 }],
    ['one-epoch validation dip', history(constant(15, 0.5), 0.94,
      [...constant(14, 0.94), 0.05]), 'overfit', false],
    ['exact 15-point gap for five epochs', history(constant(5, 0.5), 0.9, 0.75), 'overfit', true],
    ['large gap after train accuracy recovered', history(constant(6, 0.5),
      [0.89, 0.89, 0.96, 0.96, 0.96, 0.96], 0.6), 'overfit', false],
    ['19-point validation accuracy drop', history(constant(15, 0.5), 0.85,
      [...constant(10, 0.99), ...constant(5, 0.8)]), 'plateau', false],
    ['steady 100% validation accuracy', history(constant(15, 0.5), 1), 'plateau', false],
    ['steady 99% validation accuracy', history(constant(15, 0.5), 0.99), 'plateau', false],
    ['steady 60% validation accuracy', history(constant(15, 0.5), 0.6), 'plateau', true],
    ['steady validation accuracy for fifteen epochs', history(constant(15, 0.5), 0.76, 0.74), 'plateau', true],
    ['stable accuracy with only fourteen epochs', history(constant(14, 0.5), 0.8), 'plateau', false],
    ['accuracy moves beyond the plateau range', history(constant(15, 0.5), 0.8,
      Array.from({ length: 15 }, (_, i) => i % 2 ? 0.78 : 0.81)), 'plateau', false],
    ['small wiggles on a steep loss decline', history([1, 0.81, 0.811, 0.62, 0.621, 0.44, 0.441, 0.2, 0.201, 0.1]), 'oscillating', false],
    ['repeated large swings', oscillating, 'oscillating', true],
  ];

  for (const [label, entries, code, expected, options, data = binary] of cases) {
    await check(`Diagnosis of ${label}`, () => {
      const diagnoses = diagnose(entries, nonlinearModel, data, options);
      const codes = diagnoses.map((item) => item.code);
      assert(codes.includes(code) === expected, `Got ${codes.join(', ') || 'no diagnoses'}.`);
      assert(diagnoses.length <= 3);
      assert(diagnoses.filter(({ fix }) => fix?.apply.action === 'setLr').length <= 1);
    });
  }
  await check('Divergence leads structural diagnosis and uses the actual run learning rate', () => {
    const diagnoses = diagnose(history([Infinity]), linearModel, binary, { lr: 0.34 });
    assert(equal(diagnoses.map(({ code }) => code), ['diverged', 'no-nonlinearity']));
    assert(diagnoses[0].fix.apply.action === 'setLr');
    close(diagnoses[0].fix.apply.value, 0.034);
    assert(equal(diagnoses[1].fix.apply, { action: 'addActivation' }));
  });
  await check('Empty history still reports a missing activation', () => {
    assert(equal(diagnose([], linearModel, binary).map(({ code }) => code), ['no-nonlinearity']));
    assert(diagnose([], nonlinearModel, binary).length === 0);
  });
  await check('Missing model or dataset limits diagnoses to divergence and structure', () => {
    assert(diagnose(stall, null, binary).length === 0);
    assert(diagnose(stall, nonlinearModel, null).length === 0);
    assert(equal(diagnose(stall, linearModel, null).map(({ code }) => code), ['no-nonlinearity']));
    const invalidVal = [{ ...history([0.2])[0], valLoss: NaN }];
    const result = diagnose(invalidVal, null, null);
    assert(result[0].code === 'diverged');
    assert(equal(result[0].fix.apply, { action: 'setLr', value: 0.005 }));
  });
  await check('Flat-loss fix multiplies the run learning rate by five', () => {
    const diagnoses = diagnose(stall, nonlinearModel, binary, { loss: 'mse', lr: 0.02 });
    assert(equal(diagnoses.map(({ code, fix }) => [code, fix.apply]),
      [['flat-loss', { action: 'setLr', value: 0.1 }]]));
  });
  await check('Oscillation fix uses the actual run learning rate', () => {
    const result = diagnose(oscillating, nonlinearModel, binary, { lr: 0.07 });
    assert(result[0].code === 'oscillating' && result[0].fix.apply.action === 'setLr');
    close(result[0].fix.apply.value, 0.007);
  });
  await check('Overfit and plateau emit their executable actions in priority order', () => {
    const diagnoses = diagnose(history(constant(15, 0.4), 0.98, 0.7), nonlinearModel, binary);
    assert(equal(diagnoses.map(({ code, fix }) => [code, fix.apply]), [
      ['overfit', { action: 'insertDropout', rate: 0.3 }],
      ['plateau', { action: 'stop' }],
    ]));
  });
}

function pair(X, y, valX = X, valY = y) {
  return { train: { X, y }, val: { X: valX, y: valY } };
}

function scalarModel(bias = true) {
  const model = createModel([{ type: 'linear', out: 1, bias }], 1);
  model.params[0].W[0][0] = 0;
  return model;
}

function parameterBytes(model) {
  const numbers = model.params.flatMap(({ W, b, mW, mb, vW, vb, step }) => (
    [...W.flat(), ...b, ...mW.flat(), ...mb, ...vW.flat(), ...vb, step]
  ));
  return new Uint8Array(Float64Array.from(numbers).buffer);
}

function completed(run, epochs) {
  assert(run.stopped === false, run.reason ?? `Training stopped: ${run.stopped}`);
  assert(run.epochsRun === epochs && run.history.length === epochs && run.history.every(finiteRecord));
}

function terminalDivergence(run, epoch) {
  assert(run.stopped === 'diverged' && run.diverged && run.reason, 'Expected divergence with a reason.');
  assert(run.epochsRun === epoch && run.history.length === epoch);
  assert(run.history.slice(0, -1).every(finiteRecord), 'Earlier epoch metrics changed.');
  const terminal = run.history.at(-1);
  assert(terminal.epoch === epoch && Number.isNaN(terminal.trainLoss) && Number.isNaN(terminal.valLoss));
}

async function verifyGradients(check) {
  const architecture = [
    { type: 'linear', out: 3, bias: true }, { type: 'tanh' }, { type: 'linear', out: 2, bias: true },
  ];
  const X = [[0.23, -0.53], [0.77, 0.18], [-0.27, 0.41]];
  const lr = 0.01;
  const step = 1e-5;

  for (const loss of ['ce', 'mse']) {
    await check(`${loss.toUpperCase()} gradients agree with finite differences on every weight and bias`, async () => {
      const model = createModel(architecture, 2, { seed: 77 });
      const labels = loss === 'ce' ? [0, 1, 1] : [[-0.1, 0.7], [0.9, 0.1], [0, 0.25]];
      const lossOf = () => {
        let sum = 0;
        for (const [i, input] of X.entries()) {
          const [hidden, output] = model.params;
          const affine = (param, values) => param.W.map((row, j) => (
            param.b[j] + row.reduce((total, weight, k) => total + weight * values[k], 0)
          ));
          const logits = affine(output, affine(hidden, input).map(Math.tanh));
          if (loss === 'ce') {
            sum += Math.log(Math.exp(logits[0]) + Math.exp(logits[1])) - logits[labels[i]];
          } else {
            sum += ((logits[0] - labels[i][0]) ** 2 + (logits[1] - labels[i][1]) ** 2) / 2;
          }
        }
        return sum / X.length;
      };

      const estimate = (row, i) => {
        const initial = row[i];
        row[i] = initial + step;
        const upper = lossOf();
        row[i] = initial - step;
        const lower = lossOf();
        row[i] = initial;
        return { initial, slope: (upper - lower) / (2 * step) };
      };
      const estimates = model.params.map(({ W, b }) => [...W, b].map((row) => row.map((_, i) => estimate(row, i))));
      const run = await train(model, pair(X, labels), { epochs: 1, batchSize: X.length, lr, loss, optimizer: 'sgd', clip: 100 });
      completed(run, 1);
      close(run.history[0].trainLoss, lossOf());
      for (const [layer, { W, b }] of model.params.entries()) {
        for (const [row, values] of [...W, b].entries()) {
          for (const [col, value] of values.entries()) {
            const { initial, slope } = estimates[layer][row][col];
            close((initial - value) / lr, slope, 1e-8);
          }
        }
      }
    });
  }
}

async function verifyEngine(check) {
  const one = pair([[1]], [1]);
  const sgd = { epochs: 1, optimizer: 'sgd', loss: 'mse', lr: 0.01 };
  await check('He initialization is deterministic and models own their layers and parameters', () => {
    const layers = [{ type: 'linear', out: 3 }];
    const a = createModel(layers, 4);
    const b = createModel(layers, 4, { seed: 1234 });
    const c = createModel(layers, 4, { seed: 1235 });
    assert(equal(parameterBytes(a), parameterBytes(b)) && !equal(parameterBytes(a), parameterBytes(c)));
    a.params[0].W[0][0] = 999;
    layers[0].out = 1;
    assert(b.params[0].W[0][0] !== 999 && a.layers[0].out === 3 && b.outputDim === 3);
  });
  await check('Default training completes 50 epochs', async () => {
    const model = createModel([{ type: 'linear', out: 2 }], 1);
    const run = await train(model, pair([[0], [1]], [0, 1]));
    completed(run, 50);
    assert(model.params[0].step === 50 && run.history.at(-1).trainLoss < run.history[0].trainLoss);
  });
  await check('Adam updates weights, bias, and corrected moments across two steps', async () => {
    const model = scalarModel();
    const run = await train(model, one, { epochs: 2, loss: 'mse', lr: 0.01 });
    completed(run, 2);
    const firstGradient = -2;
    const firstWeight = 0.02 / (2 + 1e-8);
    const nextGradient = 2 * (firstWeight + firstWeight - 1);
    const m = 0.09 * firstGradient + 0.1 * nextGradient;
    const v = 0.000999 * firstGradient ** 2 + 0.001 * nextGradient ** 2;
    const nextWeight = firstWeight - 0.01 * (m / 0.19) / (Math.sqrt(v / 0.001999) + 1e-8);
    const { W, b, mW, mb, vW, vb, step } = model.params[0];
    assert(step === 2);
    for (const value of [W[0][0], b[0]]) close(value, nextWeight);
    for (const value of [mW[0][0], mb[0]]) close(value, m);
    for (const value of [vW[0][0], vb[0]]) close(value, v);
  });
  for (const optimizer of ['adam', 'sgd']) {
    await check(`Disabled bias and its moments stay untouched with ${optimizer}`, async () => {
      const model = scalarModel(false);
      const param = model.params[0];
      [param.b[0], param.mb[0], param.vb[0]] = [33, -0.2, 0.81];
      const run = await train(model, one, { ...sgd, optimizer });
      completed(run, 1);
      assert(equal([param.b[0], param.mb[0], param.vb[0]], [33, -0.2, 0.81]));
      close(param.W[0][0], optimizer === 'adam' ? 0.02 / (2 + 1e-8) : 0.02);
      assert(run.history[0].trainLoss < 1);
    });
  }

  await check('Dropout is deterministic and inactive in predict and epoch evaluation', async () => {
    const model = createModel([{ type: 'dropout', rate: 0.5 }, { type: 'linear', out: 1, bias: false }], 2);
    model.params[0].W[0] = [1, 1];
    let calls = 0;
    model.random = () => ++calls === 1 ? 0.1 : 0.9;
    const sample = [1, 2];
    const first = predict(model, sample);
    assert(equal(first, predict(model, sample)) && calls === 0);
    close(first.probs[1], 1 / (1 + Math.exp(-3)));

    const run = await train(model, pair([sample], [1]), { ...sgd, clip: 100 });
    completed(run, 1);
    assert(calls === 2, `Expected two dropout draws, got ${calls}.`);
    close(model.params[0].W[0][0], 1);
    close(model.params[0].W[0][1], 0.76);
    close(run.history[0].trainLoss, (1 + 2 * 0.76 - 1) ** 2);
  });
  await check('Seeded training with dropout is reproducible', async () => {
    const layers = [{ type: 'dropout', rate: 0.25 }, { type: 'linear', out: 1 }];
    const a = createModel(layers, 1);
    const b = createModel(layers, 1);
    const inputs = pair([[1], [2], [-1]], [2, 3, 0]);
    const options = { ...sgd, epochs: 3, batchSize: 1, seed: 20 };
    const runs = await Promise.all([train(a, inputs, options), train(b, inputs, options)]);
    assert(equal(runs[0], runs[1]) && equal(parameterBytes(a), parameterBytes(b)));
  });

  await check('Default global gradient clipping uses a norm limit of five', async () => {
    const model = scalarModel();
    const run = await train(model, pair([[10]], [1]), sgd);
    completed(run, 1);
    const { W, b } = model.params[0];
    close(Math.hypot(W[0][0], b[0]), 5 * sgd.lr);
    close(W[0][0], 10 * b[0]);
  });
  await check('A full SGD batch uses the mean including bias gradients', async () => {
    const model = scalarModel();
    completed(await train(model, pair([[1], [3]], [1, 1]), { ...sgd, batchSize: 2, clip: 100 }), 1);
    close(model.params[0].W[0][0], 0.04);
    close(model.params[0].b[0], 0.02);
  });
  await check('A finite mean remains trainable when the batch gradient sum would overflow', async () => {
    const model = scalarModel(false);
    const data = pair(constant(3, [4e307]), constant(3, 1));
    completed(await train(model, data, { ...sgd, batchSize: 3, clip: 1e-307 }), 1);
    close(model.params[0].W[0][0] / 1e-309, 1, 1e-10);
  });
  await check('Global clipping works even when the unscaled norm exceeds the finite number range', async () => {
    const model = createModel([{ type: 'linear', out: 1, bias: false }], 2);
    model.params[0].W[0] = [0, 0];
    const data = pair([[8e307, 8e307]], [1]);
    completed(await train(model, data, { ...sgd, clip: 1e-307 }), 1);
    for (const value of model.params[0].W[0]) close(value / 1e-309, Math.SQRT1_2, 1e-10);
  });

  await check('SGD rejects an overflowing update with byte-identical parameters and a single terminal marker', async () => {
    const model = scalarModel();
    model.params[0].mb[0] = -0;
    const saved = parameterBytes(model);
    const data = pair([[10]], [1]);
    const run = await train(model, data, { ...sgd, lr: Number.MAX_VALUE });
    terminalDivergence(run, 1);
    assert(equal(parameterBytes(model), saved), 'The rejected batch changed parameter bytes.');
    assert(diagnose(run.history, model, binary)[0].code === 'diverged');
  });
  await check('Adam rejects non-finite second moments without committing any layer and supports a clean retry', async () => {
    const setup = () => {
      const model = createModel([{ type: 'linear', out: 2 }, { type: 'linear', out: 2 }], 1);
      const [hidden, output] = model.params;
      hidden.W = [[1], [1e200]];
      hidden.mW[0][0] = 0.3;
      hidden.vW[0][0] = 0.25;
      hidden.step = 4;
      output.W = [[0, 0], [0, 0]];
      return model;
    };
    const model = setup();
    const saved = parameterBytes(model);
    const data = pair([[1]], [0]);
    const options = { epochs: 1, optimizer: 'adam', lr: 0.05 };
    const run = await train(model, data, { ...options, clip: Number.MAX_VALUE });
    terminalDivergence(run, 1);
    assert(/Adam.*moment/.test(run.reason), run.reason);
    assert(equal(parameterBytes(model), saved), 'The rejected batch changed parameter bytes.');

    const clean = setup();
    const retry = await train(model, data, options);
    const comparison = await train(clean, data, options);
    completed(retry, 1);
    assert(equal(retry, comparison) && equal(parameterBytes(model), parameterBytes(clean)));
  });
  await check('SGD retry after divergence agrees with a fresh model', async () => {
    const model = scalarModel();
    const data = pair([[10]], [1]);
    terminalDivergence(await train(model, data, { ...sgd, lr: Number.MAX_VALUE }), 1);
    const fresh = scalarModel();
    const valid = await train(model, data, sgd);
    const baseline = await train(fresh, data, sgd);
    completed(valid, 1);
    assert(equal(valid, baseline) && equal(parameterBytes(fresh), parameterBytes(model)));
  });
  await check('Training rejects hidden overflow before a saturating activation can mask it', async () => {
    const model = createModel([{ type: 'linear', out: 1 }, { type: 'sigmoid' }], 1);
    model.params[0].W[0][0] = 2;
    const saved = parameterBytes(model);
    const run = await train(model, pair([[Number.MAX_VALUE]], [1]), { ...sgd, epochs: 3 });
    terminalDivergence(run, 1);
    assert(/activation/.test(run.reason) && equal(parameterBytes(model), saved));
  });
  await check('Validation overflow also produces a terminal NaN entry', async () => {
    const model = scalarModel(false);
    model.params[0].W[0][0] = 2;
    const data = pair([[0]], [0], [[Number.MAX_VALUE]], [0]);
    const run = await train(model, data, sgd);
    terminalDivergence(run, 1);
  });
  await check('Divergence after a completed epoch preserves the previous metrics', async () => {
    const data = pair([[1]], [1]);
    const entries = [];
    const model = scalarModel(false);
    model.params[0].W[0][0] = 2;
    const run = await train(model, data, { ...sgd, epochs: 3 }, (entry) => {
      entries.push(entry);
      data.train.X[0][0] = Number.MAX_VALUE;
    });
    terminalDivergence(run, 2);
    assert(entries.length === 1 && equal(run.history[0], entries[0]));
  });

  for (const loss of ['ce', 'mse']) {
    for (const split of ['train', 'val']) {
      await check(`${loss.toUpperCase()} rejects a NaN ${split} label before updating`, async () => {
        const model = createModel([{ type: 'linear', out: 2 }], 1);
        const saved = parameterBytes(model);
        const data = pair([[1]], [0], [[1]], [0]);
        data[split].y[0] = NaN;
        await rejects(() => train(model, data, { epochs: 1, loss }), new RegExp(`${split}.*label`));
        assert(equal(parameterBytes(model), saved));
      });
    }
  }
  await check('MSE rejects non-finite vector targets in validation', async () => {
    const model = createModel([{ type: 'linear', out: 2 }], 1);
    await rejects(() => train(model, pair([[0]], [[0, 1]], [[0]], [[Infinity, 1]]), sgd), /val.*label/);
  });
  await check('MSE accepts finite non-integer scalar regression targets', async () => {
    completed(await train(scalarModel(), pair([[1]], [0.42]), sgd), 1);
  });

  await check('Predict rejects NaN, infinity, and wrong input widths', async () => {
    const model = scalarModel();
    for (const bad of [NaN, Infinity, -Infinity]) await rejects(() => predict(model, [bad]), /finite/);
    await rejects(() => predict(model, [0, 0]), /length 1/);
  });
  await check('Predict rejects overflowing logits and hidden activations', async () => {
    for (const layers of [[{ type: 'linear', out: 1 }], [{ type: 'linear', out: 1 }, { type: 'tanh' }]]) {
      const model = createModel(layers, 1);
      model.params[0].W[0][0] = 2;
      await rejects(() => predict(model, [Number.MAX_VALUE]), /non-finite activations or logits/);
    }
  });
  await check('Predict normalizes extreme finite logits without overflow', () => {
    const model = createModel([{ type: 'linear', out: 2 }], 1);
    model.params[0].W = [[1], [-1]];
    const result = predict(model, [Number.MAX_VALUE]);
    predictionIsValid(result, 2);
    assert(equal(result, { class: 0, probs: [1, 0] }));
  });
  await check('Single-output prediction uses finite binary probabilities', () => {
    const model = scalarModel(false);
    model.params[0].W[0][0] = 1;
    const positive = predict(model, [50]);
    const negative = predict(model, [-50]);
    predictionIsValid(positive, 2);
    predictionIsValid(negative, 2);
    assert(positive.class === 1 && negative.class === 0);
  });
  await check('Decision grids place yMax first and use the center for a single cell', () => {
    const model = createModel([{ type: 'linear', out: 2 }], 2);
    model.params[0].W = [[0, 0], [0, 1]];
    const bounds = { xMin: -1, xMax: 1, yMin: -2, yMax: 3 };
    assert(equal(decisionGrid(model, bounds, 2), [[1, 1], [0, 0]]));
    assert(equal(decisionGrid(model, bounds, 1), [[1]]));
  });
  await check('Decision grids reject incorrect bound keys, non-finite bounds, and invalid sizes', async () => {
    const model = createModel([{ type: 'linear', out: 2 }], 2);
    const bounds = { xMin: -1, xMax: 2, yMin: -2, yMax: 2 };
    await rejects(() => decisionGrid(model, { x_min: -1, x_max: 1, y_min: 0, y_max: 1 }), /xMin/);
    await rejects(() => decisionGrid(model, { ...bounds, yMax: Infinity }), /finite/);
    await rejects(() => decisionGrid(model, bounds, 0), /positive integer/);
  });

  for (const handle of ['model', 'promise']) {
    await check(`${handle}.stop() keeps completed epochs and permits a fresh run`, async () => {
      const model = scalarModel();
      const run = train(model, one, { ...sgd, epochs: 4 }, ({ epoch }) => {
        if (epoch === 2) (handle === 'model' ? model : run).stop();
      });
      const result = await run;
      assert(result.stopped === 'user' && model.stopRequested && result.epochsRun === 2);
      assert(result.history.length === 2 && result.history.every(finiteRecord));
      assert(result.finalTrainAcc === result.history[1].trainAcc && result.finalValAcc === result.history[1].valAcc);
      const next = train(model, one, sgd);
      run.stop();
      completed(await next, 1);
    });
  }
  await check('Training yields between batches so a timer can stop an in-flight epoch', async () => {
    const model = scalarModel();
    const data = pair(constant(8, [1]), constant(8, 1));
    const run = train(model, data, { ...sgd, batchSize: 1 });
    setTimeout(() => run.stop(), 0);
    const result = await run;
    assert(result.stopped === 'user' && result.epochsRun === 0 && result.finalValAcc === null);
  });
  await check('The same model cannot run competing training jobs', async () => {
    const model = scalarModel();
    const first = train(model, one, sgd);
    const second = train(model, one, sgd);
    second.stop();
    await rejects(() => second, /already training/);
    completed(await first, 1);
  });
}

async function verifyWizard(check) {
  await check('Wrong-block nudges name the clicked block and all allowed blocks in both languages', () => {
    const names = { input: '输入 Input', output: '输出 Output', relu: 'ReLU', sigmoid: 'Sigmoid', tanh: 'Tanh' };
    const blockName = (type) => names[type];
    const templates = {
      en: 'Not {clicked} yet — add {blocks} first.',
      zh: '现在还不需要 {clicked}，先放 {blocks}。',
    };
    for (const [lang, template] of Object.entries(templates)) {
      const fakeT = (key, values) => {
        assert(key === 'wizard.notYet', `Unexpected nudge key: ${key}`);
        return template.replace(/\{(\w+)\}/g, (_, name) => values[name]);
      };
      for (const allowed of [['input'], ['relu', 'sigmoid', 'tanh']]) {
        const message = notYetNudge('output', allowed, lang, fakeT, blockName);
        assert(['output', ...allowed].every((type) => message.includes(blockName(type))), message);
      }
    }
  });

  const steps = [
    ['input', ['input']],
    ['hidden', ['linear']],
    ['activation', ['relu', 'sigmoid', 'tanh']],
    ['dropout', ['dropout']],
    ['readout', ['linear']],
    ['output', ['output']],
    ['done', []],
  ];

  for (const id of Object.keys(scenarioSizes)) {
    const { inputDim, numClasses } = getDataset(id);
    const blocks = [
      { id: 'input', type: 'input', inputDim },
      { id: 'hidden', type: 'linear', out: 8 },
      { id: 'activation', type: 'relu' },
      { id: 'dropout', type: 'dropout', rate: 0.5 },
      { id: 'readout', type: 'linear', out: numClasses },
      { id: 'output', type: 'output' },
    ];
    const state = (canvas, opts) => getWizardState(canvas, inputDim, numClasses, opts);

    await check(`${id} wizard advances through all seven steps`, () => {
      for (const [stepIndex, [stepId, allowedTypes]] of steps.entries()) {
        const actual = state(blocks.slice(0, stepIndex));
        assert(equal(actual, {
          stepId, stepIndex, allowedTypes, skippable: stepId === 'dropout',
          readoutMismatch: false, complete: stepId === 'done',
        }), `Expected ${stepId}, got ${JSON.stringify(actual)}.`);
      }
      assert(validateBlocks(blocks, inputDim, numClasses).valid);
    });

    await check(`${id} wizard requires the readout to match the dataset classes`, () => {
      const canvas = [...blocks.slice(0, 4), { ...blocks[4], out: numClasses + 1 }];
      const expected = {
        stepId: 'readout', stepIndex: 4, allowedTypes: ['linear'],
        skippable: false, readoutMismatch: true, complete: false,
      };
      assert(equal(state(canvas), expected));
      assert(equal(state([...canvas, blocks[5]]), expected));
    });

    await check(`${id} wizard supports skipped dropout and a dropout added later`, () => {
      const opts = { dropoutSkipped: true };
      const beforeDropout = blocks.slice(0, 3);
      const withoutDropout = blocks.filter(({ type }) => type !== 'dropout');
      assert(state(beforeDropout).stepId === 'dropout');
      assert(state(beforeDropout, opts).stepId === 'readout');
      assert(state(withoutDropout.slice(0, -1), opts).stepId === 'output');
      assert(state(withoutDropout.slice(0, -1)).stepId === 'output');
      assert(state(withoutDropout, opts).complete);
      assert(validateBlocks(withoutDropout, inputDim, numClasses).valid);
      assert(equal(state(blocks.slice(0, 4), opts), state(blocks.slice(0, 4))));
      assert(state(blocks, opts).complete);
    });

    await check(`${id} wizard recommends dataset-specific readout and default settings`, () => {
      assert(equal(getRecommendations(inputDim, numClasses), {
        hiddenLinearOut: 8, readoutOut: numClasses, dropoutRate: 0.5,
        lr: 0.01, epochs: 100, batchSize: 32,
      }));
    });

    await check(`${id} wizard returns to the missing step after canvas edits`, () => {
      const beforeOutput = blocks.slice(0, -1);
      for (const stepId of ['activation', 'readout', 'input']) {
        const edited = beforeOutput.filter(({ id }) => id !== stepId);
        assert(state(edited).stepId === stepId, `Expected to return to ${stepId}.`);
      }
      assert(state(blocks.filter(({ type }) => type !== 'relu')).stepId === 'activation');
      const invalidOutput = { ...blocks[5], numClasses: numClasses + 1 };
      assert(state([...beforeOutput, invalidOutput]).stepId === 'output');
    });

    await check(`${id} wizard resumes by inferring the current canvas step`, () => {
      const canvas = blocks.slice(0, 2);
      const beforeExit = state(canvas);
      assert(beforeExit.stepId === 'activation');
      assert(equal(state(canvas), beforeExit));
    });
  }

  const firstIncompleteByView = [0, 1, 2, -1, 4, 5, 6];
  for (const [view, firstIncomplete] of firstIncompleteByView.entries()) {
    await check(`Wizard Next gate on step ${view + 1}`, () => {
      for (let progress = 0; progress < steps.length; progress++) {
        const expected = firstIncomplete === -1 || progress > firstIncomplete;
        assert(canAdvanceWizard(view, progress) === expected,
          `Expected Next enabled=${expected} on step ${view + 1} with progress ${progress + 1}.`);
      }
    });
  }

  await check('Wizard Skip follows the viewed Dropout step and both running guards', () => {
    for (const view of steps.keys()) {
      assert(canSkipWizard(view, false, false) === (view === 3));
      assert(!canSkipWizard(view, true, false));
      assert(!canSkipWizard(view, false, true));
    }
  });

  for (const [lang, errors, warnings, blockingWarnings] of [
    ['en', /Red errors disable Train/, /Amber warnings do not block training/, /warnings (?:disable|block)/i],
    ['zh', /红色错误会禁用「训练」/, /琥珀色警告不会阻止训练/, /警告会(?:禁用|阻止)/],
  ]) {
    await check(`Network help explains Train gating in ${lang}`, () => {
      const previous = currentLang();
      try {
        setLang(lang);
        const help = t('help.network');
        assert(errors.test(help), help);
        assert(warnings.test(help), help);
        assert(!blockingWarnings.test(help), help);
      } finally {
        setLang(previous);
      }
    });
  }

  await check('Clearing the canvas resets blocks and training without mutating state', () => {
    const state = { blocks: [{ id: 'input', type: 'input', inputDim: 2 }], training: { history: [0.5] } };
    const cleared = clearCanvasState(state);
    assert(equal(cleared, { blocks: [], training: null }));
    assert(cleared !== state && cleared.blocks !== state.blocks);
    assert(state.blocks.length === 1 && equal(state.training, { history: [0.5] }));
    assert(equal(clearCanvasState({ blocks: state.blocks }), cleared));
    assert(getWizardState(cleared.blocks, 2, 2).stepId === 'input');
  });
}

function explainerFixture() {
  // The verifier also runs in Node. Smoke tests exercise the real page in jsdom.
  const createElement = () => ({
    style: {}, dataset: {}, children: [],
    get textContent() {
      return this.children.map((child) => typeof child === 'string' ? child : child.textContent).join('');
    },
    set textContent(value) { this.replaceChildren(value); },
    setAttribute() {},
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    insertAdjacentHTML(position, html) {
      assert(position === 'afterbegin');
      this.prependedHtml = html;
    },
  });
  const parts = Object.fromEntries(
    ['title', 'metrics', 'latest', 'conclusion', 'boundary', 'classes', 'reading'].map((name) => [name, createElement()]),
  );
  const panel = {
    ownerDocument: { createElement },
    querySelector: (id) => parts[id.slice('#results-explainer-'.length)],
  };
  return { panel, parts };
}

async function verifyResultsExplainer(check, scenarios) {
  const xor = getDataset('xor');
  const xorHistory = scenarios.xor?.records;
  const previous = currentLang();
  setLang('en');
  try {
    await check('Results explainer stays hidden until an epoch is complete and hides on reset', () => {
      const { panel } = explainerFixture();
      renderResultsExplainer(panel, [], xor);
      assert(panel.hidden);
      renderResultsExplainer(panel, xorHistory.slice(0, 1), xor);
      assert(!panel.hidden);
      renderResultsExplainer(panel, [], xor);
      assert(panel.hidden);
    });

    await check('Results explainer shows the latest real metrics from training the XOR preset', () => {
      const preset = PRESETS.find(({ id }) => id === 'xor-small');
      const layers = preset.build().slice(1, -1).map(({ id, ...layer }) => layer);
      assert(preset.dataset === 'xor' && equal(layers, scenarios.xor.architecture),
        'The training fixture must use the same dataset and layers as the XOR preset.');
      const { panel, parts } = explainerFixture();
      const loss = (value) => value.toFixed(4);
      const accuracy = (value) => `${(value * 100).toFixed(1)}%`;
      for (const records of [xorHistory.slice(0, 1), xorHistory]) {
        renderResultsExplainer(panel, records, xor);
        const last = records.at(-1);
        assert(!panel.hidden);
        assert(parts.latest.textContent === t('resultsExplainer.latest', {
          epoch: last.epoch, trainLoss: loss(last.trainLoss), valLoss: loss(last.valLoss),
          trainAcc: accuracy(last.trainAcc), valAcc: accuracy(last.valAcc),
        }), parts.latest.textContent);
      }
    });

    await check('Results explainer uses classSolid for every class in the 2D decision plot', () => {
      const { panel, parts } = explainerFixture();
      renderResultsExplainer(panel, xorHistory, xor);
      assert(!parts.classes.hidden && !parts.reading.hidden);
      assert(parts.classes.children.length === xor.numClasses);
      for (const [c, item] of parts.classes.children.entries()) {
        const [swatch, label] = item.children;
        assert(swatch.style.background === classSolid(c));
        assert(label === `This color = class ${c}`);
      }
    });

    await check('Results explainer shows the four-input message for tabular training', () => {
      const { panel, parts } = explainerFixture();
      renderResultsExplainer(panel, xorHistory, xor);
      renderResultsExplainer(panel, scenarios.tabular?.records, getDataset('tabular'));
      assert(!panel.hidden);
      assert(/4 inputs.*no flat decision boundary chart.*validation accuracy/.test(parts.boundary.textContent));
      assert(parts.classes.hidden && parts.reading.hidden && parts.classes.children.length === 0);
    });

    await check('Results explainer uses unrounded validation accuracy at all three band boundaries', () => {
      const { panel, parts } = explainerFixture();
      for (const [accuracy, message] of [
        [1, /has learned the pattern/], [0.99, /has learned the pattern/],
        [0.9899, /learned well/], [0.90, /learned well/],
        [0.8999, /learned some/], [0.70, /learned some/],
        [0.6999, /hasn’t learned.*Why did it fail/], [0.42, /hasn’t learned.*Why did it fail/],
      ]) {
        renderResultsExplainer(panel, history([0.9, 0.42], 1, [0.75, accuracy]), xor);
        assert(message.test(parts.conclusion.textContent), `${accuracy}: ${parts.conclusion.textContent}`);
      }
    });

    await check('Results explainer switches to Chinese and back with the same numbers and colors', () => {
      const { panel, parts } = explainerFixture();
      const records = history([0.2], 1, 1);
      const colors = () => parts.classes.children.map(({ children: [swatch] }) => swatch.style.background);
      const numbers = () => parts.latest.textContent.match(/\d+(?:\.\d+)?%?/g);
      renderResultsExplainer(panel, records, xor);
      const originalColors = colors();
      const originalNumbers = numbers();
      setLang('zh');
      try {
        renderResultsExplainer(panel, records, xor);
        assert(!panel.hidden && parts.title.textContent === '结果解读');
        assert(/已经学会/.test(parts.conclusion.textContent));
        assert(/背景颜色/.test(parts.boundary.textContent));
        assert(parts.classes.children[0].children[1] === '这个颜色 = 类别 0');
        assert(equal(numbers(), originalNumbers) && equal(colors(), originalColors));
      } finally {
        setLang('en');
      }
      renderResultsExplainer(panel, records, xor);
      assert(parts.title.textContent === 'What this means');
    });

    const verdictBands = [
      { accuracies: [1, 0.99], tone: 'success', thumbsUp: true, hint: false },
      { accuracies: [0.9899, 0.90], tone: 'success', thumbsUp: false, hint: false },
      { accuracies: [0.8999, 0.70], tone: 'amber', thumbsUp: false, hint: true },
      { accuracies: [0.6999, 0.42], tone: 'danger', thumbsUp: false, hint: true },
    ];
    for (const band of verdictBands) {
      await check(`Results verdict uses the correct badge and hint at ${band.accuracies.join(' and ')}`, () => {
        const { panel, parts } = explainerFixture();
        for (const accuracy of band.accuracies) {
          renderResultsExplainer(panel, history([0.2], 1, accuracy), xor);
          const [badge] = parts.conclusion.children;
          assert(badge.className === 'results-verdict-badge' && badge.dataset.tone === band.tone,
            `Expected a ${band.tone} badge at ${accuracy}.`);
          if (band.thumbsUp) {
            assert(/<svg\b[^>]*aria-hidden="true"[^>]*>\s*<path\b[^>]+\/>\s*<\/svg>/.test(badge.prependedHtml),
              'The thumbs-up must be drawn as an inline SVG path.');
          } else {
            assert(badge.prependedHtml === undefined, `Unexpected badge icon at ${accuracy}.`);
          }
          const hint = parts.conclusion.children.find((child) => child.className === 'results-verdict-hint');
          assert(Boolean(hint) === band.hint, `Expected hint presence to be ${band.hint} at ${accuracy}.`);
          if (hint) assert(/adding blocks or changing their settings.*Why did it fail/.test(hint.textContent));
        }
      });
    }

    await check('Results verdict badges contain no emoji in either language', () => {
      const { panel, parts } = explainerFixture();
      const emoji = /\p{Extended_Pictographic}|\p{Emoji_Presentation}|\uFE0F|\u20E3/u;
      try {
        for (const lang of ['en', 'zh']) {
          setLang(lang);
          for (const { accuracies: [accuracy] } of verdictBands) {
            renderResultsExplainer(panel, history([0.2], 1, accuracy), xor);
            const [badge] = parts.conclusion.children;
            assert(!emoji.test(badge.textContent) && !emoji.test(badge.prependedHtml ?? ''),
              `Unexpected emoji in the ${lang} badge at ${accuracy}.`);
          }
        }
      } finally {
        setLang('en');
      }
    });
  } finally {
    setLang(previous);
  }
}

export async function verify({ readFixture, report }) {
  const totals = { passed: 0, failed: 0 };
  async function check(name, verifyItem) {
    let result;
    try {
      await verifyItem();
      totals.passed++;
      result = { name, passed: true };
    } catch (error) {
      totals.failed++;
      result = { name, passed: false, detail: error.message };
    }
    report(result);
  }

  const scenarios = {};
  for (const id of Object.keys(scenarioSizes)) scenarios[id] = await verifyScenario(id, readFixture, check);
  await verifyShapesAndData(check);
  await verifyCoachFixes(check);
  await verifyTrainingOptions(check);
  await verifyDiagnoser(check);
  await verifyGradients(check);
  await verifyEngine(check);
  await verifyWizard(check);
  await verifyResultsExplainer(check, scenarios);
  return totals;
}

if (typeof process !== 'undefined' && process.versions?.node && process.argv[1]) {
  const { pathToFileURL } = await import('node:url');
  if (pathToFileURL(process.argv[1]).href === import.meta.url) {
    const { readFile } = await import('node:fs/promises');
    const totals = await verify({
      async readFixture(path) {
        return JSON.parse(await readFile(new URL('../test-data/' + path, import.meta.url), 'utf8'));
      },
      report({ name, passed, detail }) {
        console.log(passed ? `PASS ${name}` : `FAIL ${name} — ${detail}`);
      },
    });
    console.log(`\n${totals.passed} passed / ${totals.failed} failed`);
    process.exitCode = Number(totals.failed > 0);
  }
}
