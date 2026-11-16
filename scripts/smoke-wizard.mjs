// Run with NODE_PATH=/tmp/nb-smoke/node_modules node scripts/smoke-wizard.mjs.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { getDataset } from '../assets/js/datasets.js';
import { validateBlocks } from '../assets/js/shapes.js';
import { getRecommendations } from '../assets/js/wizard.js';

const { JSDOM, VirtualConsole } = createRequire(import.meta.url)('jsdom');
const virtualConsole = new VirtualConsole();
const errors = [];
virtualConsole.on('jsdomError', (error) => errors.push(error));
const page = new URL('../index.html', import.meta.url);
const dom = await JSDOM.fromFile(fileURLToPath(page), {
  url: page.href,
  resources: 'usable',
  runScripts: 'dangerously',
  virtualConsole,
});
const { window } = dom;
const { document } = window;
const select = (selector) => {
  const element = document.querySelector(selector);
  assert.ok(element, selector);
  return element;
};
const all = (selector) => [...document.querySelectorAll(selector)];
const click = (selector) => select(selector).click();
const setNumber = (selector, value) => {
  const input = select(selector);
  input.value = value;
  input.dispatchEvent(new window.Event('input'));
};
const step = (number) => assert.equal(select('#wizard-step').textContent, `第 ${number} 步 / 共 7 步`);
const nextBlocked = (number) => {
  assert.equal(select('#wizard-next').disabled, true, `Next on step ${number}`);
  click('#wizard-next');
  step(number);
};
const highlights = () => all('.palette-item.wizard-target').map((tile) => tile.id.slice('palette-'.length));
const canvas = () => all('#block-canvas .block');
const propertyInput = '#props-content input[type="number"]';
const trainSelectors = ['#lr-input', '#epochs-input', '#batch-input'];

function drop(type) {
  const event = new window.Event('drop', { bubbles: true, cancelable: true });
  event.dataTransfer = { getData: () => type };
  select('#canvas-scroll').dispatchEvent(event);
}

function readCanvas() {
  return canvas().map((tile) => {
    tile.click();
    const { id, blockType: type } = tile.dataset;
    if (type === 'linear') return { id, type, out: select(propertyInput).valueAsNumber };
    if (type === 'dropout') return { id, type, rate: select(propertyInput).valueAsNumber };
    if (type === 'output') return { id, type, task: select('#props-content select').value };
    return { id, type };
  });
}

try {
  if (document.readyState !== 'complete') {
    await new Promise((resolve) => window.addEventListener('load', resolve, { once: true }));
  }
  const explainer = select('#results-explainer-panel');
  const verdictBadge = () => select('#results-explainer-conclusion .results-verdict-badge');
  assert.equal(explainer.previousElementSibling.id, 'decision-section');
  assert.equal(explainer.hidden, true);
  // jsdom 31 skips module script tags. Load the page's real entry point
  // through Node's ESM loader with the jsdom document and browser globals.
  // Supply only canvas drawing primitives, which jsdom lacks without canvas.
  if (!document.querySelector('.palette-item')) {
    const app = select('script[type="module"][src]');
    const entry = new URL(app.getAttribute('src'), document.baseURI);
    assert.equal(entry.href, new URL('../assets/js/app.js', import.meta.url).href);
    Object.assign(globalThis, { window, document, Event: window.Event, location: window.location,
      requestAnimationFrame: (cb) => setTimeout(() => cb(Date.now()), 0),
      cancelAnimationFrame: (id) => clearTimeout(id) });
    const draw = () => {};
    window.HTMLCanvasElement.prototype.getContext = () => ({
      setTransform: draw, clearRect: draw, fillRect: draw, strokeRect: draw,
      beginPath: draw, moveTo: draw, lineTo: draw, stroke: draw, arc: draw,
      fill: draw, fillText: draw, setLineDash: draw, measureText: () => ({ width: 0 }),
    });
    await import(entry.href);
  }

  if (document.documentElement.lang !== 'zh') click('#lang-toggle');
  const clear = select('#clear-all-btn');
  assert.equal(clear.disabled, true);
  assert.equal(select('#wizard-card').hidden, true);
  click('#wizard-btn');
  assert.equal(select('#wizard-card').hidden, false);
  step(1);
  assert.deepEqual(highlights(), ['input']);
  for (const tile of all('.palette-item')) {
    const dimmed = tile.id !== 'palette-input';
    assert.equal(tile.classList.contains('wizard-dim'), dimmed, tile.id);
    if (dimmed) assert.ok(Number(window.getComputedStyle(tile).opacity) < 0.6, tile.id);
  }
  nextBlocked(1);
  click('#palette-output');
  const nudge = select('#wizard-nudge').textContent;
  assert.match(nudge, /Output/);
  assert.match(nudge, /输入/);
  setNumber('#epochs-input', 50);
  assert.equal(select('#wizard-nudge').textContent, nudge);
  drop('linear');
  assert.equal(canvas().length, 0);

  drop('input');
  step(2);
  assert.equal(select('#wizard-nudge').textContent, '');
  nextBlocked(2);
  click('#palette-output');
  const hiddenNudge = select('#wizard-nudge').textContent;
  assert.match(hiddenNudge, /Output/);
  assert.match(hiddenNudge, /Linear/);
  click('#wizard-prev');
  step(1);
  assert.equal(select('#wizard-nudge').textContent, '');
  assert.equal(select('#wizard-next').disabled, false);
  click('#wizard-next');
  step(2);
  click('#palette-linear');
  step(3);
  nextBlocked(3);
  assert.deepEqual(highlights(), ['relu', 'sigmoid', 'tanh']);
  click('#wizard-exit');
  assert.equal(select('#wizard-card').hidden, true);
  assert.equal(canvas().length, 2);
  click('#wizard-btn');
  step(3);
  click('#palette-relu');
  step(4);
  assert.equal(select('#wizard-next').disabled, false);
  click('#palette-dropout');
  step(5);
  nextBlocked(5);
  assert.equal(select('#wizard-skip').hidden, true);
  click('#wizard-prev');
  step(4);
  assert.ok(select('#wizard-skip').matches(':enabled:not([hidden])'));
  click('#wizard-skip');
  step(5);
  click('#palette-linear');
  step(6);
  nextBlocked(6);
  click('#palette-output');
  step(7);
  nextBlocked(7);
  assert.match(select('#wizard-title').textContent, /可以训练/);
  assert.ok(select('#train-btn').matches('.wizard-ready:enabled'));
  const xor = getDataset('xor');
  const recommended = getRecommendations(xor.inputDim, xor.numClasses);
  const built = readCanvas();
  assert.deepEqual(built.map(({ type }) => type), ['input', 'linear', 'relu', 'dropout', 'linear', 'output']);
  assert.equal(built[1].out, recommended.hiddenLinearOut);
  assert.equal(built[3].rate, recommended.dropoutRate);
  assert.equal(built[4].out, recommended.readoutOut);
  assert.deepEqual(validateBlocks(built, xor.inputDim, xor.numClasses), { valid: true, errors: [], warnings: [] });

  canvas()[1].click();
  setNumber(propertyInput, 4);
  click('#props-content .wizard-rec button');
  assert.equal(select(propertyInput).valueAsNumber, recommended.hiddenLinearOut);
  canvas()[3].click();
  setNumber(propertyInput, 0.8);
  assert.match(select('#props-content .wizard-recommendation-note:not([hidden])').textContent, /偏高/);
  click('#props-content .wizard-rec button');
  assert.equal(select(propertyInput).valueAsNumber, recommended.dropoutRate);
  canvas()[4].click();
  setNumber(propertyInput, 5);
  step(5);
  assert.equal(select('#wizard-next').disabled, true);
  click('#palette-linear');
  assert.equal(canvas().length, 6);
  click('#wizard-repair button');
  step(7);
  assert.equal(select(propertyInput).valueAsNumber, recommended.readoutOut);

  all('#wizard-rec-train button').forEach((button) => button.click());
  assert.deepEqual(trainSelectors.map((selector) => select(selector).valueAsNumber),
    [recommended.lr, recommended.epochs, recommended.batchSize]);
  setNumber('#epochs-input', 1);
  click('#train-btn');
  assert.equal(clear.disabled, true);
  for (let attempt = 0; attempt < 100 && clear.disabled; attempt++) await delay(10);
  assert.equal(clear.disabled, false);
  assert.ok(select('#training-data').childElementCount > 0);
  assert.ok(select('#diagnose-results').childElementCount > 0);
  const lowAcc = parseFloat(select('#training-data').rows[0].cells[4].textContent);
  assert.ok(lowAcc < 90, `Expected low validation accuracy after one epoch, got ${lowAcc}%.`);
  assert.equal(explainer.hidden, false);
  assert.equal(window.getComputedStyle(verdictBadge()).color,
    lowAcc >= 70 ? 'rgb(150, 104, 46)' : 'rgb(160, 61, 51)');
  assert.equal(verdictBadge().querySelector('svg'), null);
  assert.match(verdictBadge().textContent, /学到了一些|还没学会/);
  const lowHint = select('.results-verdict-hint');
  assert.equal(lowHint, verdictBadge().nextElementSibling);
  assert.equal(window.getComputedStyle(lowHint).display, 'block');
  assert.match(lowHint.textContent, /加积木.*为什么失败了/);
  click('#lang-toggle');
  assert.match(verdictBadge().textContent, /learned some|hasn’t learned/);
  assert.match(select('.results-verdict-hint').textContent, /adding blocks.*Why did it fail/);
  click('#lang-toggle');
  setNumber('#lr-input', 0);
  assert.ok(select('#training-coach').childElementCount > 0);
  clear.click();
  assert.equal(clear.textContent, '确认清空？');
  assert.equal(canvas().length, 6);
  clear.click();
  assert.equal(canvas().length, 0);
  assert.equal(clear.disabled, true);
  assert.equal(clear.textContent, '清空');
  for (const selector of ['#training-data', '#diagnose-results', '#training-coach', '#props-content']) {
    assert.equal(select(selector).childElementCount, 0, selector);
  }
  step(1);

  click('#dataset-switcher [data-id="tabular"]');
  assert.equal(select('#wizard-card').hidden, true);
  click('#wizard-btn');
  const tabular = getDataset('tabular');
  assert.match(select('#wizard-description').textContent, new RegExp(String(tabular.inputDim)));
  for (const type of ['input', 'linear', 'tanh']) click('#palette-' + type);
  step(4);
  click('#wizard-next');
  step(5);
  click('#palette-linear');
  assert.equal(select(propertyInput).valueAsNumber, tabular.numClasses);
  click('#palette-output');
  step(7);
  canvas()[1].click();
  setNumber(propertyInput, 513);
  step(6);
  assert.ok(select('#wizard-coach .vmsg-fix'));
  click('#wizard-coach .vmsg-fix');
  step(7);
  canvas()[2].click();
  click('#delete-block-btn');
  step(3);
  click('#palette-sigmoid');
  step(7);
  assert.equal(validateBlocks(readCanvas(), tabular.inputDim, tabular.numClasses).valid, true);

  setNumber('#lr-input', 0.1);
  click('#train-btn');
  for (let attempt = 0; attempt < 100 && clear.disabled; attempt++) await delay(10);
  assert.equal(explainer.hidden, false);
  assert.match(select('#results-explainer-boundary').textContent, /4 个输入，画不出一张平面的决策边界图/);
  assert.equal(select('#results-explainer-classes').hidden, true);
  assert.equal(select('#results-explainer-reading').hidden, true);

  click('#dataset-switcher [data-id="moons"]');
  assert.equal(explainer.hidden, true);
  click('#dataset-switcher [data-id="tabular"]');
  click('#train-btn');
  for (let attempt = 0; attempt < 100 && clear.disabled; attempt++) await delay(10);
  assert.equal(explainer.hidden, false);

  // The XOR preset and seeded trainer converge with these settings.
  click('#preset-list .preset-item:first-child');
  assert.equal(explainer.hidden, true);
  setNumber('#lr-input', 0.1);
  setNumber('#epochs-input', 100);
  click('#train-btn');
  for (let attempt = 0; attempt < 100 && explainer.hidden; attempt++) await delay(10);
  assert.equal(explainer.hidden, false);
  assert.equal(clear.disabled, true, 'The explainer appears while training is running.');
  for (let attempt = 0; attempt < 500 && clear.disabled; attempt++) await delay(10);
  assert.equal(clear.disabled, false);
  const rows = [...select('#training-data').rows];
  assert.equal(rows.length, 100);
  for (const row of rows.slice(-10)) assert.equal(row.cells[4].textContent, '100.0%');
  assert.doesNotMatch(select('#diagnose-results').textContent, /验证准确率已停滞/);

  const [epoch, trainLoss, valLoss, trainAcc, valAcc] = [...rows.at(-1).cells].map((cell) => cell.textContent);
  const expectedNumbers = [epoch, trainLoss, trainAcc, valLoss, valAcc];
  const latest = select('#results-explainer-latest');
  const swatchColors = (selector) => all(`${selector} .legend-swatch`).map((swatch) => swatch.style.background);
  const colors = swatchColors('#results-explainer-classes');
  assert.equal(explainer.hidden, false);
  assert.notEqual(window.getComputedStyle(explainer).display, 'none');
  assert.equal(select('#results-explainer-title').textContent, '结果解读');
  assert.match(select('#results-explainer-conclusion').textContent, /已经学会了/);
  assert.equal(window.getComputedStyle(verdictBadge()).color, 'rgb(74, 125, 90)');
  assert.match(verdictBadge().textContent, /已经学会了/);
  assert.ok(verdictBadge().querySelector('svg path') instanceof window.SVGElement);
  assert.equal(document.querySelector('.results-verdict-hint'), null);
  assert.match(select('#results-explainer-boundary').textContent, /真实训练数据/);
  assert.match(select('#results-explainer-reading').textContent, /猜对了.*猜错了/);
  assert.deepEqual(latest.textContent.match(/\d+(?:\.\d+)?%?/g), expectedNumbers);
  assert.equal(colors.length, xor.numClasses);
  assert.deepEqual(colors, swatchColors('#decision-legend'));

  click('#lang-toggle');
  assert.equal(explainer.hidden, false);
  assert.equal(select('#results-explainer-title').textContent, 'What this means');
  assert.match(select('#results-explainer-conclusion').textContent, /has learned the pattern/);
  assert.match(verdictBadge().textContent, /has learned the pattern/);
  assert.equal(window.getComputedStyle(verdictBadge()).color, 'rgb(74, 125, 90)');
  assert.ok(verdictBadge().querySelector('svg path') instanceof window.SVGElement);
  assert.equal(document.querySelector('.results-verdict-hint'), null);
  assert.match(select('#results-explainer-boundary').textContent, /real training examples/);
  assert.match(select('#results-explainer-classes').textContent, /This color = class 0.*This color = class 1/);
  assert.deepEqual(latest.textContent.match(/\d+(?:\.\d+)?%?/g), expectedNumbers);
  assert.deepEqual(swatchColors('#results-explainer-classes'), colors);
  click('#lang-toggle');
  assert.equal(select('#results-explainer-title').textContent, '结果解读');
  clear.click();
  assert.equal(explainer.hidden, false);
  clear.click();
  assert.equal(explainer.hidden, true);

  click('#preset-list .preset-item:last-child');
  assert.ok(select('#validation-msgs .vmsg-warn'));
  assert.equal(all('#validation-msgs .vmsg-err').length, 0);
  assert.equal(select('#train-btn').disabled, false);
  setNumber('#epochs-input', 1);
  click('#train-btn');
  for (let attempt = 0; attempt < 100 && clear.disabled; attempt++) await delay(10);
  assert.equal(select('#training-data').rows.length, 1);
  canvas().at(-2).click();
  setNumber(propertyInput, 3);
  assert.ok(select('#validation-msgs .vmsg-err'));
  assert.equal(select('#train-btn').disabled, true);
  click('[data-help="network"] .help-btn');
  assert.match(select('[data-help="network"] .help-tip:not([hidden])').textContent, /琥珀色警告不会阻止训练/);

  assert.deepEqual(errors, []);
  console.log('Wizard smoke passed on index.html with the real app.js and wizard.js.');
  console.log('Results explainer smoke passed for tabular and XOR training, language and dataset switching, preset loading, and clearing.');
  console.log('Results verdict smoke passed for high and low validation accuracy and language switching.');
} finally {
  window.close();
}
