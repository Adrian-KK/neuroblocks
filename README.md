# NeuroBlocks

A "Scratch for neural networks": drag blocks to build an MLP, watch it train
**for real** in your browser, and learn why it fails when it does.

This is a **pure static site** — no backend, no login, no API key. Open it and
play. Deployable to GitHub Pages from the repo root.

## About this project

I built NeuroBlocks because learning neural networks is blocked less by math
than by invisibility: most tools either teach formulas or call a black-box
API, and when a model fails you have no idea why. This project makes the
whole process visible — build a network by dragging blocks, train it for real
in the browser, and get a concrete diagnosis when it goes wrong. All code
here was written from scratch.

## Design decisions (7)

1. **Zero setup, zero login.** No backend, no account, no key — open it and
   play immediately.
2. **"Why it failed" diagnoser.** Most tools show loss curves but never
   explain a bad model. This one diagnoses flat loss, divergence,
   overfitting, majority-class guessing, plateaus, and missing nonlinearity —
   each with a one-click fix (see `assets/js/diagnose.js`).
3. **Guided tutorial mode.** "Guide me" walks a first-time user through
   building their first network, one block at a time, then trains it on XOR
   so they see loss fall.
4. **A/B architecture comparison.** Train two architectures side by side on
   the same dataset and seed, with both curves on one chart and a final
   accuracy table — so you can answer "did adding a layer actually help?"
5. **Instant small datasets.** No downloads. XOR, two moons, and a small
   tabular dataset are generated locally from fixed seeds in milliseconds
   (see `assets/js/datasets.js`).
6. **Focused scope: MLP classification, done deeply.** Instead of spreading
   across attention, recurrent layers, embeddings, and augmentation, this
   project does one core scenario well instead of many shallowly.
7. **Fully offline training.** Training runs entirely in the browser — no
   remote GPU, no WebSocket, no network needed after the page loads.

## New features (3)

- **Guided tutorial** ("Guide me") — step-by-step first-network walkthrough.
- **Failure diagnoser** — rule-based, with one-click fix actions
  (`setLr` / `insertDropout` / `addActivation` / `stop`).
- **Architecture comparison** — same data, same seed, two networks, one chart.

## The look: a drafting table

The interface is a light engineering notebook: paper background, ink rules,
one vermilion signal colour, serif display type. Blocks are physical tiles
with hard ink borders and flat offset shadows; the canvas is graph paper;
charts are flat ink-and-vermilion lines; the decision boundary is two flat
colour fields with a hard edge. No gradients, no glass, no emoji.

## Real vs simulated — the boundary

**Everything here is real. Nothing is a fake animation.**

- Real: hand-written MLP forward/backward propagation, SGD and Adam, cross-
  entropy and MSE, trained on real generated data (`assets/js/engine.js`);
  real shape inference and validation (`assets/js/shapes.js`); real seeded
  datasets (`assets/js/datasets.js`); rule-based diagnosis on the actual
  training history (`assets/js/diagnose.js`).
- Simulated: none. There are no placeholder curves and no fake training. If a
  future demo ever uses placeholder data, it will be labelled as such on the
  page.

## Repository structure

```
index.html                 # single-page app entry (#/playground, #/tour)
assets/css/style.css       # all styles (frontend)
assets/js/engine.js        # training engine: hand-rolled MLP, SGD/Adam, CE/MSE
assets/js/shapes.js        # shape inference + validation (pure functions)
assets/js/datasets.js      # deterministic seeded datasets (XOR, moons, tabular)
assets/js/diagnose.js      # rule-based failure diagnoser with fix actions
assets/js/app.js           # UI glue: canvas, panels, charts, tutorial, A/B (frontend)
test-data/                 # one scenario per dataset: dataset.json + expected.json
test-data/preview.html     # the same checks as verify.mjs, runnable in a browser
scripts/verify.mjs         # Node verification: real training vs expected.json
README.md
```

Scope note: this project supports **linear chains only** (Input → Linear /
activation / Dropout → Output). Branching blocks were cut deliberately to
keep the scope focused; the shape validator still reports a clear error for
anything outside the supported chain.

## Module contracts (brief)

- `engine.js` — `createModel(layers, inputDim, opts?)`,
  `train(model, data, opts, onEpoch)` (returns a Promise with a `.stop()`
  method; resolves `{history, epochsRun, stopped, finalTrainAcc,
  finalValAcc}`; `stopped` is `false`, `'user'`, or `'diverged'`),
  `predict(model, x)` → `{class, probs}`, `decisionGrid(model, bounds, n)`.
  He init from a seed, gradient clipping (default 5.0), non-blocking batches
  via `setTimeout`, and a diverged flag instead of unrecoverable NaN when the
  learning rate is far too high.
- `shapes.js` — `inferShapes(blocks, inputDim, numClasses)` →
  `{shapes: Map, errors: [{nodeId, msg, msgZh}], warnings: [...]}`.
  Blocks: `{id, type: 'input'|'linear'|'relu'|'sigmoid'|'tanh'|'dropout'|
  'output', out?, bias?, rate?, numClasses?, task?}`.
- `datasets.js` — `DATASETS = {xor, moons, tabular}`,
  `getDataset(id)` (deep copy), `listDatasets()`. Fixed seeds (mulberry32),
  fixed 80/20 train/val split.
- `diagnose.js` — `diagnose(history, model, dataset, opts?)` →
  `[{code, title, detail, fix: {label, apply} | null}]`, where `apply` is
  `{action: 'setLr', value}` / `{action: 'insertDropout', rate}` /
  `{action: 'addActivation'}` / `{action: 'stop'}`.

## Verification

```sh
node scripts/verify.mjs   # runs real training per scenario, prints PASS/FAIL, exits non-zero on failure
```

To run the same checks in a browser, serve the repo over HTTP and open
`test-data/preview.html` (ES modules are blocked from `file://`):

```sh
python3 -m http.server 8000
# open http://localhost:8000/test-data/preview.html
```

## License

MIT
