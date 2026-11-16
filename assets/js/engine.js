const DEFAULT_SEED = 1234;
const LOSS_LIMIT = 1e6;
const BETA_1 = 0.9;
const BETA_2 = 0.999;
const ADAM_EPSILON = 1e-8;
const modelState = new WeakMap();

class NumericalError extends Error {}

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let bits = Math.imul(state | 1, state ^ (state >>> 15));
    bits ^= bits + Math.imul(bits | 61, bits ^ (bits >>> 7));
    return ((bits ^ (bits >>> 14)) >>> 0) * 2 ** -32;
  };
}

function normal(draw) {
  const u = 1 - draw();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * draw());
}

function zeros(size) {
  return Array(size).fill(0);
}

function matrix(height, row) {
  return Array.from({ length: height }, row);
}

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const exp = Math.exp(x);
  return exp / (1 + exp);
}

const activations = {
  relu: { value: (x) => Math.max(0, x), slope: (x) => Number(x > 0) },
  sigmoid: { value: sigmoid, slope: (_, y) => y * (1 - y) },
  tanh: { value: Math.tanh, slope: (_, y) => 1 - y * y },
};

export function createModel(layers, inputDim, opts = {}) {
  if (!Number.isInteger(inputDim) || inputDim < 1) {
    throw new Error('Input dimension must be a positive integer.');
  }
  if (!Array.isArray(layers)) throw new Error('Layers must be an array.');

  const seed = opts.seed ?? DEFAULT_SEED;
  const draw = seededRandom(seed);
  const params = [];
  let fanIn = inputDim;
  const copiedLayers = Array.from(layers, (layer) => {
    if (!layer || typeof layer !== 'object') throw new Error('Each layer must be an object.');
    const { type, out, rate } = layer;
    if (type === 'linear') {
      if (!Number.isInteger(out) || out < 1 || out > 512) {
        throw new Error('Linear output must be an integer from 1 to 512.');
      }
      if (layer.bias !== undefined && typeof layer.bias !== 'boolean') {
        throw new Error('Linear bias must be boolean.');
      }
      const stdDev = Math.sqrt(2 / fanIn);
      params.push({
        W: matrix(out, () => Array.from({ length: fanIn }, () => stdDev * normal(draw))),
        b: zeros(out),
        mW: matrix(out, () => zeros(fanIn)), mb: zeros(out),
        vW: matrix(out, () => zeros(fanIn)), vb: zeros(out),
        step: 0,
      });
      fanIn = out;
    } else if (type === 'dropout') {
      if (!Number.isFinite(rate) || rate < 0 || rate >= 1) {
        throw new Error('Dropout rate must be in [0, 1).');
      }
    } else if (!Object.hasOwn(activations, type)) {
      throw new Error(`Unknown layer type: ${String(type)}.`);
    }
    return { ...layer };
  });
  const random = seededRandom(seed);
  const model = {
    layers: copiedLayers, inputDim, outputDim: fanIn, seed, params, random,
    stopRequested: false,
    stop() { model.stopRequested = true; },
  };
  modelState.set(model, { random, active: null });
  return model;
}

function isFiniteVector(values) {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) return false;
  }
  return true;
}

function forward(model, input, dropoutDraw, trace) {
  if (!isFiniteVector(input)) throw new NumericalError('Inputs must be finite numbers.');
  let values = input;
  let paramIndex = 0;
  for (const layer of model.layers) {
    const previous = values;
    let index;
    let mask;
    switch (layer.type) {
      case 'linear': {
        index = paramIndex++;
        const { W, b } = model.params[index];
        values = W.map((row, i) => {
          let dot = layer.bias === false ? 0 : b[i];
          for (let j = 0; j < row.length; j++) dot += row[j] * previous[j];
          return dot;
        });
        break;
      }
      case 'dropout':
        if (dropoutDraw && layer.rate > 0) {
          const scale = 1 / (1 - layer.rate);
          mask = previous.map(() => dropoutDraw() < layer.rate ? 0 : scale);
          values = previous.map((value, i) => value * mask[i]);
        }
        break;
      default:
        values = previous.map(activations[layer.type].value);
    }
    if (!isFiniteVector(values)) throw new NumericalError('Forward pass produced non-finite activations or logits.');
    if (trace) trace.push({ layer, index, mask, input: previous, output: values });
  }
  return values;
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

function softmaxTerms(logits) {
  const max = logits[argmax(logits)];
  const exp = logits.map((logit) => Math.exp(logit - max));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return { max, exp, total };
}

function measure(logits, label, loss, batchCount) {
  if (loss === 'ce') {
    const { max, exp, total } = softmaxTerms(logits);
    const value = max - logits[label] + Math.log(total);
    const gradient = batchCount
      ? exp.map((term, i) => (term / total - Number(i === label)) / batchCount)
      : undefined;
    return { value, gradient, correct: argmax(logits) === label };
  }

  const width = logits.length;
  const target = Array.isArray(label)
    ? label
    : width === 1 ? [label] : logits.map((_, index) => Number(index === label));
  const residuals = logits.map((value, i) => value - target[i]);
  const value = residuals.reduce((sum, residual) => sum + (residual / width) * residual, 0);
  const gradient = batchCount
    ? residuals.map((residual) => (residual / width / batchCount) * 2)
    : undefined;
  const correct = width === 1 ? Math.abs(residuals[0]) < 0.5 : argmax(logits) === argmax(target);
  return { value, gradient, correct };
}

function accumulate(model, trace, gradient, sums) {
  let upstream = gradient;
  for (let i = trace.length - 1; i >= 0; i--) {
    const { layer, index, mask, input, output } = trace[i];
    if (!isFiniteVector(upstream)) throw new NumericalError('Backpropagation produced a non-finite gradient.');
    if (layer.type === 'linear') {
      const weights = model.params[index].W;
      const sum = sums[index];
      const next = i > 0 ? zeros(input.length) : null;
      for (let row = 0; row < weights.length; row++) {
        const delta = upstream[row];
        if (layer.bias !== false) sum.b[row] += delta;
        for (let col = 0; col < input.length; col++) {
          sum.W[row][col] += delta * input[col];
          if (next) next[col] += weights[row][col] * delta;
        }
      }
      upstream = next;
    } else if (mask) {
      upstream = upstream.map((delta, col) => delta * mask[col]);
    } else if (layer.type !== 'dropout') {
      const { slope } = activations[layer.type];
      upstream = upstream.map((delta, col) => delta * slope(input[col], output[col]));
    }
  }
}

function clippingScale(gradients, limit) {
  const rows = gradients.flatMap(({ W, b }) => [...W, b]);
  let largest = 0;
  for (const row of rows) {
    for (const value of row) largest = Math.max(largest, Math.abs(value));
  }
  if (!Number.isFinite(largest)) throw new NumericalError('Batch mean gradients are non-finite.');
  if (largest === 0) return (value) => value;

  // Compute the L2 norm in units of its largest component to avoid overflow.
  let squared = 0;
  for (const row of rows) {
    for (const value of row) squared += (value / largest) ** 2;
  }
  const normalized = Math.sqrt(squared);
  if (largest <= limit / normalized) return (value) => value;
  const factor = (limit / normalized) / largest;
  if (factor >= 2 ** -1022) return (value) => value * factor;
  return (value) => ((value / largest) / normalized) * limit;
}

function stageUpdates(model, sums, options) {
  const clip = clippingScale(sums, options.clip);
  const useAdam = options.optimizer === 'adam';
  const linearLayers = model.layers.filter(({ type }) => type === 'linear');
  return model.params.map((current, index) => {
    const { W, b, mW, mb, vW, vb } = current;
    const { W: weightGradient, b: biasGradient } = sums[index];
    const next = { ...current, W: W.map((row) => row.slice()) };
    const useBias = linearLayers[index].bias !== false;
    if (useBias) next.b = b.slice();
    if (useAdam) {
      next.step = current.step + 1;
      if (!Number.isSafeInteger(next.step) || next.step <= 0) {
        throw new NumericalError('Adam step is out of range.');
      }
      next.mW = mW.map((row) => row.slice());
      next.vW = vW.map((row) => row.slice());
      if (useBias) {
        next.mb = mb.slice();
        next.vb = vb.slice();
      }
    }
    const firstCorrection = 1 - BETA_1 ** next.step;
    const secondCorrection = 1 - BETA_2 ** next.step;

    function stage(values, first, second, gradients, col) {
      const g = clip(gradients[col]);
      let delta = g;
      if (useAdam) {
        const mean = BETA_1 * first[col] + (1 - BETA_1) * g;
        const variance = BETA_2 * second[col] + ((1 - BETA_2) * g) * g;
        const meanHat = mean / firstCorrection;
        const varianceHat = variance / secondCorrection;
        if (!Number.isFinite(meanHat) || !Number.isFinite(varianceHat) || varianceHat < 0) {
          throw new NumericalError('Adam produced a non-finite or invalid moment.');
        }
        first[col] = mean;
        second[col] = variance;
        delta = meanHat / (Math.sqrt(varianceHat) + ADAM_EPSILON);
      }
      const updated = values[col] - options.lr * delta;
      if (!Number.isFinite(updated)) throw new NumericalError('A staged parameter update is non-finite.');
      values[col] = updated;
    }

    for (let row = 0; row < W.length; row++) {
      if (useBias) stage(next.b, next.mb, next.vb, biasGradient, row);
      for (let col = 0; col < W[row].length; col++) {
        stage(next.W[row], next.mW[row], next.vW[row], weightGradient[row], col);
      }
    }
    return next;
  });
}

function validateRun(model, data, options) {
  for (const [name, value] of [['Epochs', options.epochs], ['Batch size', options.batchSize]]) {
    if (!Number.isSafeInteger(value) || value < 1) throw new Error(`${name} must be a positive integer.`);
  }
  for (const [name, value] of [['Learning rate', options.lr], ['Gradient clip', options.clip]]) {
    if (!Number.isFinite(value) || value <= 0) throw new Error(`${name} must be positive and finite.`);
  }
  if (!['sgd', 'adam'].includes(options.optimizer)) throw new Error('Optimizer must be sgd or adam.');
  if (!['ce', 'mse'].includes(options.loss)) throw new Error('Loss must be ce or mse.');

  for (const key of ['train', 'val']) {
    const { X, y } = data?.[key] ?? {};
    if (!Array.isArray(X) || !Array.isArray(y) || X.length === 0 || X.length !== y.length) {
      throw new Error(`${key} must have nonempty X and y arrays of the same length.`);
    }
    for (const row of X) {
      if (!Array.isArray(row) || row.length !== model.inputDim || !isFiniteVector(row)) {
        throw new Error(`${key} inputs must contain ${model.inputDim} finite numbers.`);
      }
    }
    for (const label of y) {
      const width = model.outputDim;
      const isIndex = Number.isInteger(label) && label >= 0 && label < width;
      let valid = isIndex;
      if (options.loss === 'mse') {
        if (Array.isArray(label)) valid = label.length === width && isFiniteVector(label);
        else if (width === 1) valid = Number.isFinite(label);
      }
      if (!valid) throw new Error(`${key} contains an invalid ${options.loss} label.`);
    }
  }
}

function verifyLoss(loss, context) {
  if (!Number.isFinite(loss)) throw new NumericalError(`${context} loss is non-finite.`);
}

function checkTrainLoss(loss) {
  verifyLoss(loss, 'Training');
  if (loss > LOSS_LIMIT) throw new NumericalError('Training loss exceeded 1e6.');
}

function runBatch(model, split, indices, start, end, options, draw) {
  const sum = model.params.map(({ W, b }) => ({ W: W.map((row) => zeros(row.length)), b: zeros(b.length) }));
  const count = end - start;
  let meanLoss = 0;
  for (let i = start; i < end; i++) {
    const index = indices[i];
    const trace = [];
    const logits = forward(model, split.X[index], draw, trace);
    const { value, gradient } = measure(logits, split.y[index], options.loss, count);
    meanLoss += value / count;
    checkTrainLoss(meanLoss);
    accumulate(model, trace, gradient, sum);
  }

  // All parameters and optimizer moments are checked before the first write.
  const staged = stageUpdates(model, sum, options);
  staged.forEach((param, index) => Object.assign(model.params[index], param));
}

function score(model, { X, y }, loss) {
  let mean = 0;
  let hits = 0;
  for (let i = 0; i < X.length; i++) {
    const { value, correct } = measure(forward(model, X[i]), y[i], loss);
    mean += value / X.length;
    hits += Number(correct);
  }
  return { mean, accuracy: hits / X.length };
}

function shuffle(count, draw) {
  const order = Array.from({ length: count }, (_, index) => index);
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(draw() * (i + 1));
    [order[j], order[i]] = [order[i], order[j]];
  }
  return order;
}

const yieldToPage = () => new Promise((resolve) => setTimeout(resolve, 0));

async function runTraining(model, data, options, onEpoch, state) {
  validateRun(model, data, options);
  const seed = options.seed ?? model.seed;
  const orderDraw = seededRandom(seed);
  const dropoutDraw = model.random === state.random
    ? seededRandom(seed ^ 0x9e3779b9)
    : () => model.random();
  const history = [];

  function finish(stopped, reason) {
    const latest = history.at(-1);
    const result = {
      history, epochsRun: history.length, stopped,
      finalTrainAcc: latest?.trainAcc ?? null,
      finalValAcc: latest?.valAcc ?? null,
    };
    if (stopped === 'diverged') Object.assign(result, { diverged: true, reason });
    return result;
  }

  for (let epoch = 1; epoch <= options.epochs; epoch++) {
    let entry;
    try {
      const indices = shuffle(data.train.X.length, orderDraw);
      for (let start = 0; start < indices.length; start += options.batchSize) {
        if (model.stopRequested) return finish('user');
        const end = Math.min(start + options.batchSize, indices.length);
        runBatch(model, data.train, indices, start, end, options, dropoutDraw);
        await yieldToPage();
      }
      if (model.stopRequested) return finish('user');

      const training = score(model, data.train, options.loss);
      checkTrainLoss(training.mean);
      const validation = score(model, data.val, options.loss);
      verifyLoss(validation.mean, 'Validation');
      entry = { epoch, trainLoss: training.mean, trainAcc: training.accuracy,
        valLoss: validation.mean, valAcc: validation.accuracy };
    } catch (error) {
      if (!(error instanceof NumericalError)) throw error;
      history.push({ epoch, trainLoss: NaN, trainAcc: 0, valLoss: NaN, valAcc: 0 });
      return finish('diverged', error.message);
    }
    history.push(entry);
    onEpoch?.(entry);
    if (model.stopRequested) return finish('user');
  }
  return finish(false);
}

export function train(model, data, opts = {}, onEpoch) {
  const state = modelState.get(model);
  if (!state || state.active) {
    const message = state ? 'This model is already training.' : 'Expected a model from createModel.';
    return Object.assign(Promise.reject(new Error(message)), { stop() {} });
  }

  const options = { epochs: 50, batchSize: 32, lr: 0.05, optimizer: 'adam', loss: 'ce', clip: 5, ...opts };
  const token = {};
  state.active = token;
  model.stopRequested = false;
  const promise = runTraining(model, data, options, onEpoch, state).finally(() => { state.active = null; });
  promise.stop = () => {
    if (state.active === token) model.stop();
  };
  return promise;
}

export function predict(model, x) {
  if (!Array.isArray(x) || x.length !== model.inputDim) {
    throw new Error(`Prediction requires an array of length ${model.inputDim}.`);
  }
  const logits = forward(model, x);
  if (logits.length === 1) {
    const probability = sigmoid(logits[0]);
    return { class: Number(probability >= 0.5), probs: [1 - probability, probability] };
  }
  const { exp, total } = softmaxTerms(logits);
  const probs = exp.map((value) => value / total);
  if (!isFiniteVector(probs)) throw new NumericalError('Prediction produced non-finite probabilities.');
  return { class: argmax(probs), probs };
}

export function decisionGrid(model, bounds, n = 24) {
  if (model.inputDim !== 2) throw new Error('Decision grids require a 2D model.');
  if (!Number.isSafeInteger(n) || n < 1) throw new Error('Grid size must be a positive integer.');
  const { xMin, xMax, yMin, yMax } = bounds ?? {};
  if (![xMin, xMax, yMin, yMax].every(Number.isFinite)) {
    throw new Error('Grid requires finite xMin, xMax, yMin, and yMax bounds.');
  }
  const coordinate = (start, end, index) => {
    const t = n === 1 ? 0.5 : index / (n - 1);
    return (1 - t) * start + t * end;
  };
  return matrix(n, (_, row) => matrix(n, (_, col) => predict(model, [
    coordinate(xMin, xMax, col), coordinate(yMax, yMin, row),
  ]).class));
}
