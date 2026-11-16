const activationTypes = new Set(['relu', 'sigmoid', 'tanh']);
const recentCount = 10;
const tolerance = 4 * Number.EPSILON;

function mean(values) {
  return values.reduce((total, value) => total + value / values.length, 0);
}

function rateFix(lr, multiplier, fallback) {
  const hasRate = Number.isFinite(lr) && lr > 0;
  return {
    label: multiplier < 1 ? 'Lower learning rate ×0.1' : 'Raise learning rate ×5',
    apply: { action: 'setLr', value: hasRate ? lr * multiplier : fallback },
  };
}

function divergence(history, recent) {
  const invalid = history.findIndex((epoch) => !Number.isFinite(epoch?.trainLoss)
    || !Number.isFinite(epoch?.valLoss));
  if (invalid >= 0) {
    return `Loss became non-finite at epoch ${history[invalid]?.epoch ?? invalid + 1}.`;
  }

  if (recent.length < 2) return null;
  const latest = recent.at(-1);
  const earlier = recent.slice(0, -1).map(({ trainLoss }) => trainLoss);
  const low = Math.min(...earlier);
  const peak = Math.max(...earlier);
  const recovered = latest.trainLoss < peak * 0.2 && latest.trainAcc >= 0.9 && latest.valAcc >= 0.9;
  if (!recovered && latest.trainLoss >= 10 && latest.trainLoss / 5 > low) {
    return `Train loss rose from ${low.toPrecision(3)} to ${latest.trainLoss.toPrecision(3)}.`;
  }
  return null;
}

function oscillates(losses, average) {
  const scale = Math.max(...losses);
  if (!(scale > 0)) return false;
  const normalized = losses.map((loss) => loss / scale);
  const steps = normalized.slice(1).map((loss, i) => loss - normalized[i]);
  const up = steps.reduce((total, step) => total + Math.max(0, step), 0);
  const down = steps.reduce((total, step) => total + Math.max(0, -step), 0);
  const travel = up + down;
  if (Math.min(up, down) < travel * 0.25 || up / steps.length < 0.05 * (average / scale)) return false;

  const floor = Math.max(0.01 * (average / scale), 0.1 * Math.abs(up - down) / steps.length);
  let changes = 0;
  let direction = 0;
  for (const step of steps) {
    if (Math.abs(step) <= floor) continue;
    const next = Math.sign(step);
    if (direction && direction !== next) changes++;
    direction = next;
  }
  return changes >= 3;
}

export function diagnose(history, model, dataset, opts = {}) {
  const epochs = Array.isArray(history) ? history : [];
  const recent = epochs.slice(-recentCount);
  const layers = Array.isArray(model?.layers) ? model.layers : [];
  const missingActivation = layers.some((layer) => layer?.type === 'linear')
    && !layers.some((layer) => activationTypes.has(layer?.type));
  const { lr, loss = 'ce' } = opts ?? {};
  const lower = () => rateFix(lr, 0.1, 0.005);
  const diagnoses = [];

  const runaway = divergence(epochs, recent);
  if (runaway) {
    diagnoses.push({
      code: 'diverged', title: 'Loss diverged',
      detail: `${runaway} Try reducing the learning rate from this run.`,
      fix: lower(),
    });
  }
  if (missingActivation) {
    diagnoses.push({
      code: 'no-nonlinearity', title: 'No activation function',
      detail: 'The network is linear and cannot learn a nonlinear boundary such as XOR.',
      fix: { label: 'Add ReLU after the first Linear', apply: { action: 'addActivation' } },
    });
  }
  if (runaway || !model || !dataset) return diagnoses;

  const hasFullWindow = recent.length === recentCount;
  const losses = recent.map(({ trainLoss }) => trainLoss);
  const earlyLoss = mean(losses.slice(0, 3));
  const lateLoss = mean(losses.slice(-3));
  const stableLoss = hasFullWindow
    && Math.abs(earlyLoss - lateLoss) <= 0.05 * earlyLoss
    && Math.max(...losses) - Math.min(...losses) <= 0.1 * earlyLoss;
  const earlyTrainAcc = mean(recent.slice(0, 3).map(({ trainAcc }) => trainAcc));
  const lateTrainAcc = mean(recent.slice(-3).map(({ trainAcc }) => trainAcc));
  const decliningSteps = losses.slice(1).filter((value, i) => losses[i] - value > tolerance).length;
  const improvingLoss = earlyLoss - lateLoss > 0.01 * earlyLoss
    || (earlyLoss - lateLoss > tolerance && decliningSteps >= 6);
  const stuck = stableLoss && loss === 'ce' && dataset.numClasses === 2
    && recent.every(({ trainLoss, trainAcc }) => Math.abs(trainLoss - Math.LN2) <= 0.06 && trainAcc <= 0.6)
    && !improvingLoss
    && lateTrainAcc - earlyTrainAcc <= 0.01 + tolerance;

  if (stuck) {
    diagnoses.push({
      code: 'stuck-majority', title: 'Stuck guessing one class',
      detail: 'For ten epochs, cross-entropy stayed near 0.69 and train accuracy stayed at or below 60%.',
      fix: lower(),
    });
  } else if (stableLoss && lateLoss <= earlyLoss && !missingActivation && epochs.at(-1).trainAcc < 0.9) {
    diagnoses.push({
      code: 'flat-loss', title: 'Training loss barely moved',
      detail: 'Training loss has stalled over the last ten epochs. A larger learning rate may help.',
      fix: rateFix(lr, 5, 0.05),
    });
  }

  const gaps = recent.slice(-5);
  if (gaps.length === 5 && gaps.every(({ trainAcc, valAcc }) => trainAcc >= 0.9
      && trainAcc - valAcc >= 0.15 - tolerance)) {
    diagnoses.push({
      code: 'overfit', title: 'Overfitting',
      detail: 'Train accuracy was at least 90% and led validation accuracy by at least 15 points for five epochs.',
      fix: { label: 'Insert Dropout (0.3)', apply: { action: 'insertDropout', rate: 0.3 } },
    });
  }

  if (epochs.length >= 15) {
    const values = recent.map(({ valAcc }) => valAcc);
    const earlier = mean(values.slice(0, 5));
    const latest = mean(values.slice(5));
    if (latest < 0.99 && Math.abs(latest - earlier) <= 0.01 + tolerance
        && Math.max(...values) - Math.min(...values) <= 0.02 + tolerance) {
      diagnoses.push({
        code: 'plateau', title: 'Validation accuracy has plateaued',
        detail: 'Validation accuracy has remained steady over the last ten epochs.',
        fix: { label: 'Stop training', apply: { action: 'stop' } },
      });
    }
  }

  if (hasFullWindow && !stableLoss && oscillates(losses, mean(losses))) {
    diagnoses.push({
      code: 'oscillating', title: 'Loss is oscillating',
      detail: 'Recent training loss repeatedly swings upward and downward. The learning rate may be too high.',
      fix: lower(),
    });
  }

  return diagnoses.slice(0, 3);
}
