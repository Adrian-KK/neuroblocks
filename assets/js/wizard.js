// Infer the model-building wizard step from the current canvas.
import { validateBlocks } from './shapes.js';

const steps = ['input', 'hidden', 'activation', 'dropout', 'readout', 'output', 'done'];
const dropoutStep = steps.indexOf('dropout');
const activationTypes = ['relu', 'sigmoid', 'tanh'];
const allowedTypesByStep = [['input'], ['linear'], activationTypes, ['dropout'], ['linear'], ['output'], []];

function wizardState(stepIndex, readoutMismatch = false) {
  return {
    stepId: steps[stepIndex],
    stepIndex,
    allowedTypes: [...allowedTypesByStep[stepIndex]],
    skippable: stepIndex === dropoutStep,
    readoutMismatch,
    complete: stepIndex === 6,
  };
}

export function getWizardState(blocks, inputDim, numClasses, { dropoutSkipped = false } = {}) {
  const inputIndex = blocks.findIndex((block) => block.type === 'input');
  if (inputIndex === -1) return wizardState(0);
  const hiddenIndex = blocks.findIndex((block, index) => index > inputIndex && block.type === 'linear');
  if (hiddenIndex === -1) return wizardState(1);
  const activationIndex = blocks.findIndex((block, index) => index > hiddenIndex && activationTypes.includes(block.type));
  if (activationIndex === -1) return wizardState(2);

  const dropoutIndex = blocks.findIndex((block, index) => index > activationIndex && block.type === 'dropout');
  const readoutStart = Math.max(activationIndex, dropoutIndex);
  const readout = blocks.find((block, index) => index > readoutStart && block.type === 'linear');
  if (dropoutIndex === -1 && !dropoutSkipped && !readout) return wizardState(3);
  if (!readout || readout.out !== numClasses) return wizardState(4, Boolean(readout));
  if (blocks.some((block) => block.type === 'output') && validateBlocks(blocks, inputDim, numClasses).valid) {
    return wizardState(6);
  }
  return wizardState(5);
}

export function canAdvanceWizard(view, progress) {
  return view === dropoutStep || progress > view;
}

export function canSkipWizard(view, running, abRunning) {
  return view === dropoutStep && !running && !abRunning;
}

export function notYetNudge(clickedType, allowedTypes, lang, t, blockName) {
  const clicked = blockName(clickedType);
  const options = new Intl.ListFormat(lang).format(allowedTypes.map(blockName));
  return t('wizard.notYet', { clicked, blocks: options });
}

export function getRecommendations(inputDim, numClasses) {
  return { hiddenLinearOut: 8, readoutOut: numClasses, dropoutRate: 0.5, lr: 0.01, epochs: 100, batchSize: 32 };
}

// 清空纯逻辑，供 UI 与测试共用。
export function clearCanvasState({ blocks, training }) {
  return { blocks: [], training: null };
}
