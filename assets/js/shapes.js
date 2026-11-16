const activationTypes = new Set(['relu', 'sigmoid', 'tanh']);

function isBlock(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function idOf(block) {
  const id = block?.id;
  return typeof id === 'string' && id.trim().length > 0 ? id : null;
}

export function inferShapes(blocks, inputDim, numClasses) {
  const shapes = new Map();
  const errors = [];
  const warnings = [];
  const error = (nodeId, code, msg, msgZh, data) => errors.push({ nodeId, code, msg, msgZh, ...data });
  const warn = (nodeId, code, msg, msgZh, data) => warnings.push({ nodeId, code, msg, msgZh, ...data });
  const result = { shapes, errors, warnings };

  if (!Array.isArray(blocks)) {
    errors.push({ nodeId: null, msg: 'Blocks must be an array.', msgZh: '积木必须以数组提供。' });
    return result;
  }

  const chain = blocks.filter(isBlock);
  const output = chain.find(({ type }) => type === 'output');
  const lastLinear = chain.findLast(({ type }) => type === 'linear');
  if (!chain.some(({ type }) => type === 'input')) {
    error(idOf(blocks[0]), 'missing-input', 'An input block is required.', '需要添加输入积木。');
  }
  if (!output) error(null, 'missing-output', 'An output block is required.', '需要添加输出积木。');
  if (!lastLinear) error(null, 'missing-linear', 'At least one linear layer is required.', '至少需要添加一个线性层。');
  if (!chain.some(({ type }) => activationTypes.has(type))) {
    warn(null, 'no-activation', 'The chain has no activation function.', '网络中没有激活函数。');
  }

  const ids = new Set();
  let width;
  for (let index = 0; index < blocks.length; index++) {
    const block = blocks[index];
    if (!isBlock(block)) {
      error(null, 'block-not-object', 'Each block must be an object.', '每个积木都必须是对象。', { index });
      width = undefined;
      continue;
    }

    const id = idOf(block);
    const repeated = ids.has(id);
    if (id === null) {
      error(null, 'missing-id', 'Each block needs a nonempty string ID.', '每个积木都需要非空字符串 ID。', { index });
    } else if (repeated) {
      error(id, 'duplicate-id', `Duplicate block ID: ${id}.`, `积木 ID 重复：${id}。`, { duplicateId: id });
      shapes.delete(id);
    } else {
      ids.add(id);
    }

    switch (block.type) {
      case 'input': {
        if (index !== 0) error(id, 'input-not-first', 'Input must be first.', '输入积木必须位于首位。', { index });
        const declared = Object.hasOwn(block, 'inputDim') ? block.inputDim : inputDim;
        if (Array.isArray(declared) || Array.isArray(inputDim)) {
          error(id, 'multidim-input', 'Multidimensional input requires flattening first.', '多维输入需先展平。',
            { declared, expected: inputDim });
        } else if (!Number.isInteger(declared) || declared < 1) {
          error(id, 'input-dim-invalid', 'Input dimension must be a positive integer.', '输入维度必须是正整数。',
            { value: declared });
        } else if (declared !== inputDim) {
          error(id, 'input-dim-mismatch', `Input width ${declared} must match the dataset input dimension ${inputDim}.`,
            `输入宽度 ${declared} 必须与数据集的输入维度 ${inputDim} 一致。`, { declared, expected: inputDim });
        } else if (index === 0) {
          width = declared;
        }
        break;
      }
      case 'linear':
        if (Object.hasOwn(block, 'bias') && typeof block.bias !== 'boolean') {
          error(id, 'linear-bias-invalid', 'Linear bias must be boolean.', '线性层的偏置开关必须是布尔值。',
            { value: block.bias });
        }
        if (blocks[index - 1]?.type === 'linear') {
          warn(id, 'consecutive-linears', 'Consecutive linear blocks have no activation between them.',
            '相邻的线性层之间没有激活函数。', { previousId: idOf(blocks[index - 1]) });
        }
        if (!Number.isInteger(block.out) || block.out < 1 || block.out > 512) {
          error(id, 'linear-out-range', 'Linear output must be an integer from 1 to 512.',
            '线性层的输出宽度必须为 1 到 512 的整数。', { value: block.out });
          width = undefined;
        } else if (width !== undefined) {
          width = block.out;
        }
        break;
      case 'dropout':
        if (!Number.isFinite(block.rate) || block.rate < 0 || block.rate >= 1) {
          error(id, 'dropout-rate-range', 'Dropout rate must be in [0, 1).', 'Dropout 比率必须在 [0, 1) 内。',
            { value: block.rate });
        } else if (block.rate > 0.5) {
          warn(id, 'dropout-high', 'Dropout rate is above 0.5.', 'Dropout 比率高于 0.5。', { rate: block.rate });
        }
        break;
      case 'output':
        if (index !== blocks.length - 1) {
          error(id, 'output-not-last', 'Output must be last.', '输出积木必须位于末位。', { index });
        }
        if (Object.hasOwn(block, 'task') && !['classification', 'regression'].includes(block.task)) {
          error(id, 'output-task-invalid', 'Output task must be classification or regression.',
            '输出任务必须为分类或回归。', { value: block.task });
        }
        if (Object.hasOwn(block, 'numClasses') && block.numClasses !== numClasses) {
          error(id, 'output-classes-mismatch', 'Output classes must match the dataset.', '输出类别数必须与数据集一致。',
            { declared: block.numClasses, expected: numClasses });
        }
        break;
      default:
        if (!activationTypes.has(block.type)) {
          error(id, 'unknown-block', 'Unknown block type.', '未知的积木类型。', { value: block.type });
          width = undefined;
        }
    }
    if (id !== null && !repeated) shapes.set(id, width === undefined ? '?' : String(width));
  }

  const requiredWidth = output?.task === 'regression' ? 1 : numClasses;
  if (output && lastLinear && Number.isInteger(lastLinear.out) && lastLinear.out !== requiredWidth) {
    errors.push({ nodeId: idOf(output), code: 'final-width-mismatch',
      requiredWidth, lastOut: lastLinear.out,
      msg: `Final layer outputs ${lastLinear.out} features but the dataset needs ${requiredWidth}.`,
      msgZh: `最后一层的输出宽度为 ${lastLinear.out}，数据集需要 ${requiredWidth}。` });
  }
  return result;
}

export function validateBlocks(blocks, inputDim, numClasses) {
  const { errors, warnings } = inferShapes(blocks, inputDim, numClasses);
  return { valid: errors.length === 0, errors, warnings };
}
