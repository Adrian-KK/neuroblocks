export function validateTrainingOptions({ lr, epochs, batchSize, optimizer }) {
  if (!Number.isFinite(lr) || lr <= 0 || lr > 10) {
    return {
      code: 'bad-lr',
      msg: 'Learning rate must be greater than 0 and at most 10.',
      msgZh: '学习率必须大于 0 且不超过 10。',
      fix: { field: 'lr', value: 0.1 },
    };
  }
  if (!Number.isInteger(epochs) || epochs < 1) {
    return {
      code: 'bad-epochs',
      msg: 'Epochs must be a positive integer.',
      msgZh: '轮数必须是正整数。',
      fix: { field: 'epochs', value: 60 },
    };
  }
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    return {
      code: 'bad-batch-size',
      msg: 'Batch size must be a positive integer.',
      msgZh: '批量大小必须是正整数。',
      fix: { field: 'batchSize', value: 16 },
    };
  }
  return null;
}
