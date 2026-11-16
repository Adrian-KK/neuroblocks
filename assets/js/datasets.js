const cornerCoordinates = [[0, 0], [0, 1], [1, 0], [1, 1]];
const clusterCenters = [
  [5.0, 3.4, 1.5, 0.2],
  [5.9, 2.8, 4.3, 1.3],
  [6.7, 3.0, 5.6, 2.1],
];

export function mulberry32(seed) {
  let cursor = seed | 0;
  return () => {
    cursor = (cursor + 0x6d2b79f5) | 0;
    const mixed = Math.imul(cursor ^ (cursor >>> 15), 1 | cursor);
    const scrambled = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((scrambled ^ (scrambled >>> 14)) >>> 0) / 2 ** 32;
  };
}

function gaussian(draw) {
  let radiusDraw = draw();
  while (radiusDraw === 0) radiusDraw = draw();
  const angle = 2 * Math.PI * draw();
  return Math.sqrt(-2 * Math.log(radiusDraw)) * Math.cos(angle);
}

function buildDataset(id, name, inputDim, numClasses, count, seed, sample) {
  const draw = mulberry32(seed);
  const rows = Array.from({ length: count }, (_, index) => sample(index, draw));
  for (let remaining = rows.length; remaining > 1; remaining--) {
    const pick = Math.floor(remaining * draw());
    [rows[remaining - 1], rows[pick]] = [rows[pick], rows[remaining - 1]];
  }

  const cutoff = count * 0.8;
  function split(rows) {
    return {
      // Store precision beyond the generator's noise scale, consistently across JS engines.
      X: rows.map(([features]) => features.map((value) => Number(value.toFixed(10)))),
      y: rows.map(([, label]) => label),
    };
  }

  return {
    id, name, inputDim, numClasses, plot2d: inputDim === 2,
    train: split(rows.slice(0, cutoff)),
    val: split(rows.slice(cutoff)),
  };
}

function freezeTree(value) {
  if (value && typeof value === 'object') {
    Object.values(value).forEach(freezeTree);
    Object.freeze(value);
  }
  return value;
}

export const DATASETS = freezeTree({
  xor: buildDataset('xor', 'XOR', 2, 2, 250, 42, (index, draw) => {
    const corner = cornerCoordinates[index % cornerCoordinates.length];
    return [corner.map((coordinate) => coordinate + 0.1 * gaussian(draw)), corner[0] ^ corner[1]];
  }),
  moons: buildDataset('moons', 'Two Moons', 2, 2, 250, 7, (index, draw) => {
    const label = index % 2;
    const angle = Math.PI * draw();
    const x = Math.cos(angle);
    const y = Math.sin(angle);
    const center = label === 0 ? [x, y] : [1 - x, 0.5 - y];
    return [center.map((coordinate) => coordinate + 0.1 * gaussian(draw)), label];
  }),
  tabular: buildDataset('tabular', 'Tabular', 4, 3, 150, 123, (index, draw) => {
    const label = index % clusterCenters.length;
    return [clusterCenters[label].map((mean) => mean + 0.5 * gaussian(draw)), label];
  }),
});

export function getDataset(id) {
  if (!Object.hasOwn(DATASETS, id)) throw new Error(`Unknown dataset: ${String(id)}`);
  const copySplit = ({ X, y }) => ({ X: X.map((row) => row.slice()), y: y.slice() });
  const { train, val, ...metadata } = DATASETS[id];
  return { ...metadata, train: copySplit(train), val: copySplit(val) };
}

export function listDatasets() {
  return Object.values(DATASETS).map(({ id, name, inputDim, numClasses, plot2d }) => (
    { id, name, inputDim, numClasses, plot2d }
  ));
}
