import { validateDesign } from './design.mjs';
import { uniqueMuscles } from './core.mjs';

const SCHEMA = 'evolution-lab-network-v1';
const MAX_FILE_SIZE = 2_000_000;

export function networkLayers(design, hiddenLayers = [10]) {
  const validDesign = validateDesign(design);
  if (!Array.isArray(hiddenLayers) || hiddenLayers.length > 4
    || !hiddenLayers.every(size => Number.isInteger(size) && size >= 1 && size <= 64)) {
    throw new RangeError('Hidden layers must contain up to four sizes from 1 to 64');
  }
  const muscles = uniqueMuscles(validDesign.muscles.map(muscle => ({ userId: muscle.userID ?? '' })));
  return [11, ...hiddenLayers, muscles.count + 1];
}

function validateNetwork(layers, weights, design) {
  const expected = networkLayers(design, layers?.slice(1, -1));
  if (!Array.isArray(layers) || layers.length !== expected.length
    || layers.some((size, index) => size !== expected[index])) {
    throw new TypeError('Network dimensions do not match this creature and its sensors');
  }
  if (!Array.isArray(weights)) throw new TypeError('Network weights must be an array');
  const count = layers.slice(0, -1).reduce((sum, size, index) => sum + size * layers[index + 1], 0);
  if (weights.length !== count || !weights.every(Number.isFinite)) {
    throw new TypeError('Network weights are invalid or have the wrong size');
  }
  const typedWeights = Float32Array.from(weights);
  if (!typedWeights.every(Number.isFinite)) throw new TypeError('Network weights exceed supported numeric range');
  return { layers: [...layers], weights: typedWeights };
}

export function parseNetwork(text, design) {
  if (typeof text !== 'string' || text.length > MAX_FILE_SIZE) {
    throw new RangeError('Network file exceeds 2 MB');
  }
  const document = JSON.parse(text);
  if (!document || typeof document !== 'object' || Array.isArray(document)
    || Object.keys(document).some(key => !['schema', 'layers', 'weights'].includes(key))
    || document.schema !== SCHEMA) {
    throw new TypeError('Unsupported neural network file');
  }
  return validateNetwork(document.layers, document.weights, design);
}

export function serializeNetwork(layers, weights, design) {
  const network = validateNetwork(layers, Array.from(weights), design);
  return JSON.stringify({ schema: SCHEMA, layers: network.layers, weights: [...network.weights] }, null, 2);
}
