import assert from 'node:assert/strict';
import { exampleDesign } from './design.mjs';
import { networkLayers, parseNetwork, serializeNetwork } from './network-format.mjs';

const design = exampleDesign();
const layers = networkLayers(design, [3]);
const weights = Float32Array.from({ length: 39 }, (_, index) => index / 10);
const source = serializeNetwork(layers, weights, design);
const parsed = parseNetwork(source, design);

assert.deepEqual(parsed.layers, [11, 3, 2]);
assert.deepEqual(parsed.weights, weights);
assert.throws(() => parseNetwork(JSON.stringify({
  schema: 'evolution-lab-network-v1', layers: [11, 3, 1], weights: Array(36).fill(0),
}), design), /dimensions/);
assert.throws(() => parseNetwork(JSON.stringify({
  schema: 'evolution-lab-network-v1', layers, weights: Array(39).fill('invalid'),
}), design), /weights/);
assert.throws(() => parseNetwork(JSON.stringify({
  schema: 'evolution-lab-network-v1', layers, weights: Array(39).fill(0), extra: true,
}), design), /Unsupported/);
assert.throws(() => networkLayers(design, [0]), /Hidden layers/);
console.log('5 neural-network format tests passed.');
