import assert from 'node:assert/strict';
import { refinePolicy } from './reinforcement.mjs';

const baseline = { unclampedFitness: 0.2, fitness: 0.2 };
const monotonicTrainer = {
  async evaluateGenomes(genomes) {
    return genomes.map(weights => ({ unclampedFitness: weights[0], fitness: weights[0] }));
  },
};

const original = Float32Array.of(0.2, -0.4);
const refined = await refinePolicy(monotonicTrainer, original, baseline, {
  learningRate: 0.03, episodes: 4, seed: 27,
});
assert.equal(refined.improved, true);
assert.ok(refined.weights[0] > original[0]);
assert.deepEqual(original, Float32Array.of(0.2, -0.4));

const flatTrainer = {
  async evaluateGenomes(genomes) {
    return genomes.map(() => ({ unclampedFitness: 0, fitness: 0 }));
  },
};
const flat = await refinePolicy(flatTrainer, original, { unclampedFitness: 0, fitness: 0 });
assert.equal(flat.improved, false);
assert.deepEqual(flat.weights, original);

await assert.rejects(() => refinePolicy(monotonicTrainer, [0.2], baseline), /Float32Array/);
await assert.rejects(() => refinePolicy(monotonicTrainer, original, baseline, { learningRate: 1 }), /Learning rate/);
await assert.rejects(() => refinePolicy(monotonicTrainer, original, baseline, { episodes: 0 }), /episode pairs/);
console.log('5 reinforcement policy-search tests passed.');
