import { createRandom } from './genetics.mjs';

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

export async function refinePolicy(trainer, weights, baselineStats, {
  learningRate = 0.03,
  episodes = 4,
  noiseScale = 0.1,
  seed = 1,
  yieldControl,
} = {}) {
  if (!trainer || typeof trainer.evaluateGenomes !== 'function') {
    throw new TypeError('An initialized creature trainer is required');
  }
  if (!(weights instanceof Float32Array) || weights.length === 0 || !weights.every(Number.isFinite)) {
    throw new TypeError('Finite Float32Array policy weights are required');
  }
  if (!baselineStats || !Number.isFinite(baselineStats.unclampedFitness)) {
    throw new TypeError('Finite baseline episode statistics are required');
  }
  if (!Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 0.2) {
    throw new RangeError('Learning rate must be in (0, 0.2]');
  }
  if (!Number.isInteger(episodes) || episodes < 1 || episodes > 16) {
    throw new RangeError('Policy-search episode pairs must be from 1 to 16');
  }
  if (!Number.isFinite(noiseScale) || noiseScale <= 0 || noiseScale > 1) {
    throw new RangeError('Noise scale must be in (0, 1]');
  }
  const rng = createRandom(seed);
  const perturbations = [];
  const noises = [];
  for (let episode = 0; episode < episodes; episode++) {
    const noise = Float32Array.from(weights, () => rng.gaussian());
    const positive = new Float32Array(weights.length);
    const negative = new Float32Array(weights.length);
    for (let i = 0; i < weights.length; i++) {
      positive[i] = weights[i] + noiseScale * noise[i];
      negative[i] = weights[i] - noiseScale * noise[i];
    }
    noises.push(noise);
    perturbations.push(positive, negative);
  }
  const sampledStats = await trainer.evaluateGenomes(perturbations, { yieldControl });
  if (!Array.isArray(sampledStats) || sampledStats.length !== perturbations.length
    || sampledStats.some(stats => !stats || !Number.isFinite(stats.unclampedFitness))) {
    throw new TypeError('Policy evaluation returned invalid episode statistics');
  }
  const rewards = sampledStats.map(stats => stats.unclampedFitness);
  const mean = rewards.reduce((sum, reward) => sum + reward, 0) / rewards.length;
  const variance = rewards.reduce((sum, reward) => sum + (reward - mean) ** 2, 0) / rewards.length;
  const deviation = Math.sqrt(variance);
  if (deviation < 1e-8) {
    return {
      weights: weights.slice(),
      stats: baselineStats,
      improved: false,
      rewardBefore: baselineStats.unclampedFitness,
      rewardAfter: baselineStats.unclampedFitness,
      episodes,
    };
  }

  const gradient = new Float64Array(weights.length);
  for (let episode = 0; episode < episodes; episode++) {
    const positiveReward = clamp((rewards[episode * 2] - mean) / deviation, -3, 3);
    const negativeReward = clamp((rewards[episode * 2 + 1] - mean) / deviation, -3, 3);
    for (let i = 0; i < weights.length; i++) {
      gradient[i] += (positiveReward - negativeReward) * noises[episode][i];
    }
  }
  const updated = new Float32Array(weights.length);
  for (let i = 0; i < weights.length; i++) {
    const direction = gradient[i] / (2 * episodes * noiseScale);
    updated[i] = clamp(weights[i] + learningRate * direction, -3, 3);
  }

  const [candidateStats] = await trainer.evaluateGenomes([updated], { yieldControl });
  if (!candidateStats || !Number.isFinite(candidateStats.unclampedFitness)) {
    throw new TypeError('Updated policy evaluation returned invalid episode statistics');
  }
  const improved = candidateStats.unclampedFitness > baselineStats.unclampedFitness;
  return {
    weights: improved ? updated : weights.slice(),
    stats: improved ? candidateStats : baselineStats,
    improved,
    rewardBefore: baselineStats.unclampedFitness,
    rewardAfter: improved ? candidateStats.unclampedFitness : baselineStats.unclampedFitness,
    episodes,
  };
}
