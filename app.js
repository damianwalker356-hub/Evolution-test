"use strict";

(() => {
  const INPUTS = 8;
  const OUTPUTS = 2;
  const MAX_HIDDEN_LAYERS = 4;
  const MAX_NODES = 12;
  const TIME_STEP = 1 / 60;
  const TRIAL_LENGTH = 8;
  const canvas = document.querySelector("#simulation");
  const context = canvas.getContext("2d");
  const layerControls = document.querySelector("#layer-controls");

  const state = {
    body: { legLength: 1.2, bodySize: 1, muscleStrength: 1 },
    layers: [6],
    populationSize: 18,
    mutationRate: 0.18,
    learningStrategy: "hybrid",
    learningRate: 0.2,
    rlEpisodes: 4,
    latestRLReturn: null,
    generation: 1,
    generationCaption: "Ready to evolve",
    population: [],
    champion: null,
    championFitness: null,
    championDistance: null,
    results: [],
    averageDistance: null,
    trial: null,
    elapsed: 0,
    playing: true,
    evolving: false,
    autoEvolve: false,
    lastFrame: 0,
    accumulator: 0,
    cameraX: 0,
  };

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const randomWeight = () => (Math.random() * 2 - 1) * 0.85;
  const formatDistance = value => `${Math.max(0, value).toFixed(1)} m`;

  function makeNetwork() {
    const sizes = [INPUTS, ...state.layers, OUTPUTS];
    return {
      sizes,
      weights: sizes.slice(1).map((count, layer) =>
        Array.from({ length: count }, () =>
          Array.from({ length: sizes[layer] + 1 }, randomWeight)
        )
      ),
    };
  }

  function cloneNetwork(network) {
    return { sizes: [...network.sizes], weights: network.weights.map(layer => layer.map(node => [...node])) };
  }

  function forward(network, inputs) {
    let values = inputs;
    for (const layer of network.weights) {
      values = layer.map(weights => {
        let sum = weights[weights.length - 1];
        for (let i = 0; i < values.length; i++) sum += values[i] * weights[i];
        return Math.tanh(sum);
      });
    }
    return values;
  }

  function forwardWithCache(network, inputs) {
    const activations = [inputs];
    let values = inputs;
    for (const layer of network.weights) {
      values = layer.map(weights => {
        let sum = weights[weights.length - 1];
        for (let i = 0; i < values.length; i++) sum += values[i] * weights[i];
        return Math.tanh(sum);
      });
      activations.push(values);
    }
    return { output: values, activations };
  }

  function initialTrial() {
    return { x: 0, vx: 0, bodyAngle: 0, bodyVelocity: 0, hip: [0.03, -0.03], hipVelocity: [0, 0], time: 0 };
  }

  function readSensors(trial) {
    return [
      clamp(trial.bodyAngle, -1.5, 1.5),
      clamp(trial.bodyVelocity, -4, 4) / 4,
      Math.sin(trial.hip[0]),
      Math.sin(trial.hip[1]),
      clamp(trial.hipVelocity[0], -6, 6) / 6,
      clamp(trial.hipVelocity[1], -6, 6) / 6,
      clamp(trial.vx, -4, 4) / 4,
      Math.sin(trial.time * Math.PI * 2 / 1.7),
    ];
  }

  function physicsStep(trial, network, dt, chosenActions = null) {
    const actions = chosenActions ?? forward(network, readSensors(trial));
    const legLength = state.body.legLength;
    const height = legLength * 1.08;
    const mass = state.body.bodySize;
    const forces = [0, 0];

    for (let i = 0; i < 2; i++) {
      const target = actions[i] * 0.82;
      const torque = clamp((target - trial.hip[i]) * 8 - trial.hipVelocity[i] * 2.4, -8, 8) * state.body.muscleStrength;
      trial.hipVelocity[i] += torque * dt;
      trial.hipVelocity[i] *= 0.994;
      trial.hip[i] = clamp(trial.hip[i] + trial.hipVelocity[i] * dt, -1.18, 1.18);

      const footX = trial.x + (i === 0 ? -0.12 : 0.12) + legLength * Math.sin(trial.hip[i]);
      const footY = height - legLength * Math.cos(trial.hip[i]);
      const ground = Math.sin(footX * 1.6) * 0.025 + Math.sin(footX * 0.45) * 0.035;
      if (footY <= ground + 0.045 && Math.cos(trial.hip[i]) > 0.2) {
        forces[i] = torque / Math.max(0.35, legLength * Math.cos(trial.hip[i]));
      }
    }

    trial.vx += ((forces[0] + forces[1]) / mass - trial.vx * 0.6) * dt;
    trial.vx = clamp(trial.vx, -2.5, 3.5);
    trial.x += trial.vx * dt;
    trial.bodyVelocity += ((forces[1] - forces[0]) * 0.07 - trial.bodyAngle * 1.8 - trial.bodyVelocity * 0.8) * dt;
    trial.bodyAngle = clamp(trial.bodyAngle + trial.bodyVelocity * dt, -1.5, 1.5);
    trial.time += dt;
    return Math.abs(trial.bodyAngle) > 1.35;
  }

  function evaluate(network) {
    const trial = initialTrial();
    let fallen = false;
    let stabilityPenalty = 0;
    const steps = Math.round(TRIAL_LENGTH / TIME_STEP);
    for (let i = 0; i < steps; i++) {
      fallen = physicsStep(trial, network, TIME_STEP);
      stabilityPenalty += Math.abs(trial.bodyAngle);
      if (fallen) break;
    }
    const survived = trial.time;
    const fitness = trial.x + survived * 0.08 - (stabilityPenalty / Math.max(1, survived / TIME_STEP)) * 0.12;
    return { fitness, distance: Math.max(0, trial.x) };
  }

  function accumulatePolicyGradient(network, inputs, actions, means, advantage, gradients) {
    const { activations } = forwardWithCache(network, inputs);
    let deltas = means.map((mean, index) =>
      ((actions[index] - mean) / (0.16 * 0.16)) * (1 - mean * mean) * advantage
    );

    for (let layerIndex = network.weights.length - 1; layerIndex >= 0; layerIndex--) {
      const layer = network.weights[layerIndex];
      const previousActivations = activations[layerIndex];
      const previousDeltas = previousActivations.map((_, inputIndex) =>
        layer.reduce((sum, node, nodeIndex) =>
          sum + deltas[nodeIndex] * node[inputIndex], 0
        ) * (1 - previousActivations[inputIndex] ** 2)
      );

      for (let nodeIndex = 0; nodeIndex < layer.length; nodeIndex++) {
        for (let inputIndex = 0; inputIndex < previousActivations.length; inputIndex++) {
          gradients[layerIndex][nodeIndex][inputIndex] += deltas[nodeIndex] * previousActivations[inputIndex];
        }
        gradients[layerIndex][nodeIndex][previousActivations.length] += deltas[nodeIndex];
      }
      deltas = previousDeltas;
    }
  }

  function randomNormal() {
    const first = Math.max(Number.EPSILON, Math.random());
    return Math.sqrt(-2 * Math.log(first)) * Math.cos(2 * Math.PI * Math.random());
  }

  async function trainWithPolicyGradients(network, episodeCount) {
    const trajectories = [];
    let totalReturn = 0;
    for (let episode = 0; episode < episodeCount; episode++) {
      const trial = initialTrial();
      const trajectory = [];
      let totalReward = 0;
      const steps = Math.round(TRIAL_LENGTH / TIME_STEP);
      for (let step = 0; step < steps; step++) {
        const inputs = readSensors(trial);
        const means = forward(network, inputs);
        const actions = means.map(mean => clamp(mean + randomNormal() * 0.16, -1, 1));
        const previousX = trial.x;
        const fallen = physicsStep(trial, network, TIME_STEP, actions);
        const reward = trial.x - previousX + 0.015 * TIME_STEP
          - Math.abs(trial.bodyAngle) * 0.07 * TIME_STEP
          - actions.reduce((sum, action) => sum + action * action, 0) * 0.002 * TIME_STEP
          - (fallen ? 1 : 0);
        trajectory.push({ inputs, actions, means, reward });
        totalReward += reward;
        if (fallen) break;
      }
      trajectories.push(trajectory);
      totalReturn += totalReward;
      setText("#sim-status", `RL EPISODE ${episode + 1}/${episodeCount}`);
      if (episode % 2 === 1 || episode + 1 === episodeCount) {
        await new Promise(resolve => window.requestAnimationFrame(resolve));
      }
    }

    const discounted = trajectories.map(trajectory => {
      const returns = Array(trajectory.length);
      let value = 0;
      for (let index = trajectory.length - 1; index >= 0; index--) {
        value = trajectory[index].reward + 0.99 * value;
        returns[index] = value;
      }
      return returns;
    });
    const allReturns = discounted.flat();
    const meanReturn = allReturns.reduce((sum, value) => sum + value, 0) / Math.max(1, allReturns.length);
    const variance = allReturns.reduce((sum, value) => sum + (value - meanReturn) ** 2, 0) / Math.max(1, allReturns.length);
    const returnScale = Math.sqrt(variance) || 1;
    const gradients = network.weights.map(layer => layer.map(node => node.map(() => 0)));
    let sampleCount = 0;
    for (let episode = 0; episode < trajectories.length; episode++) {
      const trajectory = trajectories[episode];
      for (let step = 0; step < trajectory.length; step++) {
        const sample = trajectory[step];
        const advantage = clamp((discounted[episode][step] - meanReturn) / returnScale, -3, 3);
        accumulatePolicyGradient(network, sample.inputs, sample.actions, sample.means, advantage, gradients);
        sampleCount++;
      }
    }
    for (let layerIndex = 0; layerIndex < network.weights.length; layerIndex++) {
      for (let nodeIndex = 0; nodeIndex < network.weights[layerIndex].length; nodeIndex++) {
        for (let weightIndex = 0; weightIndex < network.weights[layerIndex][nodeIndex].length; weightIndex++) {
          const gradient = gradients[layerIndex][nodeIndex][weightIndex] / Math.max(1, sampleCount);
          network.weights[layerIndex][nodeIndex][weightIndex] = clamp(
            network.weights[layerIndex][nodeIndex][weightIndex] + state.learningRate * clamp(gradient, -2, 2),
            -3,
            3
          );
        }
      }
    }
    return { network, averageReturn: totalReturn / episodeCount };
  }

  function mutate(network) {
    const child = cloneNetwork(network);
    for (const layer of child.weights) {
      for (const node of layer) {
        for (let i = 0; i < node.length; i++) {
          if (Math.random() < state.mutationRate) {
            node[i] = clamp(node[i] + randomWeight() * 0.55, -3, 3);
          }
        }
      }
    }
    return child;
  }

  function breed(ranked) {
    const next = ranked.slice(0, 2).map(item => cloneNetwork(item.network));
    const parentPool = ranked.slice(0, Math.max(2, Math.ceil(ranked.length * 0.45)));
    while (next.length < state.populationSize) {
      const first = parentPool[Math.floor(Math.random() * parentPool.length)].network;
      const second = parentPool[Math.floor(Math.random() * parentPool.length)].network;
      const child = cloneNetwork(first);
      for (let l = 0; l < child.weights.length; l++) {
        for (let n = 0; n < child.weights[l].length; n++) {
          for (let w = 0; w < child.weights[l][n].length; w++) {
            if (Math.random() < 0.5) child.weights[l][n][w] = second.weights[l][n][w];
          }
        }
      }
      next.push(mutate(child));
    }
    return next;
  }

  function setText(selector, text) {
    document.querySelector(selector).textContent = text;
  }

  function countWeights(network) {
    return network ? network.weights.reduce((total, layer) => total + layer.reduce((sum, node) => sum + node.length, 0), 0) : 0;
  }

  function refreshStats() {
    setText("#generation-number", String(state.generation).padStart(2, "0"));
    setText("#generation-caption", state.evolving ? "Training…" : state.generationCaption);
    setText("#stat-generations", String(state.generation - 1));
    setText("#stat-distance", state.championDistance === null ? "—" : formatDistance(state.championDistance));
    setText("#stat-average", state.averageDistance === null ? "—" : formatDistance(state.averageDistance));
    setText("#best-fitness", state.championFitness === null ? "—" : state.championFitness.toFixed(2));
    setText("#stat-weights", String(countWeights(state.champion)));
    setText("#stat-rl-return", state.latestRLReturn === null ? "—" : state.latestRLReturn.toFixed(2));
    setText("#fitness-readout", state.trial ? formatDistance(state.trial.x) : "—");
    setText("#distance-readout", formatDistance(state.trial?.x ?? 0));
    setText("#evolve-button-title", state.evolving ? "Training…" : state.learningStrategy === "reinforcement" ? "Train creature" : "Evolve generation");
    setText("#evolve-button-description", state.learningStrategy === "reinforcement"
      ? "Improve the current brain with reward-guided practice"
      : "Evaluate the population and breed the next generation");
    document.querySelector("#evolve-button").disabled = state.evolving;
  }

  function updateStrategyControls() {
    const reinforcementOnly = state.learningStrategy === "reinforcement";
    document.querySelectorAll(".evolution-only").forEach(control => { control.hidden = reinforcementOnly; });
    document.querySelectorAll(".reinforcement-only").forEach(control => { control.hidden = state.learningStrategy === "evolution"; });
    const descriptions = {
      hybrid: "Selection, crossover, mutation, and policy-gradient fine-tuning work together.",
      evolution: "The best runners reproduce; crossover and mutation explore new neural strategies.",
      reinforcement: "A reward-guided policy gradient updates the current brain through practice episodes.",
    };
    const panelDescriptions = {
      hybrid: ["The strongest performers are bred, then the champion gets reward-guided practice.", "Small changes, new strategies", "Mutation and reward-guided practice both shape the next generation."],
      evolution: ["The strongest performers pass their weights to the next generation. Mutation brings new ideas.", "Small changes, new strategies", "Mutation tweaks network weights to explore new movement strategies."],
      reinforcement: ["The current network learns from forward progress, balance, survival, and effort rewards.", "Practice shapes behavior", "Policy gradients reinforce actions that lead to higher episode rewards."],
    };
    setText("#strategy-description", descriptions[state.learningStrategy]);
    setText("#evolution-copy", panelDescriptions[state.learningStrategy][0]);
    setText("#insight-title", panelDescriptions[state.learningStrategy][1]);
    setText("#insight-copy", panelDescriptions[state.learningStrategy][2]);
  }

  function renderLayerControls() {
    layerControls.replaceChildren();
    const layerDescriptors = [
      { label: "INPUT · 8 sensors", fixed: true },
      ...state.layers.map((size, index) => ({ label: `HIDDEN ${index + 1}`, size, index })),
      { label: "OUTPUT · 2 motors", fixed: true },
    ];
    for (const layer of layerDescriptors) {
      const row = document.createElement("label");
      row.className = "layer-row";
      const name = document.createElement("span");
      name.textContent = layer.label;
      row.append(name);
      if (!layer.fixed) {
        const input = document.createElement("input");
        input.type = "number";
        input.min = "1";
        input.max = String(MAX_NODES);
        input.step = "1";
        input.value = String(layer.size);
        input.setAttribute("aria-label", `${layer.label} neuron count`);
        input.addEventListener("change", () => {
          const value = Number.parseInt(input.value, 10);
          if (!Number.isFinite(value)) {
            input.value = String(state.layers[layer.index]);
            return;
          }
          state.layers[layer.index] = clamp(value, 1, MAX_NODES);
          resetPopulation("Network changed — fresh population ready");
        });
        row.append(input);
      }
      layerControls.append(row);
    }
    document.querySelector("#add-layer").disabled = state.layers.length >= MAX_HIDDEN_LAYERS;
    renderNetworkGraph();
  }

  function renderNetworkGraph() {
    const graph = document.querySelector("#network-graph");
    const sizes = [4, ...state.layers.map(size => Math.min(size, 5)), 2];
    const width = 300;
    const height = Math.max(102, Math.max(...sizes) * 17 + 20);
    const columns = sizes.length;
    const xAt = column => 18 + (width - 36) * column / Math.max(1, columns - 1);
    const yAt = (row, count) => (height - (count - 1) * 17) / 2 + row * 17;
    const colors = [ "#70a9ff", "#78e1be", "#ff9879" ];
    let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">`;
    for (let column = 0; column < sizes.length - 1; column++) {
      const sourceCount = sizes[column];
      const targetCount = sizes[column + 1];
      for (let from = 0; from < sourceCount; from++) {
        for (let to = 0; to < targetCount; to++) {
          const weight = state.champion?.weights[column]?.[to]?.[from] ?? 0;
          const color = weight >= 0 ? "#78e1be" : "#ff9879";
          svg += `<line x1="${xAt(column)}" y1="${yAt(from, sourceCount)}" x2="${xAt(column + 1)}" y2="${yAt(to, targetCount)}" stroke="${color}" stroke-opacity="${state.champion ? 0.12 + Math.abs(weight) * 0.18 : 0.14}" stroke-width="${state.champion ? 0.45 + Math.abs(weight) * 0.38 : 0.6}"/>`;
        }
      }
    }
    for (let column = 0; column < sizes.length; column++) {
      const color = column === 0 ? colors[0] : column === sizes.length - 1 ? colors[2] : colors[1];
      for (let row = 0; row < sizes[column]; row++) {
        svg += `<circle cx="${xAt(column)}" cy="${yAt(row, sizes[column])}" r="3.1" fill="#192632" stroke="${color}" stroke-width="1.5"/>`;
      }
      if (state.layers[column - 1] > 5 && column > 0 && column < sizes.length - 1) {
        svg += `<text x="${xAt(column)}" y="${height - 5}" text-anchor="middle" fill="#81909c" font-size="8">+${state.layers[column - 1] - 5}</text>`;
      }
    }
    svg += "</svg>";
    graph.innerHTML = svg;
  }

  function resetPopulation(message) {
    if (state.evolving) return;
    state.population = Array.from({ length: state.populationSize }, makeNetwork);
    state.generation = 1;
    state.champion = state.population[0];
    state.championFitness = null;
    state.championDistance = null;
    state.averageDistance = null;
    state.latestRLReturn = null;
    state.results = [];
    state.trial = initialTrial();
    state.elapsed = 0;
    state.cameraX = 0;
    state.generationCaption = message;
    setText("#generation-caption", message);
    renderLayerControls();
    refreshStats();
  }

  function setEditorEnabled(enabled) {
    document.querySelectorAll(".design-panel input, .evolution-panel input, .evolution-panel select, #add-layer").forEach(control => {
      control.disabled = !enabled;
    });
  }

  function updateRange(input, output, formatter = value => value) {
    const range = document.querySelector(input);
    const value = Number(range.value);
    range.style.setProperty("--range-fill", `${((value - Number(range.min)) / (Number(range.max) - Number(range.min))) * 100}%`);
    setText(output, formatter(value));
  }

  function setRangeHandlers(selector, output, callback, formatter) {
    const input = document.querySelector(selector);
    const update = () => {
      updateRange(selector, output, formatter);
      callback(Number(input.value));
    };
    input.addEventListener("input", update);
    updateRange(selector, output, formatter);
  }

  function resizedCanvas() {
    const bounds = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(bounds.width * ratio));
    const height = Math.max(1, Math.round(bounds.height * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
    }
    return { width: bounds.width, height: bounds.height };
  }

  function drawCreature(width, height) {
    const trial = state.trial ?? initialTrial();
    const groundY = height * 0.76;
    const scale = Math.min(width / 7.4, height / 3.6) * 0.84;
    const centerX = width * 0.48;
    const cameraTarget = trial.x * scale;
    state.cameraX += (cameraTarget - state.cameraX) * 0.06;
    const bodyX = centerX + trial.x * scale - state.cameraX;
    const bodyY = groundY - state.body.legLength * 1.08 * scale;
    const size = state.body.bodySize;
    const groundAt = x => Math.sin(x / scale * 1.6) * 0.025 * scale + Math.sin(x / scale * 0.45) * 0.035 * scale;

    context.clearRect(0, 0, width, height);
    const sky = context.createLinearGradient(0, 0, 0, height);
    sky.addColorStop(0, "#1a2934");
    sky.addColorStop(1, "#17242e");
    context.fillStyle = sky;
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "#293945";
    context.lineWidth = 1;
    for (let i = 0; i < 9; i++) {
      const x = ((i * 90 - state.cameraX * 0.22) % (width + 90) + width + 90) % (width + 90);
      context.beginPath();
      context.arc(x, height * 0.25, 1.2, 0, Math.PI * 2);
      context.stroke();
    }

    context.beginPath();
    context.moveTo(0, groundY + groundAt(-state.cameraX) + 1);
    for (let x = 0; x <= width; x += 3) {
      context.lineTo(x, groundY + groundAt((x - bodyX + centerX + state.cameraX)) + 1);
    }
    context.lineTo(width, height);
    context.lineTo(0, height);
    context.closePath();
    context.fillStyle = "#22332f";
    context.fill();
    context.beginPath();
    for (let x = 0; x <= width; x += 3) {
      const y = groundY + Math.sin((x - bodyX + centerX) / scale * 1.6) * 0.025 * scale + Math.sin((x - bodyX + centerX) / scale * 0.45) * 0.035 * scale;
      if (x === 0) context.moveTo(x, y); else context.lineTo(x, y);
    }
    context.strokeStyle = "#78e1be";
    context.globalAlpha = 0.5;
    context.lineWidth = 1.5;
    context.stroke();
    context.globalAlpha = 1;

    context.save();
    context.translate(bodyX, bodyY);
    context.rotate(trial.bodyAngle);
    const hipOffset = 12 * size;
    const legLength = state.body.legLength * scale;
    for (let i = 0; i < 2; i++) {
      const hipX = i === 0 ? -hipOffset : hipOffset;
      const angle = trial.hip[i];
      const kneeX = hipX + Math.sin(angle) * legLength * 0.52;
      const kneeY = Math.cos(angle) * legLength * 0.52;
      const footX = hipX + Math.sin(angle) * legLength;
      const footY = Math.cos(angle) * legLength;
      context.strokeStyle = i === 0 ? "#71aaff" : "#78e1be";
      context.lineWidth = 8 * size;
      context.lineCap = "round";
      context.beginPath();
      context.moveTo(hipX, 4 * size);
      context.lineTo(kneeX, kneeY);
      context.lineTo(footX, footY);
      context.stroke();
      context.fillStyle = "#dce9e7";
      for (const [x, y, radius] of [[hipX, 4 * size, 4.5], [kneeX, kneeY, 3.3]]) {
        context.beginPath();
        context.arc(x, y, radius * size, 0, Math.PI * 2);
        context.fill();
      }
    }
    const torsoWidth = 38 * size;
    const torsoHeight = 17 * size;
    context.fillStyle = "#e7f2ef";
    context.beginPath();
    context.roundRect(-torsoWidth / 2, -torsoHeight / 2, torsoWidth, torsoHeight, 8 * size);
    context.fill();
    context.fillStyle = "#78e1be";
    context.beginPath();
    context.arc(torsoWidth / 2 - 5 * size, -1 * size, 2.3 * size, 0, Math.PI * 2);
    context.fill();
    context.restore();

    context.fillStyle = "#72808a";
    context.font = "10px 'DM Mono', monospace";
    context.fillText("−2 m", 12, groundY + 22);
    context.textAlign = "right";
    context.fillText("+2 m", width - 12, groundY + 22);
    context.textAlign = "left";
  }

  function tick(timestamp) {
    if (!state.lastFrame) state.lastFrame = timestamp;
    const frameDelta = Math.min((timestamp - state.lastFrame) / 1000, 0.05);
    state.lastFrame = timestamp;
    const dimensions = resizedCanvas();
    if (state.playing && state.champion && !state.evolving) {
      state.accumulator += frameDelta;
      while (state.accumulator >= TIME_STEP) {
        if (state.elapsed >= TRIAL_LENGTH || physicsStep(state.trial, state.champion, TIME_STEP)) {
          state.trial = initialTrial();
          state.elapsed = 0;
          state.cameraX = 0;
        } else {
          state.elapsed += TIME_STEP;
        }
        state.accumulator -= TIME_STEP;
      }
    }
    drawCreature(dimensions.width, dimensions.height);
    if (Math.floor(timestamp / 250) !== Math.floor((timestamp - frameDelta * 1000) / 250)) refreshStats();
    window.requestAnimationFrame(tick);
  }

  async function evolveGeneration() {
    if (state.evolving) return;
    state.evolving = true;
    const resumePlayback = state.playing;
    state.playing = false;
    let completed = false;
    setEditorEnabled(false);
    refreshStats();
    try {
      if (state.learningStrategy === "reinforcement") {
        const trained = await trainWithPolicyGradients(cloneNetwork(state.champion), state.rlEpisodes);
        const result = evaluate(trained.network);
        state.champion = trained.network;
        state.championFitness = result.fitness;
        state.championDistance = result.distance;
        state.averageDistance = result.distance;
        state.latestRLReturn = trained.averageReturn;
        state.results = [{ network: trained.network, ...result }];
        state.population = Array.from({ length: state.populationSize }, () => cloneNetwork(trained.network));
      } else {
        const ranked = [];
        for (let index = 0; index < state.population.length; index += 4) {
          const batch = state.population.slice(index, index + 4);
          for (const network of batch) ranked.push({ network, ...evaluate(network) });
          setText("#sim-status", `EVALUATING ${Math.min(index + batch.length, state.population.length)}/${state.population.length}`);
          await new Promise(resolve => window.requestAnimationFrame(resolve));
        }
        ranked.sort((a, b) => b.fitness - a.fitness);
        if (state.learningStrategy === "hybrid") {
          const trained = await trainWithPolicyGradients(cloneNetwork(ranked[0].network), state.rlEpisodes);
          state.latestRLReturn = trained.averageReturn;
          const refined = { network: trained.network, ...evaluate(trained.network) };
          if (refined.fitness > ranked[0].fitness) ranked[0] = refined;
          ranked.sort((a, b) => b.fitness - a.fitness);
        }
        state.results = ranked;
        state.averageDistance = ranked.reduce((sum, item) => sum + item.distance, 0) / ranked.length;
        const winner = ranked[0];
        state.champion = winner.network;
        state.championFitness = winner.fitness;
        state.championDistance = winner.distance;
        await new Promise(resolve => window.requestAnimationFrame(resolve));
        state.population = breed(ranked);
        if (state.learningStrategy === "hybrid") state.population[0] = cloneNetwork(winner.network);
      }

      state.trial = initialTrial();
      state.elapsed = 0;
      state.cameraX = 0;
      state.generation++;
      state.generationCaption = `${state.generation - 1} ${state.generation === 2 ? "generation" : "generations"} evolved`;
      renderNetworkGraph();
      completed = true;
    } catch (error) {
      console.error("Creature training failed:", error);
      state.generationCaption = "Training failed — see browser console";
      setText("#sim-status", "TRAINING FAILED");
    } finally {
      state.evolving = false;
      state.playing = resumePlayback;
      setEditorEnabled(true);
      if (completed) setText("#sim-status", "LIVE");
      refreshStats();
      if (completed && state.autoEvolve) window.setTimeout(evolveGeneration, 180);
    }
  }

  document.querySelector("#add-layer").addEventListener("click", () => {
    if (state.layers.length >= MAX_HIDDEN_LAYERS) return;
    state.layers.push(4);
    resetPopulation("Network changed — fresh population ready");
  });

  document.querySelector("#evolve-button").addEventListener("click", evolveGeneration);
  document.querySelector("#auto-evolve").addEventListener("change", event => {
    state.autoEvolve = event.target.checked;
    if (state.autoEvolve && !state.evolving) evolveGeneration();
  });
  document.querySelector("#play-toggle").addEventListener("click", event => {
    state.playing = !state.playing;
    setText("#play-icon", state.playing ? "Ⅱ" : "▶");
    event.currentTarget.setAttribute("aria-label", state.playing ? "Pause simulation" : "Play simulation");
    event.currentTarget.title = state.playing ? "Pause simulation" : "Play simulation";
  });
  document.querySelector("#reset-simulation").addEventListener("click", () => {
    state.trial = initialTrial();
    state.elapsed = 0;
    state.cameraX = 0;
  });

  const updateBody = (key, value) => {
    state.body[key] = value;
    resetPopulation("Body changed — fresh population ready");
  };
  setRangeHandlers("#leg-length", "#leg-length-value", value => updateBody("legLength", value), value => value.toFixed(1));
  setRangeHandlers("#body-size", "#body-size-value", value => updateBody("bodySize", value), value => value.toFixed(1));
  setRangeHandlers("#motor-strength", "#motor-strength-value", value => updateBody("muscleStrength", value), value => value.toFixed(1));
  setRangeHandlers("#population-size", "#population-size-value", value => {
    state.populationSize = value;
    resetPopulation("Population changed — ready to evolve");
  }, value => String(value));
  setRangeHandlers("#mutation-rate", "#mutation-rate-value", value => {
    state.mutationRate = value / 100;
  }, value => `${value}%`);
  setRangeHandlers("#learning-rate", "#learning-rate-value", value => {
    state.learningRate = value;
  }, value => value.toFixed(2));
  setRangeHandlers("#rl-episodes", "#rl-episodes-value", value => {
    state.rlEpisodes = value;
  }, value => String(value));
  document.querySelector("#learning-strategy").addEventListener("change", event => {
    state.learningStrategy = event.target.value;
    state.generationCaption = `${event.target.selectedOptions[0].textContent} selected`;
    updateStrategyControls();
    refreshStats();
  });

  updateStrategyControls();
  renderLayerControls();
  resetPopulation("Ready to evolve");
  window.addEventListener("resize", () => resizedCanvas());
  window.requestAnimationFrame(tick);
})();
