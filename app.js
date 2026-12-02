"use strict";

(() => {
  const MAX_HIDDEN_LAYERS = 4;
  const MAX_NODES = 12;
  const MIN_BONE_LENGTH = 22;
  const TIME_STEP = 1 / 60;
  const TRIAL_LENGTH = 8;
  const DESIGN_SCALE = 0.01;
  const CREATURE_STORAGE_KEY = "evolution-lab-creatures";
  const canvas = document.querySelector("#simulation");
  const context = canvas.getContext("2d");
  const layerControls = document.querySelector("#layer-controls");
  const creatureEditor = document.querySelector("#creature-editor");

  const state = {
    body: { muscleStrength: 1 },
    creature: {
      name: "My creature",
      joints: [],
      bones: [],
      muscles: [],
    },
    editor: {
      tool: "select",
      selectedJointId: null,
      selectedBoneId: null,
      selectedMuscleId: null,
      pendingJointIds: [],
      history: [],
      draggingJointId: null,
      dragMoved: false,
    },
    layers: [6],
    populationSize: 18,
    mutationRate: 0.18,
    generationDuration: 30,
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
    bestGenerations: [],
    viewingBestGeneration: null,
    averageDistance: null,
    trial: null,
    elapsed: 0,
    playing: true,
    evolving: false,
    autoEvolve: false,
    generationTimer: null,
    lastGenerationStartedAt: null,
    lastFrame: 0,
    accumulator: 0,
    cameraX: 0,
  };

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const randomWeight = () => (Math.random() * 2 - 1) * 0.85;
  const formatDistance = value => `${Math.max(0, value).toFixed(1)} m`;

  function getMotorBones() {
    const rootId = state.creature.bones[0]?.id;
    const targetIds = new Set(state.creature.muscles.map(muscle => muscle.endBoneId));
    return state.creature.bones.filter((bone, index) => index > 0 && bone.id !== rootId && targetIds.has(bone.id));
  }

  function getSensorCount() {
    return 4 + getMotorBones().length * 2;
  }

  function getMotorCount() {
    return state.creature.muscles.length;
  }

  function makeNetwork() {
    const sizes = [getSensorCount(), ...state.layers, getMotorCount()];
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
    const motorCount = getMotorBones().length;
    return {
      x: 0,
      vx: 0,
      bodyAngle: 0,
      bodyVelocity: 0,
      angles: Array(motorCount).fill(0),
      angularVelocities: Array(motorCount).fill(0),
      time: 0,
    };
  }

  function readSensors(trial) {
    const sensors = [
      clamp(trial.bodyAngle, -1.5, 1.5),
      clamp(trial.bodyVelocity, -4, 4) / 4,
      clamp(trial.vx, -4, 4) / 4,
      Math.sin(trial.time * Math.PI * 2 / 1.7),
    ];
    for (let i = 0; i < getMotorBones().length; i++) {
      sensors.push(Math.sin(trial.angles[i]), clamp(trial.angularVelocities[i], -6, 6) / 6);
    }
    return sensors;
  }

  function restAngle(bone, jointById) {
    const start = jointById.get(bone.startJointId);
    const end = jointById.get(bone.endJointId);
    return Math.atan2(start.y - end.y, end.x - start.x);
  }

  function creaturePose(trial) {
    const bones = state.creature.bones;
    if (!bones.length) return [];
    const jointById = new Map(state.creature.joints.map(joint => [joint.id, joint]));
    const motorIndexById = new Map(getMotorBones().map((bone, index) => [bone.id, index]));
    const root = bones[0];
    const rootStart = jointById.get(root.startJointId);
    const rootEnd = jointById.get(root.endJointId);
    const rootLength = Math.hypot(rootEnd.x - rootStart.x, rootEnd.y - rootStart.y) * DESIGN_SCALE;
    const poseById = new Map();
    const jointPoseById = new Map();
    const pose = [];
    for (let index = 0; index < bones.length; index++) {
      const bone = bones[index];
      const startJoint = jointById.get(bone.startJointId);
      const endJoint = jointById.get(bone.endJointId);
      const length = Math.hypot(endJoint.x - startJoint.x, endJoint.y - startJoint.y) * DESIGN_SCALE;
      const baseAngle = restAngle(bone, jointById);
      let start;
      let angle;
      if (bone.parentBoneId === null) {
        angle = baseAngle + trial.bodyAngle;
        start = { x: trial.x - Math.cos(angle) * rootLength / 2, y: 0.95 - Math.sin(angle) * rootLength / 2 };
      } else {
        const parent = poseById.get(bone.parentBoneId);
        const motorIndex = motorIndexById.get(bone.id);
        start = jointPoseById.get(bone.startJointId);
        angle = parent.angle + baseAngle - parent.baseAngle
          + (motorIndex !== undefined ? trial.angles[motorIndex] : 0);
      }
      const end = { x: start.x + Math.cos(angle) * length, y: start.y + Math.sin(angle) * length };
      const current = { id: bone.id, start, end, angle, baseAngle, length };
      pose.push(current);
      poseById.set(bone.id, current);
      jointPoseById.set(bone.startJointId, start);
      jointPoseById.set(bone.endJointId, end);
    }
    return pose;
  }

  function physicsStep(trial, network, dt, chosenActions = null) {
    const actions = chosenActions ?? forward(network, readSensors(trial));
    const motorBones = getMotorBones();
    const muscleTargets = new Map();
    for (let i = 0; i < state.creature.muscles.length; i++) {
      const muscle = state.creature.muscles[i];
      const values = muscleTargets.get(muscle.endBoneId) ?? [];
      values.push(actions[i] * 0.82);
      muscleTargets.set(muscle.endBoneId, values);
    }
    const torques = new Map();
    for (let i = 0; i < motorBones.length; i++) {
      const bone = motorBones[i];
      const targets = muscleTargets.get(bone.id) ?? [];
      const target = targets.reduce((sum, value) => sum + value, 0) / targets.length;
      const torque = clamp((target - trial.angles[i]) * 8 - trial.angularVelocities[i] * 2.4, -8, 8)
        * state.body.muscleStrength;
      trial.angularVelocities[i] = (trial.angularVelocities[i] + torque * dt) * 0.994;
      trial.angles[i] = clamp(trial.angles[i] + trial.angularVelocities[i] * dt, -1.3, 1.3);
      torques.set(bone.id, torque);
    }

    const poseById = new Map(creaturePose(trial).map(segment => [segment.id, segment]));
    let horizontalForce = 0;
    let bodyTorque = 0;
    for (let i = 0; i < motorBones.length; i++) {
      const bone = motorBones[i];
      const segment = poseById.get(bone.id);
      const ground = Math.sin(segment.end.x * 1.6) * 0.025 + Math.sin(segment.end.x * 0.45) * 0.035;
      if (segment.end.y <= ground + 0.055) {
        const force = -torques.get(bone.id) * Math.sin(segment.angle) / Math.max(0.35, segment.length);
        horizontalForce += force;
        bodyTorque += force * (segment.end.x - trial.x) * 0.08;
      }
    }

    const mass = Math.max(1, state.creature.bones.length * 0.45);
    trial.vx += (horizontalForce / mass - trial.vx * 0.6) * dt;
    trial.vx = clamp(trial.vx, -2.5, 3.5);
    trial.x += trial.vx * dt;
    trial.bodyVelocity += (bodyTorque - trial.bodyAngle * 1.8 - trial.bodyVelocity * 0.8) * dt;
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

  function cloneCreature(creature = state.creature) {
    return {
      name: creature.name,
      joints: creature.joints.map(joint => ({ ...joint })),
      bones: creature.bones.map(bone => ({ ...bone })),
      muscles: (creature.muscles ?? []).map(muscle => ({ ...muscle })),
    };
  }

  function normalizeCreature(creature) {
    const normalized = cloneCreature(creature);
    if (!Array.isArray(creature.muscles)) {
      normalized.muscles = creature.bones.slice(1).map((bone, index) => ({
        id: index + 1,
        startBoneId: bone.parentBoneId ?? creature.bones[0]?.id,
        endBoneId: bone.id,
      }));
    }
    return normalized;
  }

  function pushUndo() {
    state.editor.history.push(cloneCreature());
    if (state.editor.history.length > 20) state.editor.history.shift();
  }

  function renderCreatureEditor() {
    const jointById = new Map(state.creature.joints.map(joint => [joint.id, joint]));
    const boneById = new Map(state.creature.bones.map(bone => [bone.id, bone]));
    const hitLines = state.creature.bones.map(bone => {
      const start = jointById.get(bone.startJointId);
      const end = jointById.get(bone.endJointId);
      return `<line x1="${start.x}" y1="${start.y}" x2="${end.x}" y2="${end.y}" class="bone-hit" data-bone-id="${bone.id}"/>`;
    }).join("");
    const bones = state.creature.bones.map((bone, index) => {
      const start = jointById.get(bone.startJointId);
      const end = jointById.get(bone.endJointId);
      return `<line x1="${start.x}" y1="${start.y}" x2="${end.x}" y2="${end.y}" class="editor-bone${index === 0 ? " root-bone" : ""}${bone.id === state.editor.selectedBoneId ? " selected-bone" : ""}"/>`;
    }).join("");
    const muscles = state.creature.muscles.map(muscle => {
      const startBone = boneById.get(muscle.startBoneId);
      const endBone = boneById.get(muscle.endBoneId);
      if (!startBone || !endBone) return "";
      const startA = jointById.get(startBone.startJointId);
      const startB = jointById.get(startBone.endJointId);
      const endA = jointById.get(endBone.startJointId);
      const endB = jointById.get(endBone.endJointId);
      const x1 = (startA.x + startB.x) / 2;
      const y1 = (startA.y + startB.y) / 2;
      const x2 = (endA.x + endB.x) / 2;
      const y2 = (endA.y + endB.y) / 2;
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="editor-muscle${muscle.id === state.editor.selectedMuscleId ? " selected-muscle" : ""}" data-muscle-id="${muscle.id}"/>`;
    }).join("");
    const joints = state.creature.joints.map(joint =>
      `<circle cx="${joint.x}" cy="${joint.y}" r="${joint.id === state.editor.selectedJointId ? 8 : 6}" class="editor-joint${joint.id === state.editor.selectedJointId ? " selected-joint" : ""}${state.editor.pendingJointIds.includes(joint.id) ? " anchor-joint" : ""}" data-joint-id="${joint.id}"/>`
    ).join("");
    creatureEditor.innerHTML = `<defs><pattern id="editor-grid" width="28" height="28" patternUnits="userSpaceOnUse"><path d="M 28 0 L 0 0 0 28" fill="none" stroke="#293945" stroke-width="1"/></pattern></defs><rect width="840" height="480" fill="url(#editor-grid)" data-editor-surface="true"/><line x1="0" y1="240" x2="840" y2="240" class="editor-guide"/><g>${hitLines}${muscles}${bones}${joints}</g>`;
    for (const tool of ["select", "joint", "bone", "muscle", "delete"]) {
      const button = document.querySelector(`#tool-${tool}`);
      button.classList.toggle("active", state.editor.tool === tool);
      button.setAttribute("aria-pressed", String(state.editor.tool === tool));
    }
    document.querySelector("#undo-edit").disabled = !state.editor.history.length;
    document.querySelector("#joint-count").textContent = String(state.creature.joints.length);
    document.querySelector("#bone-count").textContent = String(state.creature.bones.length);
    document.querySelector("#muscle-count").textContent = String(state.creature.muscles.length);
    document.querySelector("#network-input-count").textContent = String(getSensorCount());
    document.querySelector("#network-output-count").textContent = String(getMotorCount());
    setText("#creature-label", state.creature.name.toUpperCase());

    const selectedJoint = state.creature.joints.find(joint => joint.id === state.editor.selectedJointId);
    const selectedBone = boneById.get(state.editor.selectedBoneId);
    const selectedMuscle = state.creature.muscles.find(muscle => muscle.id === state.editor.selectedMuscleId);
    if (selectedJoint) {
      setText("#selection-title", `Joint ${selectedJoint.id}`);
      setText("#selection-detail", `Position ${Math.round(selectedJoint.x)}, ${Math.round(selectedJoint.y)}`);
    } else if (selectedBone) {
      setText("#selection-title", `Bone ${selectedBone.id}`);
      setText("#selection-detail", `Connects joints ${selectedBone.startJointId} and ${selectedBone.endJointId}.`);
    } else if (selectedMuscle) {
      setText("#selection-title", `Muscle ${selectedMuscle.id}`);
      setText("#selection-detail", `Connects bones ${selectedMuscle.startBoneId} and ${selectedMuscle.endBoneId}.`);
    } else {
      setText("#selection-title", "Nothing selected");
      setText("#selection-detail", "Choose Select to inspect and move joints, bones, or muscles.");
    }

    const pending = state.editor.pendingJointIds;
    const messages = {
      select: "Drag joints to reshape your creature. Select a bone or muscle to inspect it.",
      joint: "Click open space to place a joint, or click a bone to insert a joint into it.",
      bone: pending.length ? "Select a second joint to connect the bone." : "Select two joints to connect them with a bone.",
      muscle: pending.length ? "Select a second bone to connect the muscle." : "Select two bones to connect with a muscle.",
      delete: "Select a free joint, a terminal bone, or a muscle to delete it.",
    };
    setText("#editor-status", messages[state.editor.tool]);
  }

  function saveCreatureDraft() {
    try {
      localStorage.setItem(`${CREATURE_STORAGE_KEY}-draft`, JSON.stringify(state.creature));
      return true;
    } catch (error) {
      console.error("Creature draft could not be saved:", error);
      return false;
    }
  }

  function isValidCreature(creature) {
    if (!creature || typeof creature.name !== "string" || !Array.isArray(creature.joints) || !Array.isArray(creature.bones)
      || (creature.muscles !== undefined && !Array.isArray(creature.muscles))) return false;
    const jointIds = new Set();
    for (const joint of creature.joints) {
      if (!Number.isInteger(joint.id) || !Number.isFinite(joint.x) || !Number.isFinite(joint.y) || jointIds.has(joint.id)) return false;
      jointIds.add(joint.id);
    }
    const boneIds = new Set();
    for (let index = 0; index < creature.bones.length; index++) {
      const bone = creature.bones[index];
      if (!Number.isInteger(bone.id) || boneIds.has(bone.id) || !jointIds.has(bone.startJointId)
        || !jointIds.has(bone.endJointId) || bone.startJointId === bone.endJointId) return false;
      if (index === 0 ? bone.parentBoneId !== null : !boneIds.has(bone.parentBoneId)) return false;
      const parent = creature.bones.find(item => item.id === bone.parentBoneId);
      if (parent && ![parent.startJointId, parent.endJointId].includes(bone.startJointId)) return false;
      boneIds.add(bone.id);
    }
    const muscleIds = new Set();
    const rootId = creature.bones[0]?.id;
    for (const muscle of creature.muscles ?? []) {
      if (!Number.isInteger(muscle.id) || muscleIds.has(muscle.id) || muscle.startBoneId === muscle.endBoneId
        || !boneIds.has(muscle.startBoneId) || !boneIds.has(muscle.endBoneId) || muscle.endBoneId === rootId) return false;
      muscleIds.add(muscle.id);
    }
    return true;
  }

  function loadCreatureDraft() {
    try {
      const draft = localStorage.getItem(`${CREATURE_STORAGE_KEY}-draft`);
      if (!draft) return "";
      const creature = JSON.parse(draft);
      if (!isValidCreature(creature)) throw new Error("Saved draft has an invalid structure.");
      state.creature = normalizeCreature(creature);
      return "";
    } catch (error) {
      console.error("Creature draft could not be loaded:", error);
      return "Saved creature draft could not be loaded; starting with an empty design.";
    }
  }

  function savedCreatures() {
    const saved = localStorage.getItem(CREATURE_STORAGE_KEY);
    if (!saved) return [];
    const creatures = JSON.parse(saved);
    if (!Array.isArray(creatures) || !creatures.every(isValidCreature)) {
      throw new Error("Saved creature collection has an invalid format.");
    }
    return creatures;
  }

  function renderSavedCreatures() {
    const select = document.querySelector("#saved-creatures");
    try {
      const creatures = savedCreatures();
      select.replaceChildren();
      for (const creature of creatures) {
        const option = document.createElement("option");
        option.value = creature.name;
        option.textContent = creature.name;
        select.append(option);
      }
      if (!creatures.length) {
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "No saved creatures";
        select.append(option);
      }
      document.querySelector("#load-creature").disabled = !creatures.length;
    } catch (error) {
      console.error("Saved creatures could not be read:", error);
      setText("#editor-status", "Saved creatures could not be read from browser storage.");
      document.querySelector("#load-creature").disabled = true;
    }
  }

  function editorPoint(event) {
    const bounds = creatureEditor.getBoundingClientRect();
    return {
      x: clamp((event.clientX - bounds.left) * 840 / bounds.width, 8, 832),
      y: clamp((event.clientY - bounds.top) * 480 / bounds.height, 8, 472),
    };
  }

  function nextId(items) {
    return items.reduce((largest, item) => Math.max(largest, item.id), 0) + 1;
  }

  function finishCreatureEdit(message) {
    state.editor.pendingJointIds = [];
    const saved = saveCreatureDraft();
    resetPopulation(message);
    if (!saved) setText("#editor-status", "Could not save this creature in browser storage.");
    setText("#network-status", "Creature updated; network reset to match its current muscles.");
  }

  function placeJoint(point) {
    pushUndo();
    const joint = { id: nextId(state.creature.joints), x: point.x, y: point.y };
    state.creature.joints.push(joint);
    state.editor.selectedJointId = joint.id;
    state.editor.selectedBoneId = null;
    state.editor.selectedMuscleId = null;
    finishCreatureEdit("Joint placed — connect it with a bone");
  }

  function insertJointOnBone(boneId, point) {
    const index = state.creature.bones.findIndex(bone => bone.id === boneId);
    const bone = state.creature.bones[index];
    const start = state.creature.joints.find(joint => joint.id === bone.startJointId);
    const end = state.creature.joints.find(joint => joint.id === bone.endJointId);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const lengthSquared = dx * dx + dy * dy;
    if (lengthSquared < (MIN_BONE_LENGTH * 2) ** 2) {
      setText("#editor-status", "That bone is too short to insert another joint.");
      return;
    }
    const rawT = ((point.x - start.x) * dx + (point.y - start.y) * dy) / lengthSquared;
    const minT = MIN_BONE_LENGTH / Math.sqrt(lengthSquared);
    const t = clamp(rawT, minT, 1 - minT);
    pushUndo();
    const joint = { id: nextId(state.creature.joints), x: start.x + dx * t, y: start.y + dy * t };
    const continuation = {
      id: nextId(state.creature.bones),
      startJointId: joint.id,
      endJointId: bone.endJointId,
      parentBoneId: bone.id,
    };
    state.creature.joints.push(joint);
    state.creature.bones[index] = { ...bone, endJointId: joint.id };
    state.creature.bones.splice(index + 1, 0, continuation);
    for (const child of state.creature.bones.slice(index + 2)) {
      if (child.parentBoneId === bone.id && child.startJointId === bone.endJointId) child.parentBoneId = continuation.id;
    }
    state.editor.selectedJointId = joint.id;
    state.editor.selectedBoneId = null;
    state.editor.selectedMuscleId = null;
    finishCreatureEdit("Joint inserted — connect bones or add a muscle");
  }

  function connectSelectedJoints() {
    const [firstId, secondId] = state.editor.pendingJointIds;
    if (firstId === secondId) {
      setText("#editor-status", "Choose two different joints.");
      return;
    }
    const firstJoint = state.creature.joints.find(joint => joint.id === firstId);
    const secondJoint = state.creature.joints.find(joint => joint.id === secondId);
    if (Math.hypot(firstJoint.x - secondJoint.x, firstJoint.y - secondJoint.y) < MIN_BONE_LENGTH) {
      setText("#editor-status", `Choose joints at least ${MIN_BONE_LENGTH} px apart.`);
      return;
    }
    const connectedIds = new Set(state.creature.bones.flatMap(bone => [bone.startJointId, bone.endJointId]));
    let startJointId = firstId;
    let endJointId = secondId;
    let parentBoneId = null;
    if (state.creature.bones.length) {
      const firstConnected = connectedIds.has(firstId);
      const secondConnected = connectedIds.has(secondId);
      if (firstConnected === secondConnected) {
        setText("#editor-status", "Connect one joint on the skeleton to one unconnected joint.");
        state.editor.pendingJointIds = [];
        renderCreatureEditor();
        return;
      }
      startJointId = firstConnected ? firstId : secondId;
      endJointId = firstConnected ? secondId : firstId;
      const parentBone = [...state.creature.bones].reverse().find(bone =>
        bone.endJointId === startJointId || bone.startJointId === startJointId
      );
      if (!parentBone) {
        setText("#editor-status", "Could not find a parent bone for that joint.");
        return;
      }
      parentBoneId = parentBone.id;
    }
    pushUndo();
    const bone = { id: nextId(state.creature.bones), startJointId, endJointId, parentBoneId };
    state.creature.bones.push(bone);
    state.editor.selectedBoneId = bone.id;
    state.editor.selectedJointId = null;
    state.editor.selectedMuscleId = null;
    finishCreatureEdit("Bone connected — add more joints or wire a muscle");
  }

  function connectSelectedBones() {
    const [firstId, secondId] = state.editor.pendingJointIds;
    if (firstId === secondId) {
      setText("#editor-status", "Choose two different bones.");
      return;
    }
    let startBoneId = firstId;
    let endBoneId = secondId;
    const rootId = state.creature.bones[0]?.id;
    if (endBoneId === rootId) [startBoneId, endBoneId] = [endBoneId, startBoneId];
    if (endBoneId === rootId) {
      setText("#editor-status", "The root bone cannot be the controlled end of a muscle.");
      return;
    }
    const exists = state.creature.muscles.some(muscle =>
      (muscle.startBoneId === startBoneId && muscle.endBoneId === endBoneId)
      || (muscle.startBoneId === endBoneId && muscle.endBoneId === startBoneId)
    );
    if (exists) {
      setText("#editor-status", "Those bones already have a muscle connection.");
      state.editor.pendingJointIds = [];
      renderCreatureEditor();
      return;
    }
    pushUndo();
    const muscle = { id: nextId(state.creature.muscles), startBoneId, endBoneId };
    state.creature.muscles.push(muscle);
    state.editor.selectedMuscleId = muscle.id;
    state.editor.selectedJointId = null;
    state.editor.selectedBoneId = null;
    finishCreatureEdit("Muscle connected — it now controls the second bone");
  }

  function deleteBone(boneId) {
    const boneIndex = state.creature.bones.findIndex(bone => bone.id === boneId);
    const bone = state.creature.bones[boneIndex];
    if (!bone) return false;
    if (boneIndex === 0 && state.creature.bones.length > 1) {
      setText("#editor-status", "Remove the outer bones first; the root supports the whole skeleton.");
      return false;
    }
    if (state.creature.bones.some(item => item.parentBoneId === boneId)) {
      setText("#editor-status", "Remove this bone's connected end bones first.");
      return false;
    }
    pushUndo();
    state.creature.bones.splice(boneIndex, 1);
    state.creature.muscles = state.creature.muscles.filter(muscle =>
      muscle.startBoneId !== boneId && muscle.endBoneId !== boneId
    );
    const usedJoints = new Set(state.creature.bones.flatMap(item => [item.startJointId, item.endJointId]));
    state.creature.joints = state.creature.joints.filter(joint => usedJoints.has(joint.id));
    state.editor.selectedBoneId = null;
    state.editor.selectedMuscleId = null;
    finishCreatureEdit("Bone removed");
    return true;
  }

  function deleteSelection(target) {
    const muscleElement = target.closest("[data-muscle-id]");
    if (muscleElement) {
      const muscleId = Number(muscleElement.dataset.muscleId);
      pushUndo();
      state.creature.muscles = state.creature.muscles.filter(muscle => muscle.id !== muscleId);
      state.editor.selectedMuscleId = null;
      finishCreatureEdit("Muscle removed");
      return;
    }
    const boneElement = target.closest("[data-bone-id]");
    if (boneElement) {
      deleteBone(Number(boneElement.dataset.boneId));
      return;
    }
    const jointElement = target.closest("[data-joint-id]");
    if (jointElement) {
      const jointId = Number(jointElement.dataset.jointId);
      const attachedBone = state.creature.bones.find(bone =>
        bone.startJointId === jointId || bone.endJointId === jointId
      );
      if (attachedBone) {
        if (attachedBone.endJointId !== jointId) {
          setText("#editor-status", "Delete bones from their free endpoint toward the root.");
          return;
        }
        deleteBone(attachedBone.id);
      } else {
        pushUndo();
        state.creature.joints = state.creature.joints.filter(joint => joint.id !== jointId);
        state.editor.selectedJointId = null;
        finishCreatureEdit("Unconnected joint removed");
      }
    }
  }

  function countWeights(network) {
    return network ? network.weights.reduce((total, layer) => total + layer.reduce((sum, node) => sum + node.length, 0), 0) : 0;
  }

  function refreshStats() {
    setText("#generation-number", String(state.generation).padStart(2, "0"));
    setText("#generation-caption", state.evolving
      ? "Training…"
      : state.viewingBestGeneration
        ? `Viewing best of generation ${state.viewingBestGeneration.generation}`
        : state.generationCaption);
    setText("#stat-generations", String(state.generation - 1));
    const displayedDistance = state.viewingBestGeneration?.distance ?? state.championDistance;
    const displayedFitness = state.viewingBestGeneration?.fitness ?? state.championFitness;
    const displayedNetwork = state.viewingBestGeneration?.network ?? state.champion;
    setText("#stat-distance", displayedDistance === null ? "—" : formatDistance(displayedDistance));
    setText("#stat-average", state.averageDistance === null ? "—" : formatDistance(state.averageDistance));
    setText("#best-fitness", displayedFitness === null ? "—" : displayedFitness.toFixed(2));
    setText("#stat-weights", String(countWeights(displayedNetwork)));
    setText("#stat-rl-return", state.latestRLReturn === null ? "—" : state.latestRLReturn.toFixed(2));
    setText("#fitness-readout", state.trial ? formatDistance(state.trial.x) : "—");
    setText("#distance-readout", formatDistance(state.trial?.x ?? 0));
    const displayedGeneration = state.viewingBestGeneration ?? state.bestGenerations.at(-1);
    const bestGenerationButton = document.querySelector("#best-generation-button");
    bestGenerationButton.disabled = !displayedGeneration;
    bestGenerationButton.textContent = `Best of generation: ${displayedGeneration?.generation ?? "—"}`;
    setText("#creature-label", state.viewingBestGeneration
      ? `${state.creature.name.toUpperCase()} · GEN ${state.viewingBestGeneration.generation} BEST`
      : state.creature.name.toUpperCase());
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
      { label: `INPUT · ${getSensorCount()} sensors`, fixed: true },
      ...state.layers.map((size, index) => ({ label: `HIDDEN ${index + 1}`, size, index })),
      { label: `OUTPUT · ${getMotorCount()} muscles`, fixed: true },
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
    const sizes = [Math.min(getSensorCount(), 5), ...state.layers.map(size => Math.min(size, 5)), Math.min(getMotorCount(), 5)];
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
    state.bestGenerations = [];
    state.viewingBestGeneration = null;
    state.trial = initialTrial();
    state.elapsed = 0;
    state.cameraX = 0;
    state.generationCaption = message;
    setText("#generation-caption", message);
    setText("#network-status", "Network is ready for the current creature and layer design.");
    renderCreatureEditor();
    renderLayerControls();
    renderBestGenerations();
    refreshStats();
  }

  function renderBestGenerations() {
    const list = document.querySelector("#best-generation-list");
    list.replaceChildren();
    if (!state.bestGenerations.length) {
      const empty = document.createElement("p");
      empty.className = "empty-generations";
      empty.textContent = "Completed generations will be saved here.";
      list.append(empty);
      return;
    }

    for (const result of [...state.bestGenerations].reverse()) {
      const button = document.createElement("button");
      button.className = "best-generation-entry";
      button.type = "button";
      button.textContent = `Generation ${result.generation} · ${formatDistance(result.distance)} · score ${result.fitness.toFixed(2)}`;
      button.addEventListener("click", () => {
        state.viewingBestGeneration = result;
        state.trial = initialTrial();
        state.elapsed = 0;
        state.cameraX = 0;
        document.querySelector("#best-generations-dialog").close();
        refreshStats();
      });
      list.append(button);
    }
  }

  function showCurrentGeneration() {
    state.viewingBestGeneration = null;
    state.trial = initialTrial();
    state.elapsed = 0;
    state.cameraX = 0;
    document.querySelector("#best-generations-dialog").close();
    refreshStats();
  }

  function validateNetwork(network) {
    if (!network || !Array.isArray(network.sizes) || !Array.isArray(network.weights)
      || network.sizes.length < 2 || network.weights.length !== network.sizes.length - 1
      || !network.sizes.every(size => Number.isInteger(size) && size >= 0)) {
      throw new Error("Expected a network with sizes and weights arrays.");
    }
    if (network.sizes[0] !== getSensorCount() || network.sizes[network.sizes.length - 1] !== getMotorCount()) {
      const outputLabel = getMotorCount() === 1 ? "muscle output" : "muscle outputs";
      throw new Error(`Network must use ${getSensorCount()} inputs and ${getMotorCount()} ${outputLabel}.`);
    }
    const hidden = network.sizes.slice(1, -1);
    if (hidden.length > MAX_HIDDEN_LAYERS || hidden.some(size => size < 1 || size > MAX_NODES)) {
      throw new Error(`Use no more than ${MAX_HIDDEN_LAYERS} hidden layers, with 1–${MAX_NODES} nodes each.`);
    }
    for (let layerIndex = 0; layerIndex < network.weights.length; layerIndex++) {
      const layer = network.weights[layerIndex];
      if (!Array.isArray(layer) || layer.length !== network.sizes[layerIndex + 1]) {
        throw new Error(`Weight layer ${layerIndex + 1} does not match the network sizes.`);
      }
      for (const nodeWeights of layer) {
        if (!Array.isArray(nodeWeights) || nodeWeights.length !== network.sizes[layerIndex] + 1
          || !nodeWeights.every(weight => Number.isFinite(weight))) {
          throw new Error(`Each node in weight layer ${layerIndex + 1} needs finite weights and one bias.`);
        }
      }
    }
    return { sizes: [...network.sizes], weights: network.weights.map(layer => layer.map(node => [...node])) };
  }

  function useUploadedNetwork(network) {
    state.layers = network.sizes.slice(1, -1);
    resetPopulation("Imported network — ready to simulate");
    state.champion = cloneNetwork(network);
    state.population = Array.from({ length: state.populationSize }, (_, index) =>
      index === 0 ? cloneNetwork(network) : mutate(cloneNetwork(network))
    );
    state.championFitness = null;
    state.championDistance = null;
    state.averageDistance = null;
    renderLayerControls();
    refreshStats();
  }

  function setEditorEnabled(enabled) {
    document.querySelectorAll(".builder-page input, .builder-page select, .builder-page button, .network-page input, .network-page button, .evolution-panel input, .evolution-panel select").forEach(control => {
      control.disabled = !enabled;
    });
    if (enabled) {
      document.querySelector("#undo-edit").disabled = !state.editor.history.length;
      document.querySelector("#load-creature").disabled = !document.querySelector("#saved-creatures").value;
      document.querySelector("#add-layer").disabled = state.layers.length >= MAX_HIDDEN_LAYERS;
    }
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

    const pointOnCanvas = point => ({
      x: bodyX + (point.x - trial.x) * scale,
      y: groundY - point.y * scale,
    });
    const pose = creaturePose(trial);
    const poseById = new Map(pose.map(segment => [segment.id, segment]));
    for (const muscle of state.creature.muscles) {
      const startSegment = poseById.get(muscle.startBoneId);
      const endSegment = poseById.get(muscle.endBoneId);
      if (!startSegment || !endSegment) continue;
      const start = pointOnCanvas({
        x: (startSegment.start.x + startSegment.end.x) / 2,
        y: (startSegment.start.y + startSegment.end.y) / 2,
      });
      const end = pointOnCanvas({
        x: (endSegment.start.x + endSegment.end.x) / 2,
        y: (endSegment.start.y + endSegment.end.y) / 2,
      });
      context.strokeStyle = "#ff9879";
      context.lineWidth = 2;
      context.setLineDash([5, 4]);
      context.beginPath();
      context.moveTo(start.x, start.y);
      context.lineTo(end.x, end.y);
      context.stroke();
      context.setLineDash([]);
    }
    for (let index = 0; index < pose.length; index++) {
      const segment = pose[index];
      const start = pointOnCanvas(segment.start);
      const end = pointOnCanvas(segment.end);
      context.strokeStyle = index === 0 ? "#e7f2ef" : index % 2 ? "#71aaff" : "#78e1be";
      context.lineWidth = index === 0 ? 9 : 6;
      context.lineCap = "round";
      context.beginPath();
      context.moveTo(start.x, start.y);
      context.lineTo(end.x, end.y);
      context.stroke();
      context.fillStyle = "#dce9e7";
      for (const point of [start, end]) {
        context.beginPath();
        context.arc(point.x, point.y, 3.5, 0, Math.PI * 2);
        context.fill();
      }
    }
    if (!pose.length) {
      context.fillStyle = "#91a0ad";
      context.font = "13px system-ui, sans-serif";
      context.textAlign = "center";
      context.fillText("Build a creature in the Creature Builder", width / 2, height * 0.42);
      context.textAlign = "left";
    }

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
    const activeNetwork = state.viewingBestGeneration?.network ?? state.champion;
    if (state.playing && activeNetwork && !state.evolving) {
      state.accumulator += frameDelta;
      while (state.accumulator >= TIME_STEP) {
        if (state.elapsed >= TRIAL_LENGTH || physicsStep(state.trial, activeNetwork, TIME_STEP)) {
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
    if (!isCreatureReadyForEvolution()) {
      state.autoEvolve = false;
      document.querySelector("#auto-evolve").checked = false;
      window.location.hash = "#builder";
      setText("#editor-status", "Build at least two connected bones and connect them with a muscle before evolving.");
      return;
    }
    if (state.generationTimer !== null) {
      window.clearTimeout(state.generationTimer);
      state.generationTimer = null;
    }
    const generationStartedAt = performance.now();
    state.lastGenerationStartedAt = generationStartedAt;
    state.viewingBestGeneration = null;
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
      state.bestGenerations.push({
        generation: state.generation,
        network: cloneNetwork(state.champion),
        fitness: state.championFitness,
        distance: state.championDistance,
      });
      renderBestGenerations();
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
      if (completed) scheduleAutomaticGeneration();
    }
  }

  function scheduleAutomaticGeneration() {
    if (!state.autoEvolve || state.evolving || state.lastGenerationStartedAt === null) return;
    if (state.generationTimer !== null) window.clearTimeout(state.generationTimer);
    const dueAt = state.lastGenerationStartedAt + state.generationDuration * 1000;
    state.generationTimer = window.setTimeout(() => {
      state.generationTimer = null;
      evolveGeneration();
    }, Math.max(0, dueAt - performance.now()));
  }

  for (const tool of ["select", "joint", "bone", "muscle", "delete"]) {
    document.querySelector(`#tool-${tool}`).addEventListener("click", () => {
      state.editor.tool = tool;
      state.editor.pendingJointIds = [];
      renderCreatureEditor();
    });
  }
  creatureEditor.addEventListener("pointerdown", event => {
    if (state.editor.tool !== "select") return;
    const jointElement = event.target.closest("[data-joint-id]");
    if (!jointElement) return;
    state.editor.selectedJointId = Number(jointElement.dataset.jointId);
    state.editor.draggingJointId = state.editor.selectedJointId;
    state.editor.dragMoved = false;
    creatureEditor.setPointerCapture(event.pointerId);
    renderCreatureEditor();
    event.preventDefault();
  });
  creatureEditor.addEventListener("pointermove", event => {
    if (state.editor.draggingJointId === null) return;
    const joint = state.creature.joints.find(item => item.id === state.editor.draggingJointId);
    const point = editorPoint(event);
    for (const bone of state.creature.bones) {
      if (bone.startJointId !== joint.id && bone.endJointId !== joint.id) continue;
      const other = state.creature.joints.find(item =>
        item.id === (bone.startJointId === joint.id ? bone.endJointId : bone.startJointId)
      );
      if (Math.hypot(point.x - other.x, point.y - other.y) < 22) return;
    }
    if (point.x === joint.x && point.y === joint.y) return;
    if (!state.editor.dragMoved) pushUndo();
    state.editor.dragMoved = true;
    joint.x = point.x;
    joint.y = point.y;
    renderCreatureEditor();
  });
  const finishJointDrag = () => {
    if (state.editor.draggingJointId === null) return;
    const moved = state.editor.dragMoved;
    state.editor.draggingJointId = null;
    state.editor.dragMoved = false;
    if (moved) {
      finishCreatureEdit("Creature changed — fresh population ready");
    } else renderCreatureEditor();
  };
  creatureEditor.addEventListener("pointerup", finishJointDrag);
  creatureEditor.addEventListener("pointercancel", finishJointDrag);
  creatureEditor.addEventListener("click", event => {
    const jointElement = event.target.closest("[data-joint-id]");
    const boneElement = event.target.closest("[data-bone-id]");
    const muscleElement = event.target.closest("[data-muscle-id]");
    if (state.editor.tool === "select") {
      state.editor.pendingJointIds = [];
      state.editor.selectedJointId = jointElement ? Number(jointElement.dataset.jointId) : null;
      state.editor.selectedBoneId = boneElement && !muscleElement ? Number(boneElement.dataset.boneId) : null;
      state.editor.selectedMuscleId = muscleElement ? Number(muscleElement.dataset.muscleId) : null;
      renderCreatureEditor();
      return;
    }
    if (state.editor.tool === "delete") {
      deleteSelection(event.target);
      return;
    }
    if (state.editor.tool === "joint") {
      if (muscleElement) return;
      if (boneElement) insertJointOnBone(Number(boneElement.dataset.boneId), editorPoint(event));
      else if (!jointElement) placeJoint(editorPoint(event));
      return;
    }
    if (state.editor.tool === "bone" && jointElement) {
      const jointId = Number(jointElement.dataset.jointId);
      if (!state.editor.pendingJointIds.length) {
        state.editor.pendingJointIds = [jointId];
        state.editor.selectedJointId = jointId;
        renderCreatureEditor();
      } else {
        state.editor.pendingJointIds.push(jointId);
        connectSelectedJoints();
      }
      return;
    }
    if (state.editor.tool === "muscle" && boneElement && !muscleElement) {
      const boneId = Number(boneElement.dataset.boneId);
      if (!state.editor.pendingJointIds.length) {
        state.editor.pendingJointIds = [boneId];
        state.editor.selectedBoneId = boneId;
        renderCreatureEditor();
      } else {
        state.editor.pendingJointIds.push(boneId);
        connectSelectedBones();
      }
    }
  });
  document.querySelector("#undo-edit").addEventListener("click", () => {
    if (!state.editor.history.length) return;
    state.creature = state.editor.history.pop();
    state.editor.pendingJointIds = [];
    state.editor.selectedJointId = null;
    state.editor.selectedBoneId = null;
    state.editor.selectedMuscleId = null;
    finishCreatureEdit("Edit undone — fresh population ready");
  });
  document.querySelector("#reset-creature").addEventListener("click", () => {
    pushUndo();
    state.editor.pendingJointIds = [];
    state.editor.selectedJointId = null;
    state.editor.selectedBoneId = null;
    state.editor.selectedMuscleId = null;
    state.creature = { name: state.creature.name, joints: [], bones: [], muscles: [] };
    finishCreatureEdit("Canvas cleared — start with a joint");
  });
  document.querySelector("#save-creature").addEventListener("click", () => {
    const name = document.querySelector("#creature-name").value.trim();
    if (!name) {
      setText("#editor-status", "Enter a name before saving this creature.");
      return;
    }
    try {
      const creatures = savedCreatures();
      const savedCreature = cloneCreature();
      savedCreature.name = name;
      const existingIndex = creatures.findIndex(creature => creature.name === name);
      if (existingIndex >= 0) creatures[existingIndex] = savedCreature;
      else creatures.push(savedCreature);
      localStorage.setItem(CREATURE_STORAGE_KEY, JSON.stringify(creatures));
      state.creature.name = name;
      const draftSaved = saveCreatureDraft();
      renderSavedCreatures();
      renderCreatureEditor();
      setText("#editor-status", draftSaved
        ? `"${name}" saved in this browser.`
        : `"${name}" saved to the library, but the current draft could not be saved.`);
    } catch (error) {
      console.error("Creature could not be saved:", error);
      setText("#editor-status", "Could not save this creature in browser storage.");
    }
  });
  document.querySelector("#load-creature").addEventListener("click", () => {
    try {
      const name = document.querySelector("#saved-creatures").value;
      const creature = savedCreatures().find(item => item.name === name);
      if (!creature) {
        setText("#editor-status", "Choose a saved creature to load.");
        return;
      }
      state.creature = normalizeCreature(creature);
      document.querySelector("#creature-name").value = state.creature.name;
      state.editor.history = [];
      state.editor.pendingJointIds = [];
      const draftSaved = saveCreatureDraft();
      resetPopulation(`Loaded ${creature.name} — fresh population ready`);
      if (!draftSaved) setText("#editor-status", "Creature loaded, but the current draft could not be saved.");
    } catch (error) {
      console.error("Creature could not be loaded:", error);
      setText("#editor-status", "Could not load the selected creature.");
    }
  });

  document.querySelector("#network-upload-button").addEventListener("click", () => {
    document.querySelector("#network-file").click();
  });
  document.querySelector("#network-file").addEventListener("change", async event => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      if (file.size > 2_000_000) throw new Error("Network file must be smaller than 2 MB.");
      const imported = validateNetwork(JSON.parse(await file.text()));
      useUploadedNetwork(imported);
      setText("#network-status", `Loaded ${file.name} (${imported.sizes.join(" → ")}).`);
    } catch (error) {
      console.error("Network import failed:", error);
      setText("#network-status", error instanceof SyntaxError
        ? "Network file is not valid JSON."
        : error.message || "Network could not be imported.");
    } finally {
      event.target.value = "";
    }
  });
  document.querySelector("#network-download").addEventListener("click", () => {
    const network = state.champion ?? state.population[0];
    if (!network) {
      setText("#network-status", "There is no network to export yet.");
      return;
    }
    const blob = new Blob([JSON.stringify(network, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${state.creature.name.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "creature"}-network.json`;
    link.click();
    URL.revokeObjectURL(url);
    setText("#network-status", "Current network exported as JSON.");
  });

  function isCreatureReadyForEvolution() {
    return state.creature.bones.length >= 2 && state.creature.muscles.length > 0 && getMotorBones().length > 0;
  }

  function startEvolutionFromBuilder() {
    if (!isCreatureReadyForEvolution()) {
      window.location.hash = "#builder";
      setText("#editor-status", "Build at least two connected bones and connect them with a muscle before evolving.");
      return;
    }
    state.viewingBestGeneration = null;
    state.trial = initialTrial();
    state.elapsed = 0;
    state.cameraX = 0;
    state.autoEvolve = true;
    document.querySelector("#auto-evolve").checked = true;
    window.location.hash = "#simulator";
    evolveGeneration();
  }

  function showPage() {
    const availablePages = ["builder", "network", "simulator"];
    const requestedPage = window.location.hash.slice(1);
    const activePage = availablePages.includes(requestedPage) ? requestedPage : "builder";
    for (const page of availablePages) {
      document.querySelector(`#page-${page}`).hidden = page !== activePage;
      const link = document.querySelector(`[data-page-link="${page}"]`);
      link.classList.toggle("active", page === activePage);
      if (page === activePage) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (!availablePages.includes(requestedPage)) window.location.hash = "#builder";
    if (activePage === "simulator") resizedCanvas();
  }
  window.addEventListener("hashchange", showPage);
  showPage();

  document.querySelector("#add-layer").addEventListener("click", () => {
    if (state.layers.length >= MAX_HIDDEN_LAYERS) return;
    state.layers.push(4);
    resetPopulation("Network changed — fresh population ready");
  });

  document.querySelector("#evolve-button").addEventListener("click", evolveGeneration);
  document.querySelector("#auto-evolve").addEventListener("change", event => {
    state.autoEvolve = event.target.checked;
    if (!state.autoEvolve && state.generationTimer !== null) {
      window.clearTimeout(state.generationTimer);
      state.generationTimer = null;
    } else if (state.autoEvolve && !state.evolving) evolveGeneration();
  });
  document.querySelectorAll(".start-evolution").forEach(button => {
    button.addEventListener("click", startEvolutionFromBuilder);
  });
  document.querySelector("#best-generation-button").addEventListener("click", () => {
    renderBestGenerations();
    document.querySelector("#best-generations-dialog").showModal();
  });
  document.querySelector("#close-best-generations").addEventListener("click", () => {
    document.querySelector("#best-generations-dialog").close();
  });
  document.querySelector("#current-generation-button").addEventListener("click", showCurrentGeneration);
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
    resetPopulation("Muscle setting changed — fresh population ready");
  };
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
  setRangeHandlers("#generation-duration", "#generation-duration-value", value => {
    state.generationDuration = value;
    if (state.generationTimer !== null) scheduleAutomaticGeneration();
  }, value => `${value} sec`);
  document.querySelector("#learning-strategy").addEventListener("change", event => {
    state.learningStrategy = event.target.value;
    state.generationCaption = `${event.target.selectedOptions[0].textContent} selected`;
    updateStrategyControls();
    refreshStats();
  });

  const draftLoadWarning = loadCreatureDraft();
  document.querySelector("#creature-name").value = state.creature.name;
  renderSavedCreatures();
  updateStrategyControls();
  renderLayerControls();
  resetPopulation("Ready to evolve");
  if (draftLoadWarning) setText("#editor-status", draftLoadWarning);
  window.addEventListener("resize", () => resizedCanvas());
  window.requestAnimationFrame(tick);
})();
