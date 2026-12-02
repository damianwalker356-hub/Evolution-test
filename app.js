import { getDesign, subscribeDesign } from './browser/editor.mjs';
import { CreatureTrainer } from './browser/evolution.mjs';
import { createCreatureWorld } from './browser/creature-world.mjs';
import { loadPhysXFactory } from './browser/physx-load.mjs';
import { CreatureNetwork } from './browser/controller.mjs';
import { createRandom } from './browser/genetics.mjs';
import { networkLayers, parseNetwork, serializeNetwork } from './browser/network-format.mjs';
import { refinePolicy } from './browser/reinforcement.mjs';

const $ = id => document.getElementById(id);
const MAX_ARCHIVED_GENERATIONS = 100;
const state = {
  page: 'builder',
  design: getDesign(),
  hiddenLayers: [10],
  network: null,
  importedNetwork: false,
  factoryPromise: null,
  trainer: null,
  playbackWorld: null,
  playbackWeights: null,
  history: [],
  selectedGeneration: null,
  generationSeconds: 4,
  populationSize: 8,
  mutationRate: 0.18,
  learningStrategy: 'hybrid',
  learningRate: 0.03,
  rlEpisodes: 4,
  training: false,
  auto: false,
  playing: true,
  accumulator: 0,
  lastFrame: 0,
  seed: Date.now() >>> 0,
};

function setPage(page, updateHash = true) {
  if (!['builder', 'network', 'simulator'].includes(page)) page = 'builder';
  state.page = page;
  document.querySelectorAll('.workspace-page').forEach(section => {
    const active = section.id === `page-${page}`;
    section.hidden = !active;
    section.classList.toggle('active', active);
  });
  document.querySelectorAll('[data-route]').forEach(button => {
    if (button.matches('.workspace-nav button')) {
      button.setAttribute('aria-current', String(button.dataset.route === page ? 'page' : 'false'));
    }
  });
  if (updateHash && location.hash !== `#${page}`) history.replaceState(null, '', `#${page}`);
  if (page === 'network') renderNetwork();
  if (page === 'simulator') requestAnimationFrame(drawSimulation);
}

document.addEventListener('click', event => {
  const route = event.target.closest('[data-route]');
  if (route) {
    event.preventDefault();
    setPage(route.dataset.route);
  }
  if (event.target.closest('[data-action="evolve"]')) {
    event.preventDefault();
    setPage('simulator');
    $('auto-evolve').checked = true;
    void startTraining(true);
  }
  if (event.target.closest('[data-best-dialog]') || event.target.closest('#best-generation')) {
    renderBestList();
    $('best-dialog').showModal();
  }
  if (event.target.closest('[data-close-best]')) $('best-dialog').close();
});
window.addEventListener('hashchange', () => setPage(location.hash.slice(1), false));
setPage(location.hash.slice(1) || 'builder', false);

function setProgress(message, error = false) {
  const output = $('training-progress');
  output.textContent = message;
  output.style.color = error ? '#f27c75' : '';
}

function designReadiness() {
  if (state.design.joints.length < 3 || state.design.bones.length < 2 || state.design.muscles.length < 1) {
    throw new Error('Add at least three joints, connect them with two bones, then attach a muscle between two bones.');
  }
  networkLayers(state.design, state.hiddenLayers);
}

function currentNetwork() {
  const layers = networkLayers(state.design, state.hiddenLayers);
  if (!state.network || state.network.layers.some((size, index) => size !== layers[index])
    || state.network.layers.length !== layers.length) {
    state.network = {
      layers,
      weights: new CreatureNetwork(layers, undefined, createRandom(++state.seed)).weights,
    };
    state.importedNetwork = false;
  }
  return state.network;
}

function closeTrainingResources() {
  if (state.playbackWorld) {
    state.playbackWorld.close();
    state.playbackWorld = null;
  }
  if (state.trainer) {
    state.trainer.close();
    state.trainer = null;
  }
  state.playbackWeights = null;
}

function resetTraining(message, clearNetwork = false) {
  if (state.training) return;
  closeTrainingResources();
  state.history = [];
  state.selectedGeneration = null;
  if (clearNetwork) {
    state.network = null;
    state.importedNetwork = false;
  }
  renderHistory();
  updateGenerationLabels();
  $('best-fitness').textContent = '—';
  $('generation-number').textContent = '—';
  $('stat-generations').textContent = '0';
  $('stat-distance').textContent = '—';
  $('stat-average').textContent = '—';
  $('distance-readout').textContent = '0.0 m';
  $('fitness-readout').textContent = 'No generation yet';
  $('sim-status').classList.remove('running');
  $('sim-status').querySelector('span').textContent = 'DESIGN READY';
  $('creature-label').textContent = 'AWAITING EVOLUTION';
  setProgress(message);
  drawSimulation();
}

subscribeDesign(design => {
  if (state.training) return;
  state.design = design;
  const network = state.network;
  let clearNetwork = false;
  if (network) {
    try {
      const expected = networkLayers(design, state.hiddenLayers);
      clearNetwork = expected.length !== network.layers.length
        || expected.some((size, index) => size !== network.layers[index]);
    } catch {
      clearNetwork = true;
    }
  }
  resetTraining('Creature design changed. Start a new evolution run when ready.', clearNetwork);
  $('sim-creature-name').textContent = design.name || 'Your creature';
  renderNetwork();
});

function setEditorLocked(locked) {
  document.querySelectorAll('[data-tool], #name, #undo, #redo, #fit, #zoomIn, #zoomOut, #gear, #help, #new, #example, #save, #restore, #import, #export, #add-layer, #remove-layer, #import-network-button, #network-file, #export-network, #learning-strategy').forEach(control => {
    control.disabled = locked;
  });
  $('view').style.pointerEvents = locked ? 'none' : '';
  $('properties').querySelectorAll('input').forEach(input => { input.disabled = locked; });
  document.querySelectorAll('.layer-control input').forEach(input => { input.disabled = locked; });
  document.querySelectorAll('.control-row input').forEach(input => {
    if (input.id !== 'auto-evolve') input.disabled = locked;
  });
  document.querySelectorAll('[data-action="evolve"]').forEach(button => { button.disabled = locked; });
}

function renderNetwork() {
  const host = $('layer-controls');
  if (!host) return;
  host.replaceChildren();
  state.hiddenLayers.forEach((size, index) => {
    const wrap = document.createElement('div');
    wrap.className = 'layer-control';
    const label = document.createElement('label');
    label.htmlFor = `hidden-layer-${index}`;
    label.textContent = `Hidden layer ${index + 1} · ${size} nodes`;
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '1';
    slider.max = '64';
    slider.step = '1';
    slider.value = String(size);
    slider.id = label.htmlFor;
    slider.disabled = state.training;
    slider.addEventListener('input', () => {
      label.textContent = `Hidden layer ${index + 1} · ${slider.value} nodes`;
      state.hiddenLayers[index] = Number(slider.value);
      drawNetworkGraph();
    });
    slider.addEventListener('change', () => {
      if (state.training) return;
      state.network = null;
      state.importedNetwork = false;
      resetTraining('Network architecture changed. Previous generations were cleared.', true);
      renderNetwork();
    });
    wrap.append(label, slider);
    host.append(wrap);
  });
  $('add-layer').disabled = state.training || state.hiddenLayers.length >= 4;
  $('remove-layer').disabled = state.training || state.hiddenLayers.length === 0;
  drawNetworkGraph();
}

function drawNetworkGraph() {
  const graph = $('network-graph');
  if (!graph) return;
  let layers;
  try { layers = networkLayers(state.design, state.hiddenLayers); }
  catch { layers = [11, ...state.hiddenLayers, 1]; }
  const width = Math.max(550, graph.clientWidth || 700);
  const height = 245;
  const columns = layers.map((count, index) => {
    const visible = Math.min(count, 9);
    const x = 56 + index * (width - 112) / Math.max(1, layers.length - 1);
    const gap = Math.min(20, 148 / Math.max(1, visible - 1));
    return Array.from({ length: visible }, (_, item) => ({
      x,
      y: height / 2 + (item - (visible - 1) / 2) * gap,
      color: index === 0 ? '#6ccee0' : index === layers.length - 1 ? '#f0ad72' : '#c4f06b',
    }));
  });
  const links = [];
  for (let layer = 0; layer < columns.length - 1; layer++) {
    for (const left of columns[layer]) for (const right of columns[layer + 1]) {
      links.push(`<line x1="${left.x}" y1="${left.y}" x2="${right.x}" y2="${right.y}" stroke="#48564f" stroke-opacity=".42" stroke-width="1"/>`);
    }
  }
  const nodes = columns.flatMap(column => column.map(node =>
    `<circle cx="${node.x}" cy="${node.y}" r="5" fill="${node.color}" stroke="#0d1318" stroke-width="2"/>`));
  const labels = layers.map((count, index) => {
    const x = columns[index][0].x;
    const text = index === 0 ? 'SENSORS' : index === layers.length - 1 ? 'MUSCLES + RAY' : `HIDDEN ${index}`;
    return `<text x="${x}" y="226" fill="#84939a" font-size="9" text-anchor="middle" font-family="monospace">${text} · ${count}</text>`;
  });
  graph.innerHTML = `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${links.join('')}${nodes.join('')}${labels.join('')}</svg>`;
  const outputCount = Math.max(0, layers[layers.length - 1] - 1);
  $('network-summary').textContent = `11 sensor inputs · ${outputCount} muscle controls · 1 ray-angle output`;
}

function renderStrategy() {
  const enabled = state.learningStrategy === 'hybrid';
  $('reinforcement-settings').hidden = !enabled;
  $('strategy-description').textContent = enabled
    ? 'Reward-guided policy search refines each generation’s champion before it is archived.'
    : 'Genetic selection and mutation are used without reinforcement-learning refinement.';
}

$('learning-strategy').addEventListener('change', event => {
  state.learningStrategy = event.target.value;
  renderStrategy();
});
$('learning-rate').addEventListener('input', event => {
  $('learning-rate-value').textContent = Number(event.target.value).toFixed(2);
});
$('learning-rate').addEventListener('change', event => {
  state.learningRate = Number(event.target.value);
});
$('rl-episodes').addEventListener('input', event => {
  $('rl-episodes-value').textContent = event.target.value;
});
$('rl-episodes').addEventListener('change', event => {
  state.rlEpisodes = Number(event.target.value);
});
renderStrategy();

$('add-layer').addEventListener('click', () => {
  if (state.training || state.hiddenLayers.length >= 4) return;
  state.hiddenLayers.push(8);
  state.network = null;
  state.importedNetwork = false;
  resetTraining('Network architecture changed. Previous generations were cleared.', true);
  renderNetwork();
});
$('remove-layer').addEventListener('click', () => {
  if (state.training || state.hiddenLayers.length === 0) return;
  state.hiddenLayers.pop();
  state.network = null;
  state.importedNetwork = false;
  resetTraining('Network architecture changed. Previous generations were cleared.', true);
  renderNetwork();
});

function downloadText(filename, text, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

$('import-network-button').addEventListener('click', () => $('network-file').click());
$('network-file').addEventListener('change', async () => {
  const file = $('network-file').files[0];
  try {
    if (!file) return;
    if (state.training) throw new Error('Wait for the current generation to finish before importing a network.');
    const imported = parseNetwork(await file.text(), state.design);
    resetTraining('Imported network. Its first generation will start from these weights.');
    state.hiddenLayers = imported.layers.slice(1, -1);
    state.network = imported;
    state.importedNetwork = true;
    $('network-status').textContent = `Imported ${imported.layers.join(' → ')} with ${imported.weights.length.toLocaleString()} weights.`;
    renderNetwork();
  } catch (error) {
    $('network-status').textContent = `Import failed: ${error.message}`;
  } finally {
    $('network-file').value = '';
  }
});
$('export-network').addEventListener('click', () => {
  try {
    const network = currentNetwork();
    downloadText('creature-network.json', serializeNetwork(network.layers, network.weights, state.design));
    $('network-status').textContent = `Exported ${network.weights.length.toLocaleString()} network weights.`;
  } catch (error) {
    $('network-status').textContent = `Export failed: ${error.message}`;
  }
});

function updateGenerationLabels() {
  const generation = state.history.at(-1)?.generation;
  const label = generation ? `#${generation}` : '—';
  $('best-generation-number').textContent = label;
  $('best-generation').title = generation ? `Best of generation: ${generation}` : 'No completed generations yet';
  $('best-generation').setAttribute('aria-label', generation ? `Best of generation: ${generation}` : 'No completed generations yet');
}

function renderHistory() {
  const host = $('generation-history');
  host.replaceChildren();
  if (!state.history.length) {
    const empty = document.createElement('p');
    empty.className = 'small muted';
    empty.textContent = 'Your champions will appear here.';
    host.append(empty);
    renderBestList();
    return;
  }
  for (const report of [...state.history].reverse()) {
    const button = document.createElement('button');
    button.className = 'history-item';
    button.type = 'button';
    button.setAttribute('aria-current', String(state.selectedGeneration === report.generation));
    const name = document.createElement('span');
    name.textContent = `Generation ${report.generation}`;
    const score = document.createElement('strong');
    score.textContent = `${report.best.stats.horizontalDistance.toFixed(2)} m${report.reinforcement?.improved ? ' · RL +' : report.reinforcement?.failed ? ' · RL failed' : ''}`;
    button.append(name, score);
    button.addEventListener('click', () => { void viewGeneration(report.generation); });
    host.append(button);
  }
  renderBestList();
}

function renderBestList() {
  const host = $('best-list');
  if (!host) return;
  host.replaceChildren();
  if (!state.history.length) {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = 'Complete a generation to archive its best creature.';
    host.append(empty);
    return;
  }
  for (const report of [...state.history].reverse()) {
    const row = document.createElement('div');
    row.className = 'best-row';
    const title = document.createElement('strong');
    title.textContent = `Generation ${report.generation}`;
    const score = document.createElement('span');
    const rlLabel = report.reinforcement?.improved ? ' · RL refined' : report.reinforcement?.failed ? ' · RL failed' : '';
    score.textContent = `${report.best.stats.horizontalDistance.toFixed(2)} m · ${(report.best.stats.fitness * 100).toFixed(1)}%${rlLabel}`;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Replay';
    button.addEventListener('click', () => {
      $('best-dialog').close();
      void viewGeneration(report.generation);
    });
    row.append(title, score, button);
    host.append(row);
  }
}

async function createPlayback(weights) {
  if (!state.trainer || !state.trainer.sharedPhysics) throw new Error('Evolution engine is not initialized.');
  if (state.playbackWorld) {
    state.playbackWorld.close();
    state.playbackWorld = null;
  }
  state.playbackWorld = await createCreatureWorld(await getFactory(), state.design, {
    seconds: state.generationSeconds,
    intermediateLayers: state.hiddenLayers,
    physics: state.trainer.sharedPhysics,
  });
  state.playbackWeights = Float32Array.from(weights);
  state.playbackWorld.reset(state.playbackWeights);
  state.accumulator = 0;
}

async function viewGeneration(generation) {
  if (state.training) {
    setProgress('Wait for the current generation to finish before changing playback.');
    return;
  }
  const report = state.history.find(item => item.generation === generation);
  if (!report) return;
  try {
    state.selectedGeneration = generation;
    await createPlayback(report.bestNetwork);
    $('creature-label').textContent = `BEST OF GENERATION ${generation}`;
    $('generation-number').textContent = String(generation).padStart(2, '0');
    $('best-fitness').textContent = `${(report.best.stats.fitness * 100).toFixed(1)}%`;
    $('fitness-readout').textContent = `${report.best.stats.horizontalDistance.toFixed(2)} m · fitness ${(report.best.stats.fitness * 100).toFixed(1)}%`;
    $('sim-status').classList.add('running');
    $('sim-status').querySelector('span').textContent = 'REPLAYING CHAMPION';
    renderHistory();
    setPage('simulator');
    drawSimulation();
  } catch (error) {
    setProgress(`Could not replay generation ${generation}: ${error.message}`, true);
  }
}

async function getFactory() {
  if (!state.factoryPromise) state.factoryPromise = loadPhysXFactory();
  return state.factoryPromise;
}

async function ensureTrainer() {
  if (state.trainer) return state.trainer;
  designReadiness();
  const network = currentNetwork();
  const trainer = new CreatureTrainer({
    factory: await getFactory(),
    design: state.design,
    populationSize: state.populationSize,
    seconds: state.generationSeconds,
    intermediateLayers: state.hiddenLayers,
    seed: ++state.seed,
    mutationRate: state.mutationRate,
  });
  state.trainer = trainer;
  try {
    await trainer.init();
    if (network.weights.length !== trainer.population.networks[0].weights.length) {
      throw new Error('Network architecture does not match the creature trainer.');
    }
    trainer.population.networks[0].weights.set(network.weights);
    await createPlayback(network.weights);
    return trainer;
  } catch (error) {
    if (state.playbackWorld) {
      state.playbackWorld.close();
      state.playbackWorld = null;
    }
    trainer.close();
    state.trainer = null;
    throw error;
  }
}

function archiveGeneration(report) {
  const champion = {
    ...report,
    bestNetwork: report.bestNetwork.slice(),
  };
  state.history.push(champion);
  if (state.history.length > MAX_ARCHIVED_GENERATIONS) state.history.shift();
  if (state.trainer.history.length > MAX_ARCHIVED_GENERATIONS) state.trainer.history.shift();
  state.selectedGeneration = report.generation;
  state.network = { layers: networkLayers(state.design, state.hiddenLayers), weights: champion.bestNetwork.slice() };
  state.importedNetwork = false;
  state.playbackWeights = champion.bestNetwork.slice();
  if (state.playbackWorld) state.playbackWorld.reset(state.playbackWeights);
  $('creature-label').textContent = `BEST OF GENERATION ${report.generation}`;
  $('generation-number').textContent = String(report.generation).padStart(2, '0');
  $('best-fitness').textContent = `${(report.best.stats.fitness * 100).toFixed(1)}%`;
  $('fitness-readout').textContent = `${report.best.stats.horizontalDistance.toFixed(2)} m · fitness ${(report.best.stats.fitness * 100).toFixed(1)}%`;
  $('stat-generations').textContent = String(report.generation);
  $('stat-distance').textContent = `${report.best.stats.horizontalDistance.toFixed(2)} m`;
  $('stat-average').textContent = `${(report.average * 100).toFixed(1)}%`;
  $('sim-status').classList.add('running');
  $('sim-status').querySelector('span').textContent = report.reinforcement?.failed
    ? 'GENETIC CHAMPION · RL ERROR'
    : report.reinforcement ? 'EVOLUTION + RL COMPLETE' : 'GENERATION COMPLETE';
  $('network-status').textContent = `Best network from generation ${report.generation} is ready to export.`;
  updateGenerationLabels();
  renderHistory();
  drawNetworkGraph();
  drawSimulation();
}

const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));

async function startTraining(continueAutomatically) {
  if (state.training) {
    state.auto = continueAutomatically;
    return;
  }
  try { designReadiness(); }
  catch (error) {
    setProgress(error.message, true);
    setPage('builder');
    return;
  }
  state.training = true;
  state.auto = continueAutomatically;
  $('auto-evolve').checked = continueAutomatically;
  setEditorLocked(true);
  $('evolve-button-title').textContent = 'Stop after this generation';
  $('sim-status').classList.add('running');
  $('sim-status').querySelector('span').textContent = 'INITIALIZING PHYSX';
  setProgress('Loading PhysX and preparing the creature population…');
  try {
    const trainer = await ensureTrainer();
    do {
      const report = await trainer.runGeneration({
        yieldControl: async progress => {
          setProgress(`Generation ${trainer.generation} · batch ${progress.batch}/${progress.batches} · ${progress.steps} physics steps`);
          await nextFrame();
        },
      });
      if (state.learningStrategy === 'hybrid') {
        try {
          const refinement = await refinePolicy(trainer, report.bestNetwork, report.best.stats, {
            learningRate: state.learningRate,
            episodes: state.rlEpisodes,
            seed: ++state.seed,
            yieldControl: async progress => {
              setProgress(`RL policy search · generation ${report.generation} · batch ${progress.batch}/${progress.batches}`);
              await nextFrame();
            },
          });
          report.reinforcement = {
            improved: refinement.improved,
            rewardBefore: refinement.rewardBefore,
            rewardAfter: refinement.rewardAfter,
            episodes: refinement.episodes,
          };
          if (refinement.improved) {
            report.bestNetwork = refinement.weights.slice();
            report.best = { ...report.best, stats: refinement.stats };
            trainer.population.networks[0].weights.set(refinement.weights);
          }
        } catch (error) {
          report.reinforcement = { improved: false, failed: true, error: error.message };
          archiveGeneration(report);
          throw new Error(`RL refinement failed after generation ${report.generation}: ${error.message}`, { cause: error });
        }
      }
      archiveGeneration(report);
      const refinementNote = report.reinforcement
        ? report.reinforcement.improved ? ' · RL improved the champion' : ' · RL kept the genetic champion'
        : '';
      setProgress(`Generation ${report.generation} complete · best distance ${report.best.stats.horizontalDistance.toFixed(2)} m${refinementNote}.`);
      if (!state.auto) break;
      await new Promise(resolve => setTimeout(resolve, 350));
    } while (state.auto);
  } catch (error) {
    setProgress(`Evolution stopped: ${error.message}`, true);
    $('sim-status').classList.remove('running');
    $('sim-status').querySelector('span').textContent = 'SIMULATION ERROR';
  } finally {
    state.training = false;
    state.auto = false;
    $('auto-evolve').checked = false;
    setEditorLocked(false);
    $('evolve-button-title').textContent = 'Evolve generation';
    if (state.history.length) {
      $('sim-status').classList.add('running');
      if ($('sim-status').querySelector('span').textContent !== 'SIMULATION ERROR') {
        $('sim-status').querySelector('span').textContent = 'CHAMPION PLAYBACK';
      }
    }
  }
}

$('evolve-button').addEventListener('click', () => {
  if (state.training) {
    state.auto = false;
    $('auto-evolve').checked = false;
    setProgress('Automatic evolution will stop after this generation.');
    return;
  }
  void startTraining($('auto-evolve').checked);
});
$('auto-evolve').addEventListener('change', () => {
  if ($('auto-evolve').checked) void startTraining(true);
  else state.auto = false;
});

$('generation-seconds').addEventListener('input', event => {
  $('generation-seconds-value').textContent = `${event.target.value} s`;
});
$('generation-seconds').addEventListener('change', async event => {
  if (state.training) return;
  const seconds = Number(event.target.value);
  try {
    if (state.trainer) {
      await state.trainer.setSeconds(seconds);
      state.generationSeconds = seconds;
        const report = state.history.find(item => item.generation === state.selectedGeneration)
          || state.history.at(-1);
      const weights = report?.bestNetwork ?? currentNetwork().weights;
      await createPlayback(weights);
    } else {
      state.generationSeconds = seconds;
    }
  } catch (error) {
    state.generationSeconds = state.trainer?.seconds ?? state.generationSeconds;
    event.target.value = String(state.generationSeconds);
    $('generation-seconds-value').textContent = `${state.generationSeconds} s`;
    setProgress(`Could not update generation duration: ${error.message}`, true);
  }
});

function updatePopulationSettings() {
  state.populationSize = Number($('population-size').value);
  state.mutationRate = Number($('mutation-rate').value) / 100;
  $('population-size-value').textContent = String(state.populationSize);
  $('mutation-rate-value').textContent = `${Math.round(state.mutationRate * 100)}%`;
}
$('population-size').addEventListener('input', () => {
  $('population-size-value').textContent = $('population-size').value;
});
$('mutation-rate').addEventListener('input', () => {
  $('mutation-rate-value').textContent = `${$('mutation-rate').value}%`;
});
for (const input of [$('population-size'), $('mutation-rate')]) {
  input.addEventListener('change', () => {
    if (state.training) return;
    updatePopulationSettings();
    state.learningStrategy = $('learning-strategy').value;
    state.learningRate = Number($('learning-rate').value);
    state.rlEpisodes = Number($('rl-episodes').value);
    if (state.trainer) resetTraining('Evolution settings changed. Previous generations were cleared.');
  });
}
updatePopulationSettings();

$('play-toggle').addEventListener('click', () => {
  state.playing = !state.playing;
  $('play-toggle').textContent = state.playing ? 'Ⅱ' : '▶';
  $('play-toggle').setAttribute('aria-label', state.playing ? 'Pause playback' : 'Resume playback');
});
$('reset-simulation').addEventListener('click', () => {
  if (state.playbackWorld && state.playbackWeights) {
    state.playbackWorld.reset(state.playbackWeights);
    state.accumulator = 0;
    drawSimulation();
  }
});
function drawSimulation() {
  const canvas = $('simulation');
  if (!canvas || !canvas.clientWidth || !canvas.clientHeight) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const context = canvas.getContext('2d');
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const gradient = context.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, '#1b292f');
  gradient.addColorStop(1, '#10171c');
  context.fillStyle = gradient;
  context.fillRect(0, 0, width, height);
  const ground = height * .78;
  context.strokeStyle = '#415158';
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(0, ground);
  context.lineTo(width, ground);
  context.stroke();
  context.strokeStyle = 'rgba(141, 161, 161, .12)';
  context.setLineDash([3, 8]);
  for (let x = width / 2 % 48; x < width; x += 48) {
    context.beginPath();
    context.moveTo(x, ground + 1);
    context.lineTo(x - 15, height);
    context.stroke();
  }
  context.setLineDash([]);

  const world = state.playbackWorld;
  if (!world) {
    context.fillStyle = '#87969b';
    context.font = '12px sans-serif';
    context.textAlign = 'center';
    context.fillText('Build a creature and start evolution to see real PhysX playback.', width / 2, height / 2);
    return;
  }
  const joints = world.jointPositions();
  if (!joints.length) return;
  const averageX = joints.reduce((sum, point) => sum + point[0], 0) / joints.length;
  const scale = Math.max(32, Math.min(88, width / 7.5, height / 4.8));
  const pointOnScreen = point => [width * .5 + (point[0] - averageX) * scale, ground - point[1] * scale];
  const jointById = new Map(state.design.joints.map((joint, index) => [joint.id, joints[index]]));
  const bones = new Map(world.boneStates().map(bone => [Number(bone.key.slice(5)), bone]));

  context.lineCap = 'round';
  context.lineJoin = 'round';
  context.setLineDash([5, 5]);
  context.strokeStyle = 'rgba(236, 117, 108, .82)';
  context.lineWidth = 3;
  for (const muscle of state.design.muscles) {
    const start = bones.get(muscle.startBoneID)?.center;
    const end = bones.get(muscle.endBoneID)?.center;
    if (!start || !end) continue;
    const a = pointOnScreen(start), b = pointOnScreen(end);
    context.beginPath();
    context.moveTo(...a);
    context.lineTo(...b);
    context.stroke();
  }
  context.setLineDash([]);
  context.strokeStyle = '#d9e3dc';
  context.lineWidth = Math.max(5, scale * .11);
  for (const bone of state.design.bones) {
    const start = jointById.get(bone.startJointID), end = jointById.get(bone.endJointID);
    if (!start || !end) continue;
    const a = pointOnScreen(start), b = pointOnScreen(end);
    context.beginPath();
    context.moveTo(...a);
    context.lineTo(...b);
    context.stroke();
  }
  for (const joint of joints) {
    const [x, y] = pointOnScreen(joint);
    context.beginPath();
    context.arc(x, y, Math.max(6, scale * .12), 0, Math.PI * 2);
    context.fillStyle = '#c4f06b';
    context.fill();
    context.strokeStyle = '#17200c';
    context.lineWidth = 2;
    context.stroke();
  }
  const stats = world.statistics();
  $('distance-readout').textContent = `${stats.horizontalDistance.toFixed(2)} m`;
}

function animationFrame(time) {
  if (!state.lastFrame) state.lastFrame = time;
  const delta = Math.min(.05, Math.max(0, (time - state.lastFrame) / 1000));
  state.lastFrame = time;
  if (state.playing && !state.training && state.playbackWorld) {
    state.accumulator += delta;
    while (state.accumulator >= 1 / 50) {
      if (!state.playbackWorld.step()) {
        state.playbackWorld.reset(state.playbackWeights);
        state.accumulator = 0;
        break;
      }
      state.accumulator -= 1 / 50;
    }
  }
  if (state.page === 'simulator') drawSimulation();
  requestAnimationFrame(animationFrame);
}
requestAnimationFrame(animationFrame);
window.addEventListener('resize', () => {
  drawNetworkGraph();
  drawSimulation();
});
window.addEventListener('pagehide', closeTrainingResources);
