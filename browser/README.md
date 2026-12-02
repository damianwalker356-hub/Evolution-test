# Browser Evolution Lab

The GitHub Pages app is served from the repository root. `index.html`, `app.js`, and `styles.css` provide the workspaces; the modules in this folder provide the creature editor, validated design model, PhysX worlds, neural networks, and evolutionary trainer.

## Creature workflow

Start on the blank Creature Builder page. Add joints, connect joints with bones, and connect two bones with each muscle. Choose Joint and click an existing bone to split it and add a branch point for another limb. A creature needs at least three joints, two bones, and one muscle to evolve. The Neural Network page lets you change hidden layers or import and export compatible network JSON. Evolve opens the Simulator, where the PhysX trainer evaluates a population and archives each generation's champion. Optional reinforcement learning uses reward-guided Natural Evolution Strategies to refine the champion's network weights and retains the refinement only when its measured fitness improves. The generation-duration setting is simulated physics time per candidate; automatic evolution can be stopped after the current generation. The in-memory champion archive retains the most recent 100 generations.

Designs can be saved in the browser or exchanged as creature-design JSON from the builder's Design files dialog. Neural network files use the `evolution-lab-network-v1` schema and include layer sizes plus flattened weights. Imported network dimensions must match the creature's 11 sensor inputs, muscle controls, and ray-angle output.

## Tests

From this directory, run:

```sh
npm test
```

The suite includes real PhysX integration tests as well as schema and controller tests.
