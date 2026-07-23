# Intelligence from Learnable Novelty

Code for the paper *Intelligence from Learnable Novelty* by Yanbo Zhang and Michael Levin.

Different fields define intelligence through different objectives: compression, novelty search, the free-energy principle. These objectives disagree because each mixes together the surprise a learner can convert into knowledge and the surprise it never can. This work isolates the learnable part, **learnable novelty**, and estimates it with a single closed-form score $S^\phi$: a ridge readout on a fixed random reservoir, cheap to compute, deterministic, and differentiable in the system being scored.

The same scalar works in both directions:

**As a measure**, it recovers complexity classifications with no supervision, ranking the Turing-complete rule 110 highest among the elementary cellular automata:

![ECA ranking](assets/eca_combined.png)

**As an objective**, gradient ascent on $S^\phi$ carries a neural cellular automaton from simple dynamics into a regime of solitons (traveling, colliding structures):

![Inverse NCA](assets/inverse_nca_combined.png)

The same gradient organizes an image encoder's representation around MNIST's ten digit classes, with no label ever entering training:

![Inverse MNIST](assets/z_projection_combined.png)

**As an intrinsic reward**, it supplies the exploration that task rewards lack, improving on the PPO baseline in nine of ten classic-control environments.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
git clone https://github.com/Zhangyanbo/learnable-novelty.git
cd learnable-novelty
uv sync
```

## Reproducing the experiments

Run everything from the repository root. Each script fixes its random seeds, writes figures and data to `results/<name>/`, and downloads any dataset it needs (MNIST) on first run.

| Paper result | Command |
|---|---|
| ECA complexity ranking (Fig. 2) | `uv run python src/eca.py` |
| Inverse NCA: simple dynamics → solitons (Fig. 3) | `uv run python src/inverse_nca.py` |
| Inverse MNIST: unsupervised representation (Fig. 4) | `uv run python src/inverse_mnist.py` |
| RL with epiplexity reward (Table 1) | `uv run python src/rl_classic_control_epiplexity.py --seeds 0 1 2 3 4 5 6 7 8 9` |
| Steps-to-threshold column of Table 1 | `uv run python src/rl_steps_to_threshold.py` |

Appendix experiments:

| Paper result | Command |
|---|---|
| NCA architecture variants | `uv run python src/inverse_nca.py --appendix-variants` |
| Reservoir criticality (edge of chaos) | `uv run python src/reservoir_criticality.py` |
| Continuous-time chaotic flows | `uv run python src/dynamical_systems_experiment.py` |
| Ridge surrogate vs. exact description length | `uv run python src/appendix/surrogate_vs_mdl.py --task eca` |
| ECA ranking robustness scan | `uv run python src/robustness/eca_hparam_scan.py` |
| MNIST hyperparameter robustness scan | `uv run python src/robustness/mnist_hparam_scan.py` |

The estimator itself lives in `src/rc_epiplexity/` (reservoir feature maps, ridge readout, spectral score, online recursive least squares). The systems being scored or trained live in `src/systems/`, RL components in `src/rl/`, and all figure code in `src/plot/` (each plot module is directly runnable and regenerates its figures from saved outputs).

## Exploratory extension: non-equilibrium CA memories

An investigation of whether the learnable-novelty score transfers to the
non-equilibrium cellular-automaton *memories* of Pajouheshgar et al.
([arXiv:2508.15726](https://arxiv.org/abs/2508.15726)) — Toom's rule and its
noisy `(p, η)` phase diagram — lives in
[`docs/noneq_memory_investigation.md`](docs/noneq_memory_investigation.md). It
adds a 2D reservoir (`RCEpiplexity2D`) and a probabilistic 2D spin CA
(`src/systems/noneq_ca.py`), and reproduces the memory/trivial dichotomy while
showing what `S^φ` measures on a memory (the activity of error-correction). Run
`uv run python src/noneq_memory_epiplexity.py`.

## License

Apache 2.0 with the Tufts Open Source License Rider v.1 (academic, non-commercial research use only). See [LICENSE](LICENSE).
