"""Learnable novelty applied to non-equilibrium cellular-automaton memories.

Exploratory extension connecting this repo (Zhang & Levin, *Intelligence from
Learnable Novelty*) to the non-equilibrium memories of Pajouheshgar, Bhardwaj,
Selub & Lake, *Exploring the Landscape of Non-Equilibrium Memories with Neural
Cellular Automata* (arXiv:2508.15726).

It reuses the frozen reservoir epiplexity scorer verbatim -- ``RCEpiplexity2D``
is the 2D analogue of the ECA reservoir, and it calls ``multioutput_epiplexity``
/ ``svd_log_volume`` unchanged -- and points it at the paper's 2D probabilistic
spin CA (``systems/noneq_ca.py``): spins on a periodic ``L x L`` lattice, a local
rule applied with probability ``1 - p``, and with probability ``p`` a resample to
``+/-1`` biased by ``eta``.

Three panels, three questions:

* **Memory phase (ground truth).** Retained magnetization ``m_T(p, eta)`` from an
  all-up start. Toom's asymmetric voter ``maj{C,N,E}`` keeps a *robust memory*
  tongue that survives an adverse bias; the *matched-size* symmetric voter
  ``maj{C,N,S}`` is trivial (Theorem 1) and just follows the noise bias. This
  reproduces the paper's central dichotomy in code.

* **Epiplexity phase (the extension).** ``S^phi(p, eta)`` of the noisy future
  window, started from the ordered memory state. A memory *at rest* has zero
  learnable novelty; the score lights up exactly where the rule is busy
  correcting noise-induced errors, then collapses into the unlearnable-noise
  floor -- an edge-of-order signature, the 2D stochastic analogue of the ECA
  ranking that crowns rule 110.

* **Zero-noise richness (the complexity ranking).** ``S^phi`` of the deterministic
  dynamics from a random start: Toom's coarsening is rich, the trivial voter and
  the identity baseline are not -- the direct 2D echo of "rule 110 scores
  highest".

Run from the repository root::

    uv run python src/noneq_memory_epiplexity.py            # full
    uv run python src/noneq_memory_epiplexity.py --quick    # small & fast

Everything is CPU-friendly and seeded. Figures/data go to ``results/noneq_memory/``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from rc_epiplexity import RCEpiplexity2D
from rc_epiplexity.core import ridge_least_squares
from systems import noneq_ca as ca

from plot import noneq_memory as noneq_plot

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results", "noneq_memory")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The robust/trivial pair is neighbourhood-size-matched (both 3 cells) so the
# only difference is C_pi symmetry -- Theorem 1, isolated from the noise-threshold
# effect that larger symmetric voters would introduce.
ROBUST_RULE = "toom_nec"
TRIVIAL_RULE = "nsc_majority"
RICHNESS_RULES = ["toom_nec", "nsc_majority", "identity"]

# Reservoir: the same minimal local scorer used for ECA, lifted to 2D.
RES_DEPTH = 3
RES_CHANNELS = 128
RES_KERNEL = 3
RIDGE_LAMBDA = 0.05


def build_reservoir(seed: int) -> RCEpiplexity2D:
    torch.manual_seed(seed)
    res = RCEpiplexity2D(
        depth=RES_DEPTH,
        channels=RES_CHANNELS,
        kernel_size=RES_KERNEL,
        input_channels=1,
        ridge_lambda=RIDGE_LAMBDA,
        device=DEVICE,
    )
    for param in res.parameters():
        param.requires_grad_(False)
    res.eval()
    return res


def _to_input(state_np: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(state_np.astype(np.float32)).unsqueeze(1).to(DEVICE)


# ---------------------------------------------------------------------------
# Panel 1: memory phase diagram (pure simulation, the ground-truth order param)
# ---------------------------------------------------------------------------


def memory_phase(rules, p_grid, eta_grid, L, T, batch, seed) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for rule in rules:
        M = np.zeros((len(eta_grid), len(p_grid)))
        for i, eta in enumerate(eta_grid):
            for j, p in enumerate(p_grid):
                s = ca.all_up(batch, L)
                s = ca.evolve(s, ca.RULES[rule], float(p), float(eta), T, rng)
                M[i, j] = ca.magnetization(s).mean()
        out[rule] = M
        print(f"  [memory] {rule}: m_T in [{M.min():.2f}, {M.max():.2f}]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Panel 2: epiplexity phase diagram (the extension) -- novelty of error-correction
# ---------------------------------------------------------------------------


def epiplexity_phase(rules, p_grid, eta_grid, L, batch, warm, tau, n_res, seed) -> dict:
    out = {}
    for rule in rules:
        S = np.zeros((len(eta_grid), len(p_grid)))
        for i, eta in enumerate(eta_grid):
            for j, p in enumerate(p_grid):
                vals = []
                for k in range(n_res):
                    res = build_reservoir(seed + 17 * k)
                    rng = np.random.default_rng(seed + 1000 * i + 31 * j + k)
                    s = ca.all_up(batch, L)  # ordered memory state
                    s = ca.evolve(s, ca.RULES[rule], float(p), float(eta), warm, rng)
                    y = ca.stacked_future(
                        s, ca.RULES[rule], float(p), float(eta), tau, rng
                    )
                    out_k = res.epiplexity(_to_input(s), torch.from_numpy(y).to(DEVICE))
                    vals.append(out_k.epiplexity.item())
                S[i, j] = float(np.mean(vals))
        out[rule] = S
        print(f"  [epiplexity] {rule}: S in [{S.min():.2f}, {S.max():.2f}]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Panel 3a: zero-noise richness bar (deterministic complexity, rule-110 analogue)
# ---------------------------------------------------------------------------


def zero_noise_richness(rules, L, batch, burnin, tau, n_res, seed) -> dict:
    out = {}
    for rule in rules:
        vals = []
        for k in range(n_res):
            res = build_reservoir(seed + 17 * k)
            rng = np.random.default_rng(seed + 7 * k)
            s = ca.random_state(batch, L, rng)
            s = ca.evolve(s, ca.RULES[rule], 0.0, 0.0, burnin, rng)  # deterministic
            y = ca.stacked_future(s, ca.RULES[rule], 0.0, 0.0, tau, rng)
            out_k = res.epiplexity(_to_input(s), torch.from_numpy(y).to(DEVICE))
            vals.append(out_k.epiplexity.item())
        out[rule] = (float(np.mean(vals)), float(np.std(vals)))
        print(f"  [richness p=0] {rule}: S = {out[rule][0]:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Panel 3b: epiplexity of a defended memory vs noise (memory at rest -> active)
# ---------------------------------------------------------------------------


def memory_at_rest_curve(rule, p_line, L, batch, warm, tau, n_res, seed) -> np.ndarray:
    curve = np.zeros(len(p_line))
    for j, p in enumerate(p_line):
        vals = []
        for k in range(n_res):
            res = build_reservoir(seed + 17 * k)
            rng = np.random.default_rng(seed + 53 * j + k)
            s = ca.all_up(batch, L)
            s = ca.evolve(s, ca.RULES[rule], float(p), 0.0, warm, rng)
            y = ca.stacked_future(s, ca.RULES[rule], float(p), 0.0, tau, rng)
            out_k = res.epiplexity(_to_input(s), torch.from_numpy(y).to(DEVICE))
            vals.append(out_k.epiplexity.item())
        curve[j] = float(np.mean(vals))
    return curve


def run(quick: bool) -> None:
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    seed = 0
    torch.manual_seed(seed)

    if quick:
        mem_L, mem_T, mem_B = 48, 120, 16
        p_mem = np.linspace(0.0, 0.24, 9)
        eta_mem = np.linspace(-0.3, 0.3, 9)
        epi_L, epi_B, warm, tau, n_res = 32, 12, 4, 6, 1
        p_epi = np.linspace(0.0, 0.5, 7)
        eta_epi = np.linspace(-0.3, 0.3, 5)
        p_line = np.linspace(0.0, 0.6, 9)
    else:
        mem_L, mem_T, mem_B = 64, 200, 24
        p_mem = np.linspace(0.0, 0.24, 13)
        eta_mem = np.linspace(-0.3, 0.3, 13)
        epi_L, epi_B, warm, tau, n_res = 32, 16, 4, 6, 2
        p_epi = np.linspace(0.0, 0.5, 9)
        eta_epi = np.linspace(-0.3, 0.3, 7)
        p_line = np.linspace(0.0, 0.6, 13)

    mem_rules = [ROBUST_RULE, TRIVIAL_RULE]
    t0 = time.perf_counter()

    print(f"Device={DEVICE}; quick={quick}")
    print("Panel 1: memory phase diagram (retained magnetization)...")
    memory = memory_phase(mem_rules, p_mem, eta_mem, mem_L, mem_T, mem_B, seed)

    print("Panel 2: epiplexity phase diagram (novelty of error-correction)...")
    epiplexity = epiplexity_phase(
        mem_rules, p_epi, eta_epi, epi_L, epi_B, warm, tau, n_res, seed
    )

    print("Panel 3a: zero-noise richness (deterministic complexity)...")
    richness = zero_noise_richness(RICHNESS_RULES, epi_L, epi_B, 16, tau, n_res, seed)

    print("Panel 3b: defended-memory epiplexity vs noise...")
    rest_curves = {
        rule: memory_at_rest_curve(rule, p_line, epi_L, epi_B, warm, tau, n_res, seed)
        for rule in mem_rules
    }

    payload = {
        "meta": {
            "robust_rule": ROBUST_RULE,
            "trivial_rule": TRIVIAL_RULE,
            "richness_rules": RICHNESS_RULES,
            "res_depth": RES_DEPTH,
            "res_channels": RES_CHANNELS,
            "ridge_lambda": RIDGE_LAMBDA,
            "quick": quick,
        },
        "p_mem": p_mem,
        "eta_mem": eta_mem,
        "p_epi": p_epi,
        "eta_epi": eta_epi,
        "p_line": p_line,
        "memory": memory,
        "epiplexity": epiplexity,
        "richness": richness,
        "rest_curves": rest_curves,
    }
    npz_path = os.path.join(RESULTS_ROOT, "noneq_memory.npz")
    np.savez(npz_path, data=np.array([json.dumps(_jsonify(payload))], dtype=object))
    fig_path = noneq_plot.render(payload, RESULTS_ROOT)
    print(f"\nDone in {time.perf_counter() - t0:.0f}s")
    print(f"Figure -> {fig_path}")
    print(f"Data   -> {npz_path}")


def _jsonify(obj):
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist()}
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Small, fast settings.")
    args = parser.parse_args()
    run(args.quick)


if __name__ == "__main__":
    main()
