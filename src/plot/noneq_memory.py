"""Figure for the non-equilibrium memory x learnable-novelty experiment.

Run directly to re-render from the saved npz::

    uv run python src/plot/noneq_memory.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot import palette as pal

RULE_LABEL = {
    "toom_nec": r"Toom  maj$\{C,N,E\}$  (asymmetric $\Rightarrow$ robust)",
    "nsc_majority": r"maj$\{C,N,S\}$  (symmetric $\Rightarrow$ trivial)",
    "identity": "identity (noise only)",
}
RULE_SHORT = {
    "toom_nec": "Toom (robust)",
    "nsc_majority": "sym. voter (trivial)",
    "identity": "identity",
}


def _heatmap(ax, Z, p_grid, eta_grid, cmap, vmin, vmax, title, contour0=False):
    extent = [p_grid[0], p_grid[-1], eta_grid[0], eta_grid[-1]]
    im = ax.imshow(
        Z, origin="lower", extent=extent, aspect="auto", cmap=cmap,
        vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    if contour0:
        # The m = 0 line is the memory boundary (start was all-up, m0 = +1).
        pp, ee = np.meshgrid(p_grid, eta_grid)
        ax.contour(pp, ee, Z, levels=[0.0], colors=[pal.INK], linewidths=1.1)
    ax.set_title(title, fontsize=pal.FS_TICK, color=pal.INK)
    ax.set_xlabel(r"noise strength $p$", fontsize=pal.FS_TICK)
    ax.set_ylabel(r"noise bias $\eta$", fontsize=pal.FS_TICK)
    ax.tick_params(labelsize=pal.FS_TICK - 1)
    return im


def render(payload: dict, out_dir: str) -> str:
    pal.apply_style()
    p_mem = np.asarray(payload["p_mem"])
    eta_mem = np.asarray(payload["eta_mem"])
    p_epi = np.asarray(payload["p_epi"])
    eta_epi = np.asarray(payload["eta_epi"])
    p_line = np.asarray(payload["p_line"])
    memory = payload["memory"]
    epiplexity = payload["epiplexity"]
    richness = payload["richness"]
    rest = payload["rest_curves"]
    robust = payload["meta"]["robust_rule"]
    trivial = payload["meta"]["trivial_rule"]

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.4))

    # Row 0: memory phase (retained magnetization), diverging, m=0 contour.
    im_m = None
    for ax, rule in ((axes[0, 0], robust), (axes[0, 1], trivial)):
        im_m = _heatmap(
            ax, memory[rule], p_mem, eta_mem, "RdBu_r", -1.0, 1.0,
            RULE_LABEL[rule], contour0=True,
        )
    cb = fig.colorbar(im_m, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cb.set_label(r"retained magnetization $m_T$", fontsize=pal.FS_TICK - 1)
    cb.ax.tick_params(labelsize=pal.FS_TICK - 2)

    # Row 1: epiplexity phase (novelty of error-correction), sequential.
    all_epi = np.concatenate([epiplexity[robust].ravel(), epiplexity[trivial].ravel()])
    vmax = float(np.percentile(all_epi, 99))
    im_s = None
    for ax, rule in ((axes[1, 0], robust), (axes[1, 1], trivial)):
        im_s = _heatmap(
            ax, epiplexity[rule], p_epi, eta_epi, "viridis", 0.0, vmax,
            RULE_LABEL[rule],
        )
    cb2 = fig.colorbar(im_s, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cb2.set_label(r"epiplexity $S^\phi$", fontsize=pal.FS_TICK - 1)
    cb2.ax.tick_params(labelsize=pal.FS_TICK - 2)

    # Panel (0,2): zero-noise richness bar -- the rule-110 analogue.
    ax_bar = axes[0, 2]
    rules = payload["meta"]["richness_rules"]
    means = [richness[r][0] for r in rules]
    stds = [richness[r][1] for r in rules]
    colors = [pal.NAT_RED, pal.NAT_BLUE, pal.GREY_500]
    ax_bar.bar(
        np.arange(len(rules)), means, yerr=stds, width=0.66, color=colors,
        error_kw={"elinewidth": 0.7, "capsize": 2, "ecolor": pal.ON_SURFACE_VARIANT},
    )
    ax_bar.set_xticks(np.arange(len(rules)))
    ax_bar.set_xticklabels([RULE_SHORT[r] for r in rules], rotation=20, ha="right",
                           fontsize=pal.FS_TICK - 1)
    ax_bar.set_ylabel(r"$S^\phi$ at $p=0$", fontsize=pal.FS_TICK)
    ax_bar.set_title("deterministic richness\n(rule-110 analogue)", fontsize=pal.FS_TICK,
                     color=pal.INK)
    ax_bar.tick_params(axis="y", labelsize=pal.FS_TICK - 1)
    ax_bar.grid(True, axis="y", alpha=pal.GRID_ALPHA)
    pal.despine(ax_bar)

    # Panel (1,2): defended-memory epiplexity vs noise (0 at rest -> peak -> floor).
    ax_line = axes[1, 2]
    ax_line.plot(p_line, rest[robust], "-o", ms=3, lw=1.3, color=pal.NAT_RED,
                 label=RULE_SHORT[robust])
    ax_line.plot(p_line, rest[trivial], "-s", ms=3, lw=1.3, color=pal.NAT_BLUE,
                 label=RULE_SHORT[trivial])
    ax_line.set_xlabel(r"noise strength $p$ (from all-up, $\eta=0$)", fontsize=pal.FS_TICK)
    ax_line.set_ylabel(r"$S^\phi$ of noisy future", fontsize=pal.FS_TICK)
    ax_line.set_title("memory at rest ($p{=}0$) $\\to$\nactive error-correction",
                      fontsize=pal.FS_TICK, color=pal.INK)
    ax_line.tick_params(labelsize=pal.FS_TICK - 1)
    ax_line.grid(True, alpha=pal.GRID_ALPHA)
    ax_line.legend(fontsize=pal.FS_TICK - 1, frameon=False)
    pal.despine(ax_line)

    fig.suptitle(
        "Learnable novelty ($S^\\phi$) on non-equilibrium CA memories "
        "(Toom vs a matched trivial voter)",
        fontsize=pal.FS_LABEL, color=pal.INK, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(out_dir, "noneq_memory.png")
    fig.savefig(path, dpi=200)
    fig.savefig(os.path.join(out_dir, "noneq_memory.pdf"))
    plt.close(fig)
    return path


def _load_npz(path: str) -> dict:
    raw = json.loads(str(np.load(path, allow_pickle=True)["data"][0]))

    def un(obj):
        if isinstance(obj, dict) and "__ndarray__" in obj:
            return np.asarray(obj["__ndarray__"])
        if isinstance(obj, dict):
            return {k: un(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [un(v) for v in obj]
        return obj

    return un(raw)


def main() -> None:
    root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "results", "noneq_memory",
    )
    payload = _load_npz(os.path.join(root, "noneq_memory.npz"))
    # rest_curves / richness come back with string keys already; richness values
    # are [mean, std] lists -> index as tuples in render via [0]/[1] which works.
    path = render(payload, root)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
