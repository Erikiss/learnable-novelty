"""Two-dimensional probabilistic ("non-equilibrium") cellular automata.

Reproduces the noisy-CA *memory* setup of Pajouheshgar, Bhardwaj, Selub & Lake,
"Exploring the Landscape of Non-Equilibrium Memories with Neural Cellular
Automata" (arXiv:2508.15726): Ising spins ``s in {+1, -1}`` on a periodic
``L x L`` lattice evolve by a local rule ``A`` acting on the ``3 x 3`` block
around each site. Noise is a *strength* ``p in [0, 1]`` and a *bias*
``eta in [-1, 1]``: at each site, with probability ``1 - p`` the site takes the
rule value ``A(s|R_r)``, and with probability ``p`` it is resampled to ``+/-1``
with probability ``p(1 +/- eta) / 2`` (i.e. ``P(+1) = (1 + eta) / 2``). Updates
are synchronous.

A *robust memory* is a rule that preserves the sign of the global magnetization
``m = L^-2 sum_r s_r`` for a time that diverges with ``L``, inside an open ball
in the ``(p, eta)`` plane. Toom's NEC rule -- majority of the site with its North
and East neighbours -- is the canonical 2D example; its memory survives because
the majority-voting region is *not* invariant under a 180 degree rotation
(Theorem 1 of the paper). A symmetric (rotation-invariant) majority voter is,
by the same theorem, *trivial* -- it has no robust memory phase. We use that
contrast as the ground truth for the epiplexity experiments.

Dependency-light (numpy) and deliberately kept separate from the frozen
epiplexity scorer, in the spirit of ``systems/eca.py`` and ``systems/nca.py``:
the system being scored never imports ``rc_epiplexity``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Rule = Callable[[np.ndarray], np.ndarray]

# ---------------------------------------------------------------------------
# Neighbour shifts on a periodic lattice. Axis -2 is the row (y) axis, axis -1
# the column (x) axis. "North" is the row above (y - 1), "East" the column to
# the right (x + 1). np.roll(+1, axis=-2) brings the northern neighbour onto the
# site; np.roll(-1, axis=-1) brings the eastern neighbour onto the site.
# ---------------------------------------------------------------------------


def _north(s: np.ndarray) -> np.ndarray:
    return np.roll(s, 1, axis=-2)


def _south(s: np.ndarray) -> np.ndarray:
    return np.roll(s, -1, axis=-2)


def _east(s: np.ndarray) -> np.ndarray:
    return np.roll(s, -1, axis=-1)


def _west(s: np.ndarray) -> np.ndarray:
    return np.roll(s, 1, axis=-1)


def _sign_pm1(x: np.ndarray) -> np.ndarray:
    """Sign as a +/-1 int8 array. Inputs are odd sums, so 0 never occurs."""
    return np.where(x >= 0, 1, -1).astype(np.int8)


def toom_nec(s: np.ndarray) -> np.ndarray:
    """Toom's rule: majority of the site with its North and East neighbours.

    The voting set ``{center, N, E}`` is *not* invariant under a 180 degree
    rotation, so by the paper's Theorem 1 this is a *robust memory*: minority
    domains are eroded from their top-right corners and vanish in a time
    proportional to their linear size.
    """
    return _sign_pm1(s + _north(s) + _east(s))


def toom_nwc(s: np.ndarray) -> np.ndarray:
    """A rotated Toom variant: majority of ``{center, N, W}``.

    Still asymmetric under ``C_pi`` -> still a robust memory, but eroding domains
    from a different corner. Useful as a second, genuinely distinct memory rule.
    """
    return _sign_pm1(s + _north(s) + _west(s))


def nsc_majority(s: np.ndarray) -> np.ndarray:
    """Symmetric 3-cell majority ``maj{center, N, S}`` -- the *matched* control.

    Same neighbourhood *size* as Toom (three cells), so the same per-site noise
    threshold, but the voting set ``{C, N, S}`` *is* invariant under ``C_pi``
    (North and South are 180-degree images), so by Theorem 1 it is *trivial*.
    Each column evolves as an independent 1D nearest-neighbour majority, whose
    domain walls merely diffuse under noise -- no ballistic erosion of minority
    domains. This isolates the ``C_pi`` effect from the neighbourhood-size effect
    that confounds the 5- and 9-cell symmetric voters.
    """
    return _sign_pm1(s + _north(s) + _south(s))


def vn5_majority(s: np.ndarray) -> np.ndarray:
    """Symmetric von Neumann 5-cell majority: ``maj{center, N, S, E, W}``.

    The voting region *is* invariant under a 180 degree rotation, so by
    Theorem 1 this majority voter is *trivial*: it has no robust memory phase.
    This is the control that the epiplexity scan is meant to separate from Toom.
    """
    return _sign_pm1(s + _north(s) + _south(s) + _east(s) + _west(s))


def moore9_majority(s: np.ndarray) -> np.ndarray:
    """Symmetric Moore 9-cell majority (also ``C_pi``-invariant -> trivial)."""
    total = (
        s
        + _north(s) + _south(s) + _east(s) + _west(s)
        + _north(_east(s)) + _north(_west(s))
        + _south(_east(s)) + _south(_west(s))
    )
    # 9 spins -> odd sum, never zero.
    return _sign_pm1(total)


def identity(s: np.ndarray) -> np.ndarray:
    """No dynamics -- the bare noise substrate (a pure ``p, eta`` baseline)."""
    return s.astype(np.int8, copy=True)


# Named rules. Any callable ``s -> s'`` on +/-1 arrays plugs in here, so the
# paper's "Rule D" (or any 3x3 lookup) can be dropped in and scored unchanged.
RULES: dict[str, Rule] = {
    "toom_nec": toom_nec,
    "toom_nwc": toom_nwc,
    "nsc_majority": nsc_majority,
    "vn5_majority": vn5_majority,
    "moore9_majority": moore9_majority,
    "identity": identity,
}

# Which named rules are robust memories (asymmetric voters) vs trivial
# (rotation-invariant voters or the identity baseline). Per Theorem 1 of
# arXiv:2508.15726 a majority voter is a robust memory iff its neighbourhood is
# NOT invariant under a 180-degree rotation.
IS_ROBUST_MEMORY: dict[str, bool] = {
    "toom_nec": True,
    "toom_nwc": True,
    "nsc_majority": False,
    "vn5_majority": False,
    "moore9_majority": False,
    "identity": False,
}


def lookup_rule_from_table(table: np.ndarray) -> Rule:
    """Build a rule from a length-512 outer-3x3 lookup table of +/-1 values.

    The neighbourhood is indexed MSB..LSB as
    ``(NW, N, NE, W, C, E, SW, S, SE)`` with bit = 1 for spin +1. This is the
    escape hatch for scoring an arbitrary 3x3 rule (e.g. the paper's Rule D)
    once its table is known.
    """
    table = np.asarray(table, dtype=np.int8)
    if table.shape != (512,):
        raise ValueError(f"table must have shape (512,), got {table.shape}")

    def rule(s: np.ndarray) -> np.ndarray:
        bit = (s > 0).astype(np.int64)
        idx = (
            (np.roll(np.roll(bit, 1, -2), 1, -1) << 8)   # NW
            + (_north_i(bit) << 7)                        # N
            + (np.roll(np.roll(bit, 1, -2), -1, -1) << 6)  # NE
            + (np.roll(bit, 1, -1) << 5)                  # W
            + (bit << 4)                                  # C
            + (np.roll(bit, -1, -1) << 3)                 # E
            + (np.roll(np.roll(bit, -1, -2), 1, -1) << 2)  # SW
            + (np.roll(bit, -1, -2) << 1)                 # S
            + (np.roll(np.roll(bit, -1, -2), -1, -1))     # SE
        )
        return table[idx].astype(np.int8)

    return rule


def _north_i(bit: np.ndarray) -> np.ndarray:
    return np.roll(bit, 1, -2)


# ---------------------------------------------------------------------------
# Stochastic dynamics
# ---------------------------------------------------------------------------


def noisy_step(
    s: np.ndarray, rule: Rule, p: float, eta: float, rng: np.random.Generator
) -> np.ndarray:
    """One synchronous noisy update: rule value w.p. 1-p, resample w.p. p.

    The resampled value is +1 with probability ``(1 + eta) / 2``, matching the
    paper's ``s_r -> +/-1 with probability p(1 +/- eta) / 2``.
    """
    out = rule(s)
    if p <= 0.0:
        return out
    resample = rng.random(s.shape) < p
    if not resample.any():
        return out
    fresh = np.where(rng.random(s.shape) < 0.5 * (1.0 + eta), 1, -1).astype(np.int8)
    return np.where(resample, fresh, out).astype(np.int8)


def evolve(
    s: np.ndarray, rule: Rule, p: float, eta: float, steps: int, rng: np.random.Generator
) -> np.ndarray:
    for _ in range(steps):
        s = noisy_step(s, rule, p, eta, rng)
    return s


def magnetization(s: np.ndarray) -> np.ndarray:
    """Per-sample magnetization ``m = mean_r s_r`` in ``[-1, 1]``."""
    return s.astype(np.float64).mean(axis=(-2, -1))


# ---------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------


def all_up(batch: int, L: int) -> np.ndarray:
    return np.ones((batch, L, L), dtype=np.int8)


def random_bit(batch: int, L: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Half the batch all-up, half all-down. Returns (states, stored bit +/-1)."""
    bit = np.where(np.arange(batch) < batch // 2, 1, -1).astype(np.int8)
    s = (bit[:, None, None] * np.ones((batch, L, L), dtype=np.int8)).astype(np.int8)
    return s, bit


def random_state(batch: int, L: int, rng: np.random.Generator, bias: float = 0.0) -> np.ndarray:
    """Random +/-1 lattice, P(+1) = (1 + bias) / 2."""
    return np.where(rng.random((batch, L, L)) < 0.5 * (1.0 + bias), 1, -1).astype(np.int8)


def stacked_future(
    s: np.ndarray, rule: Rule, p: float, eta: float, tau_max: int, rng: np.random.Generator
) -> np.ndarray:
    """Stack the next ``tau_max`` noisy states: shape ``(B, tau_max, L, L)``.

    The channel ``k`` holds one stochastic realization of ``F^{k+1}(s)`` -- the
    same stacked-horizon target used for ECA in ``systems/eca.py``, now under
    genuinely stochastic dynamics: the deterministic rule part is the *learnable*
    novelty, the resampled sites are the irreducible (unlearnable) surprise.
    """
    futures = []
    state = s
    for _ in range(tau_max):
        state = noisy_step(state, rule, p, eta, rng)
        futures.append(state)
    return np.stack(futures, axis=1).astype(np.float32)
