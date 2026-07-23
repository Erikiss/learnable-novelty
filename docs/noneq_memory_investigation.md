# Learnable novelty on non-equilibrium CA memories

*An exploratory extension: does the learnable-novelty / epiplexity framework of
Zhang & Levin apply to the non-equilibrium cellular-automaton memories of
Pajouheshgar, Bhardwaj, Selub & Lake (arXiv:2508.15726)? Can it be tried in this
codebase? And is the paper's "Rule D" an interesting target — especially for
Michael Levin's research program?*

Everything below is reproduced by the code in this repository. Run:

```bash
uv run python src/eca.py                          # reproduces the ECA ranking (rule 110 top)
uv run python src/noneq_memory_epiplexity.py      # the 2D non-equilibrium extension
uv run python src/noneq_memory_epiplexity.py --quick   # ~15 s smoke version
```

---

## 0. Reproduction of the base repo

Running the repo's own ECA scorer on the reference rules reproduces the paper's
central claim — the unsupervised epiplexity score $S^\phi$ recovers the Wolfram
complexity ladder and crowns the Turing-complete **rule 110**:

| rank | rule | $S^\phi$ | Wolfram class |
|---|---|---|---|
| 1 | **110** | **63.9** | IV (complex, Turing-complete) |
| 2 | 54 | 37.1 | IV (complex) |
| 3–5 | 106 / 30 / 45 | ~25 | III (chaotic) |
| 6–8 | 3 / 1 / 2 | 9.6 / 4.8 / 0.9 | II (periodic) |

`complex > chaotic > periodic`, no labels used. The base method reproduces.

---

## 1. The two systems, and the bridge

**Learnable novelty (this repo).** $S^\phi$ is the *program length* of a ridge
readout on a **fixed random reservoir** — the singular-value log-volume
$\tfrac12\sum_i\log_2(1+\eta\,s_i^2)$ of the readout matrix. It scores the amount
of **fresh, locally-predictable structure** a system produces: the surprise a
learner *can* convert into knowledge. It is high for computationally rich
dynamics, and low for two opposite reasons — frozen/periodic dynamics give a
low-rank, redundant future (nothing new), and pure noise fills *no* readout
direction (unlearnable). The estimator is used three ways: as a **measure** (ECA
ranking), an **objective** (gradient ascent → NCA solitons), and an intrinsic
**reward** (RL exploration).

**Non-equilibrium memories (the paper).** Ising spins $s\in\{\pm1\}$ on a
periodic $L\times L$ lattice. A local rule $A$ is applied with probability
$1-p$; with probability $p$ the site is resampled to $\pm1$ with probability
$p(1\pm\eta)/2$ — noise **strength** $p$, noise **bias** $\eta$. A *robust
memory* preserves the sign of the magnetization $m=L^{-2}\sum_r s_r$ for a time
diverging with $L$, inside an open ball in the $(p,\eta)$ plane. Toom's NEC rule
— $\mathrm{maj}\{C,N,E\}$ — is the canonical example; **Theorem 1** says a
majority voter is a robust memory *iff* its neighbourhood is **not** invariant
under a 180° rotation $C_\pi$. **Rule D** (paper Fig. 1c–e) is a memory that
"corrects errors in ways qualitatively distinct from Toom's rule."

**The bridge.** Both live on cellular automata, and Michael Levin co-authors the
learnable-novelty paper. The natural question: point $S^\phi$ at a
non-equilibrium memory CA and see what it measures.

---

## 2. The key tension — and its resolution

Learnable novelty rewards **novelty** (fresh predictable structure). A robust
memory is defined by **stability** (it freezes into a magnetized domain and
resists change). So does a good memory score high or low? The prototype answers
this empirically:

- **A memory at rest is invisible.** From the ordered all-up state at $p=0$,
  the future is constant and $S^\phi = 0.000$ exactly. A perfect memory that has
  settled and is doing nothing is *maximally boring* to a novelty measure.
- **A memory under noise lights up.** As $p$ grows, noise injects error droplets
  and the rule must actively erode them — a stream of locally-predictable
  transients. $S^\phi$ rises steeply, plateaus, then decays as noise swamps the
  learnable part (an edge-of-order profile; see the bottom-right panel).
- **The deterministic rule's richness ranks like rule 110.** Scored from a
  *random* start with no noise, Toom's coarsening dynamics are computationally
  rich ($S^\phi\approx 21$) while the matched trivial voter and the identity
  baseline are not ($S^\phi\approx 4$). This is the direct 2D echo of the ECA
  ranking.

**Resolution.** $S^\phi$ does not measure *whether the memory survives*; it
measures the **computational activity of error-correction**. Survival is the
*order parameter* — measured directly by the magnetization, or by pointing the
**same** reservoir+ridge readout at the **past** (decoding the stored bit from
the time-$t$ field). Learnable novelty is a *predictive* score; memory is a
*retention* property. The same machinery serves both by swapping the target:

| target of the readout | what $S^\phi$ / the readout measures |
|---|---|
| stacked **future** window $F^1\!..F^\tau(x)$ | novelty / computational richness of the dynamics |
| stored **bit** $\leftarrow$ time-$t$ field | retained information (memory) |

---

## 3. What the prototype shows

![Non-equilibrium memory × learnable novelty](../assets/noneq_memory_combined.png)

The figure (regenerated to `results/noneq_memory/noneq_memory.png`; a copy is
committed at `assets/noneq_memory_combined.png`) has six panels:

**Top row — memory phase (ground truth).** Retained $m_T(p,\eta)$ from an all-up
start, for Toom $\mathrm{maj}\{C,N,E\}$ (robust) and the **size-matched**
symmetric voter $\mathrm{maj}\{C,N,S\}$ (trivial by Theorem 1). Toom keeps a
memory tongue that reaches well into *adverse* bias $\eta<0$; the trivial voter's
$m=0$ boundary hugs $\eta\gtrsim0$ — it simply follows the noise bias. Same
neighbourhood *size*, so the difference is purely the $C_\pi$ effect. **The
paper's central dichotomy, reproduced in code.**

A direct long-time check at matched size (start all-up, adverse bias):

| $(p,\eta)$ | Toom $\mathrm{maj}\{C,N,E\}$ (robust) | $\mathrm{maj}\{C,N,S\}$ (trivial) |
|---|---|---|
| $(0.08,-0.10)$, $T{=}300$ | $m_T\approx +0.89$ at $L=16..96$ | $m_T\approx -0.36$ at every $L$ |

The asymmetric voter defends the bit against adverse noise at all lattice sizes;
the symmetric one of identical size collapses.

**Bottom row — epiplexity phase (the extension).** $S^\phi(p,\eta)$ of the noisy
future from the memory state: zero at $p=0$ (rest), lighting up under noise. The
two rules look similar here — honestly, forward-epiplexity mostly reads generic
*activity* once noise is on; the memory-vs-trivial discrimination lives in the
top row (retention) and in the deterministic-richness bar, not in forward
novelty under strong noise.

**Right column — the two summaries.** The zero-noise richness bar (Toom $\gg$
trivial $\approx$ identity) and the "rest $\to$ active" curve ($S^\phi:0\to$ peak
$\to$ floor).

---

## 4. Verdict on applicability

**Yes, with a precise reading.**

1. **The estimator is dimension-agnostic and runs immediately.** `RCEpiplexity2D`
   is a ~40-line mirror of the ECA reservoir (`Conv2d` + the existing
   `PreActNorm`, which `reservoir_criticality.py` already exercises in 2D). It
   reuses `multioutput_epiplexity` and `svd_log_volume` **unchanged**.
2. **As an unsupervised complexity measure it transfers cleanly to 2D** — Toom's
   deterministic dynamics score $\sim5\times$ the trivial/identity rules, the 2D
   analogue of rule 110.
3. **On the *noisy* memory dynamics, $S^\phi$ becomes an error-correction-activity
   probe** — zero for a resting memory, peaking where the rule is busy healing
   noise-induced errors. That is a genuinely new and useful lens on a memory: it
   quantifies *how hard the memory is working*, not whether it wins.
4. **Memory survival itself is retention, not novelty** — measure it with the
   order parameter, or by re-targeting the same readout at the stored bit.

Honest limits: forward-epiplexity under strong noise saturates to a common floor
and does not by itself separate robust from trivial rules; that separation is an
$L\to\infty$ / biased-long-time statement (finite $(L,T)$ metastability makes a
trivial voter look robust). Updates here are synchronous (the paper studies both
sync and async).

---

## 5. Rule D — and why it is interesting for Levin

The abstract states Rule D corrects errors "in ways *qualitatively distinct* from
Toom's rule," and the paper reports memories **stabilized by fluctuations** and
memories that **retain information only in the presence of noise** — mechanisms
that are *not* monotone majority erosion. Its exact $3\times3$ table is not in the
abstract, so the harness ships the plug-in point rather than Rule D itself:
`systems/noneq_ca.lookup_rule_from_table` accepts any 512-entry $3\times3$ rule,
so **Rule D drops in and is scored unchanged** once its table is known.

Why it is a compelling target:

- **A different computational signature.** If Rule D corrects errors by a
  fluctuation-stabilised or noise-assisted mechanism, its $S^\phi(p,\eta)$
  landscape should look *unlike* Toom's — e.g. a memory that only exists with
  noise would have its error-correction novelty *peak away from $p=0$* rather
  than decay from it. Learnable novelty is exactly the tool for reading off *how*
  a memory computes, not just *that* it remembers.

- **For Michael Levin's program.** Levin's TAME / basal-cognition framework
  treats memory, goal-directedness, and "intelligence" as **substrate-independent**
  — properties of *how a system defends a state against perturbation*, realizable
  without a brain. A non-equilibrium CA that actively and collectively defends a
  bit of information against arbitrary noise is a minimal instance of exactly
  that: **memory and agency in a physical substrate with no neurons**. Rule D
  matters because it is a *distinct* way of achieving the same coarse goal —
  Levin's recurring theme of **degeneracy / diverse problem-solving**, many
  different mechanisms reaching the same target. And learnable novelty — the
  measure Levin co-developed — supplies an unsupervised, substrate-independent
  score to *compare* these collective error-correctors on equal footing. Rule D
  sits precisely at that intersection: a novel distributed memory, scorable by
  the very framework this repository implements.

---

## 6. What was added to the repo

| file | what |
|---|---|
| `src/rc_epiplexity/reservoirs.py` | `RCEpiplexity2D` — 2D `Conv2d` reservoir, mirrors the 1D scorer, reuses the core epiplexity math unchanged |
| `src/systems/noneq_ca.py` | 2D probabilistic spin CA: Toom (and rotated variant), matched/large symmetric voters, identity, arbitrary-$3\times3$ lookup; noisy $(p,\eta)$ dynamics; magnetization; stacked-future target |
| `src/noneq_memory_epiplexity.py` | the experiment (memory phase, epiplexity phase, richness bar, rest→active curve) |
| `src/plot/noneq_memory.py` | the composite figure |

The frozen scorer is untouched except for the additive `RCEpiplexity2D` class;
the CA system, like `systems/eca.py`, never imports `rc_epiplexity`.
