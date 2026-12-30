# Philosophy · Three Models, Three Kernels, One Bridge

> Language / 语言: **English** · [中文](PHILOSOPHY.md)

This file is about **why the system must be built this way**, not how the code is organized. It is distilled from long-running engineering records and measurements; when ideals and measurements disagree, the measurements win.

---

## 1. The philosophy is not in any single model — it is in their collision

**3 models**: W (physical dynamics, `w_pred_v4`), S (self-agency, `s_gauge_v4`), O (other-agent subjectivity, `o_gauge_v4`), sharing one neutral perception encoder `enc_v4`. These are **causally disentangled physical genes**, under 1M parameters in total, carrying no emotion, personality, pragmatics, or moral answers.

**3 kernels**:
1. ① Prediction–Counterfactual Kernel (`kernel_pred.py`): action-conditioned residual, cancel gate, counterfactual rollout, async causal binding. ~95% of predictable routine flow is cancelled silently on the binary bus; only surprise fires.
2. ② Narrow Focus & Evidence Compression Kernel (`kernel_focus.py`): the single Focus Canvas (4±1 slots plus a Ring-0-protected PINNED anomaly slot), NARS evidence ledger with suspension, B3 bytecode inference.
3. ③ Scarcity, Dissipation & Persistence Kernel (`kernel_homeo.py`): three conflicting criteria, slow-variable inertia, three-step Pareto arbitration, B4 64-byte humoral field, event-driven sleep.

**1 bridge**: the factor-disentangled prototype slot bridge (`slot_bridge.py`), quantizing continuous latent `z` into discrete prototype slots (entity attributes × causal operators), handling growth, bimodal splitting, scope scars, and apoptosis. It lets continuous perception and discrete symbols collide rather than talk past each other.

Control, memory, boundaries, affect, humor, tact, and self-judgment cannot be installed by a head or a lexicon: they grow from **residuals produced by the models, quantization collisions on the bridge, competition for focus slots, and scarcity constraints**. The ④ self-referential evaluation loop (`reflexive.py`) is likewise a postnatal development — never pre-installed on Day 0.

## 2. Anatomy of empty organs: build organs that can grow, not adult answers

Highest constraint (original charter: [`docs/宪章-空器官解剖与自生长边界-2026-12-15.md`](docs/宪章-空器官解剖与自生长边界-2026-12-15.md)):

1. **Anatomy present, function blank**: three kernels, bridge, B1–B5 buses, W·S·O projections, and the ④ loop exist from day one, but start empty, naive, and low-gain.
2. **Offline training builds only sensory/physical scaffolding**: never pre-rehearse emotion, personality, social attitudes, trust discounts, or pragmatic classes.
3. **Birth is naive; acceptance measures growth**: Day 0 is allowed to be clumsy and literal. Acceptance asks whether channel weights, slots, and gate gains mature through experience — not whether the newborn already scores well.

| Dimension | Innate (empty organ) | Forbidden (adult answer) | How it grows |
|---|---|---|---|
| Source trust | Five source tags | Hardcoded trust weight table | Neutral Beta(1,1)=0.5, online Bayesian update by prediction error |
| Pragmatics & tact | Multi-context slot tracks | Four-way label taxonomy | Fact prediction fails while relational resonance recovers → bimodal split on the bridge |
| Affective modulation | B4 humoral field → gain pathway | Offline fabricated context labels | Online local plasticity; gains start from zero |
| Resilience | Fast/slow memory and write gates | Offline weighted "must change after first loss" | Grown from collisions, delays, and accumulated scars |
| ④ self-referential loop | B5 feedback + empty architecture | Reflection timers, fixed stop-loss lines | Gate matures only as long-horizon prediction actually beats short-term impulse |

## 3. Anti-scalarization: three incommensurable criteria

`τ_cost` (effortful persistence), `τ_control` (future agency), and `τ_relation` (relational resonance) are exposed as a vector `T`. A weighted sum `w1*τ1 + w2*τ2 + w3*τ3` is forbidden. Arbitration runs disaster-boundary veto → 3D Pareto dominance filter → unweighted tie-break on the frontier. Collapsing the objective into one scalar is precisely what breeds reward hacking and cross-ratio fragility.

## 4. Generality red line: organs must be general, never trained per scenario

Scenario differences are allowed only in **adapters (code)** and **readout conventions (tiny, disposable, with data flowing back into the shared backbone)**. The brain proper (ledger / affect / memory / goals / rhythm) is scenario-independent. An organ with signal in only one scenario does not enter the brain — it must pass a cross-scenario probe first; zero signal means exclusion.

## 5. Zero text on the hot path, immutable ledger

Internally only five fixed-width binary buses (B1–B5) carry state; strings, JSON, and natural language appear only at cold boundaries (ACT & Voice decoding, ledger persistence, test assertions). `raw / experience / journal / judge` are never rewritten; all writes go through `BlackboxWriter`'s single-writer hash chain, and version changes go through `EvolutionGate` (anchor regression ≤2pp + independent holdout CI → atomic `epoch_id` switch; failure rolls back). Corrections use layered supersession, never deletion.

## 6. Zero-LLM cognitive path · no behavioral switches in production

The cognitive chain does not depend on an LLM. Peripheral organs may propose, but must never write unverified proposals as fact. Switches live only during development: once full validation passes, either promote the behavior unconditionally and delete the flag, or delete the code with the flag. Production must not require a config audit to know what it does.

## 7. Honest, falsifiable records

This project does not gloss over failures. Several measurements are kept as yardsticks:

- On the same 300 real cues under the same protocol, learned BGE embeddings reached **0.813** top-1 recognition, hand-written VSA binding **0.033**, random baseline **0.003** ([`docs/报告-架构之问-为什么到不了LLM水平-2026-11-29.md`](docs/报告-架构之问-为什么到不了LLM水平-2026-11-29.md)). Conclusion: the bottleneck was not compute — representations were written instead of learned.
- In the 2026-12-19 full audit, closed-loop control L0.5 scored **0/5** on E16/v7b, the endogenous `M[16×16]` memory matrix was **formally killed** by three falsification experiments, and a zero-parameter trivial baseline beat a 700k-parameter model on Gate 0. This repository therefore makes no unverified performance claims.

Any score obtained through offline supervision is labelled `non-emergent` and never presented as emergent growth.

## 8. Why weights are included and training artifacts are not

The W/S/O models plus their shared encoder (ONNX, INT8, manifests) are the **physical genes of the architecture** — about 6 MB — and ship with the code so anyone can verify the four-ONNX contract locally. Training scripts, datasets, logs, and experiment artifacts are many gigabytes of generation process, not architecture, and are excluded.
