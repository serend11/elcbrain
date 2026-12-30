# elcbrain · Electronic Brain

**3 models + 3 kernels + 1 bridge. The philosophy is not installed — it collides into existence.**

> Language / 语言: **English** · [中文](README.md)

No hundred-billion-parameter LLM wrapper, no hardcoded emotion or semantic lexicons, no organigram copied straight out of a cognitive psychology textbook. Minimal, mathematically clean, differentiable physical constraints let control, memory, boundaries, affect, and understanding emerge from real interaction.

Architecture contract (SSOT): [`docs/方案-硅基原生心智架构-v4-架构契约-2026-12-15.md`](docs/方案-硅基原生心智架构-v4-架构契约-2026-12-15.md); highest constraint: [`docs/宪章-空器官解剖与自生长边界-2026-12-15.md`](docs/宪章-空器官解剖与自生长边界-2026-12-15.md); philosophy manifesto: [PHILOSOPHY_EN.md](PHILOSOPHY_EN.md) / [中文](PHILOSOPHY.md).

---

## The skeleton: 3 models · 3 kernels · 1 bridge

```
                    ┌──────────────────────────────────────┐
                    │  ACT & Voice · sole execution surface │
                    └──────────────────▲───────────────────┘
                                       │  W·S·O: three normative views (projections)
        ┌──────────────────────────────┴──────────────────────────────┐
        │ 3 models (shared enc_v4 encoder, < 1M params in total)       │
        │   W  w_pred_v4   physical dynamics / action-conditioned pred │
        │   S  s_gauge_v4  self-agency, self-knowledge, calibration    │
        │   O  o_gauge_v4  other-agent detection / subjectivity        │
        └──────────────────────────────▲──────────────────────────────┘
                                       │
        ┌──────────────────────────────┴──────────────────────────────┐
        │ Kernel ② · Narrow Focus & Evidence Compression kernel_focus │
        │   Focus Canvas 4±1 + Ring 0 PINNED anomaly slot · B3 prims   │
        └──────────────────────────────▲──────────────────────────────┘
                                       │ B2 discrete prototype slots (u16[8] + 1024-bit HDC)
        ┌──────────────────────────────┴──────────────────────────────┐
        │ 1 bridge · Factor-disentangled Prototype Slot Bridge        │
        │   continuous z ↔ discrete prototypes (entity × operator)     │
        │   FSQ quantization · bimodal split · scope scars · growth    │
        └──────────────────────────────▲──────────────────────────────┘
                                       │ ⊕ residual / agency stream / telemetry
        ┌──────────────────────────────┴──────────────────────────────┐
        │ Kernel ① · Prediction–Counterfactual Kernel  kernel_pred    │
        │   action-conditioned residual e_t · cancel gate (95% silent) │
        │   counterfactual rollout / DMN · async causal binding        │
        └──────────────────────────────▲──────────────────────────────┘
                                       │ residual / cost coupling
        ┌──────────────────────────────┴──────────────────────────────┐
        │ Kernel ③ · Scarcity, Dissipation & Persistence kernel_homeo │
        │   three incommensurable criteria (τ_cost, τ_control,         │
        │   τ_relation), never scalarized · Pareto arbitration · B4    │
        └──────────────────────────────▲──────────────────────────────┘
                                       │
                    External ecology (friction & developmental cradle)

  Loop: ④ self-referential evaluation loop reflexive.py (B5, postnatally grown)
  Buses: five fixed-width binary buses underwater.py (B1–B5, zero text on the hot path)
```

**Why collision, not stacking**: the three survival criteria are incommensurable and must never be collapsed into a scalar reward. Kernel ①'s prediction residual decides whether to fire at all; the bridge quantizes continuous perception into discrete prototypes; kernel ② competes for a strict 4±1 focus capacity; kernel ③ applies scarcity and slow-variable constraints. Control, memory, boundaries, affect, tact, humor, and self-judgment grow out of that tension — no single model or lexicon can encode them. Training supplies only three neutral W/S/O physical genes; creativity and personality remain in the runtime collision layer.

## Layout

```
core/mk/         Cognitive kernels and ledger base (with mk/worlds adapters)
  kernel_pred.py / kernel_focus.py / kernel_homeo.py   the three kernels
  slot_bridge.py                                       the prototype slot bridge
  reflexive.py / underwater.py / hdc.py                ④ loop + five buses + BSC
  v4_tokens.py / v4_entities.py / trace_entities.py    general tokens & entity projection
  trace_runtime.py / trace_relational.py               four-ONNX validation + EncoderProtocol
  wso_views.py / readout_next.py                       W/S/O views & readout
  transition_record.py / context_gate.py / o_gate.py   ledger / context gate / O gate
core/world/      World contracts and action space
models/          v4 weights: enc_v4 + W/S/O (FP32 + INT8 + manifests + readout)
                 + rollback point backup_v7b_20261217 + release source release_v8_e16full
tests/           38 native architecture tests (v254–v369), fixtures v4_tiny, golden files
tests/known_issues/  Archived known gap (v281 non-dungeon shadow settle, same in upstream)
bench/ / deploy/ / training/trace/scripts/  Minimal code definitions required by tests
docs/            Charter, v4 architecture contract, four-ONNX contract, empirical evaluations
examples/        Minimal demonstration of the kernels, bridge, and model contract
verify.sh        One-command verification: weight sha256 + 38 native tests
```

Training runs, datasets, logs, and third-party benchmarks are excluded — they are artifacts, not architecture.

## Quick check

```bash
pip install -r requirements.txt
python3 examples/minimal.py
./verify.sh
```

`verify.sh` checks the sha256 of all four ONNX files against their manifests, then runs all 38 native architecture tests, checking both exit codes and failure counts in output (some native scripts print failures yet exit 0).

### Known gap (recorded honestly)

`t_shadow_settle_writes_non_dungeon` in `tests/known_issues/test_v281_shadow_state_metric.py` fails both here and in the source project (non-dungeon worlds do not write `source='w'` shadow rows). It is archived under `known_issues/` rather than mixed into the main verification set.

## License

[MIT](LICENSE) · Copyright (c) 2026 serend11
